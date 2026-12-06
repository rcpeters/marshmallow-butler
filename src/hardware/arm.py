"""Safety-clamped SO-101 Follower wrapper using pure-Python feetech-servo-sdk."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time
from pathlib import Path
from typing import Any

from src.hardware.feetech_bus import (
    ArmCalibration,
    FeetechArmBus,
    joints_to_ticks,
    ticks_to_joints,
)
from src.skills.ik_controller import ARM_JOINTS, Waypoint

logger = logging.getLogger(__name__)


ARM_GUARD_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")


@dataclass(frozen=True)
class GripResult:
    """Telemetry from STS3215 tactile contact-detection closing."""

    contact_detected: bool
    final_pct: float
    peak_load: int
    peak_current_ma: float
    final_deg: float | None = None
    final_load: int | None = None
    lag_ticks: int | None = None
    torque_limit: int | None = None


@dataclass(frozen=True)
class ArmGuardResult:
    """Telemetry from a torque/lag-guarded arm motion (e.g. bowl step-down probe)."""

    triggered: bool
    reason: str
    joint: str | None = None
    load: int | None = None
    baseline_load: int | None = None
    load_delta: int | None = None
    lag_ticks: int | None = None
    max_load_deltas: dict[str, int] | None = None
    max_lags: dict[str, int] | None = None
    final_loads: dict[str, int] | None = None
    stopped_pose_deg: dict[str, float] | None = None


class SafeSO101Arm:
    """Controls the 6-DOF SO-101 Follower over STS3215 serial with smooth easing and safety limits."""

    def __init__(self, arm_cfg: dict[str, Any], dry_run: bool = False) -> None:
        self.port = str(arm_cfg["port"])
        self.robot_id = str(arm_cfg["id"])
        self.baudrate = int(arm_cfg.get("baudrate", 1_000_000))
        self.calibration_path = Path(arm_cfg.get("calibration_path", "config/arm_calibration.yaml"))
        self.control_hz = float(arm_cfg.get("control_hz", 30))
        self.default_duration_s = float(arm_cfg.get("move_duration_s", 1.4))
        self.home_pose_deg = {j: float(arm_cfg["home_pose_deg"][j]) for j in ARM_JOINTS}
        self.limits = {
            j: (float(arm_cfg["joint_limits_deg"][j][0]), float(arm_cfg["joint_limits_deg"][j][1]))
            for j in ARM_JOINTS
        }
        self.dry_run = dry_run
        self._bus: FeetechArmBus | None = None
        self._calibration: ArmCalibration | None = None
        self._virtual_pose = dict(self.home_pose_deg)
        self._torque_enabled: bool | None = None

    def __enter__(self) -> SafeSO101Arm:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.disconnect()

    def connect(self) -> None:
        if self.dry_run:
            self._torque_enabled = True
            logger.info("[DRY-RUN] Connected virtual SO-101 Follower (%s)", self.port)
            return

        if not self.calibration_path.exists():
            raise FileNotFoundError(
                f"Arm calibration file not found at {self.calibration_path}. "
                "Run `docker compose run --rm robot-tools python3 scripts/calibrate_arm.py` first."
            )

        self._calibration = ArmCalibration.load(self.calibration_path)
        self._bus = FeetechArmBus(port=self.port, baudrate=self.baudrate)
        self._bus.open()
        motor_ids = [self._calibration.joints[j].motor_id for j in ARM_JOINTS]
        self._bus.set_torque(motor_ids, enabled=True)
        self._torque_enabled = True
        logger.info("Connected SO-101 Follower '%s' on %s (%d bps)", self.robot_id, self.port, self.baudrate)

    def set_torque(self, enabled: bool) -> None:
        """Enable or disable servo holding torque on all joints."""
        self._torque_enabled = bool(enabled)
        if self.dry_run or self._bus is None or self._calibration is None:
            return
        motor_ids = [self._calibration.joints[j].motor_id for j in ARM_JOINTS]
        self._bus.set_torque(motor_ids, enabled=enabled)

    def ensure_torque_enabled(self) -> None:
        """Re-enable holding torque if it was previously relaxed while idle at home."""
        if self._torque_enabled is False:
            logger.info("Re-enabling servo torque before motion.")
            self.set_torque(True)

    def is_at_home(self, tolerance_deg: float = 8.0) -> bool:
        """Return True if every joint is within `tolerance_deg` (or % for gripper) of home_pose_deg."""
        pose = self.get_current_pose_deg()
        tol = float(tolerance_deg)
        return all(abs(float(pose[j]) - float(self.home_pose_deg[j])) <= tol for j in ARM_JOINTS)

    def relax_at_home(self, tolerance_deg: float = 8.0) -> bool:
        """Turn off servo holding torque when the arm is safely at home with no pending tasks."""
        if self._torque_enabled is False:
            return True
        if not self.is_at_home(tolerance_deg=tolerance_deg):
            pose = self.get_current_pose_deg()
            max_diff = max(abs(float(pose[j]) - float(self.home_pose_deg[j])) for j in ARM_JOINTS)
            logger.warning("Arm is not at home pose (max diff=%.1fdeg); keeping servo torque enabled.", max_diff)
            return False
        self.set_torque(False)
        logger.info("Arm at home and idle; servo torque disabled.")
        return True

    def disconnect(self) -> None:
        if self.dry_run or self._bus is None:
            self._torque_enabled = False
            return
        try:
            if self._calibration is not None:
                motor_ids = [self._calibration.joints[j].motor_id for j in ARM_JOINTS]
                self._bus.set_torque(motor_ids, enabled=False)
                self._torque_enabled = False
        finally:
            self._bus.close()
            self._bus = None
        logger.info("Disconnected SO-101 Follower")

    def clamp_joints(self, target_deg: dict[str, float]) -> dict[str, float]:
        """Clamp every joint target inside configured software safety limits."""
        clamped: dict[str, float] = {}
        for joint in ARM_JOINTS:
            lo, hi = self.limits[joint]
            val = float(target_deg[joint])
            if val < lo or val > hi:
                logger.warning("Clamping %s=%.2f outside [%.1f, %.1f]", joint, val, lo, hi)
            clamped[joint] = max(lo, min(hi, val))
        return clamped

    def get_current_pose_deg(self) -> dict[str, float]:
        if self.dry_run or self._bus is None or self._calibration is None:
            return dict(self._virtual_pose)
        motor_map = {j: self._calibration.joints[j].motor_id for j in ARM_JOINTS}
        raw_ticks = self._bus.read_all_positions(motor_map)
        return ticks_to_joints(raw_ticks, self._calibration)

    def _write_pose_ticks(self, ticks: dict[str, int]) -> None:
        assert self._bus is not None and self._calibration is not None
        if isinstance(self._bus, FeetechArmBus) and self._bus._sync_write_pos is not None:
            motor_ticks = {self._calibration.joints[j].motor_id: ticks[j] for j in ARM_JOINTS}
            self._bus.write_positions(motor_ticks)
            return
        for j in ARM_JOINTS:
            self._bus.write_position(self._calibration.joints[j].motor_id, ticks[j])

    def _stream_interpolated_trajectory(self, knots: list[dict[str, float]], duration_s: float) -> None:
        """Stream a global cosine S-curve through sequential pose knots with monotonic deadline pacing."""
        assert self._calibration is not None
        n_seg = len(knots) - 1
        steps = max(1, int(round(duration_s * self.control_hz)))
        dt = duration_s / steps
        t_start = time.monotonic()
        for step in range(1, steps + 1):
            t = step / steps
            alpha = 0.5 * (1.0 - math.cos(math.pi * t))
            s = alpha * n_seg
            seg = n_seg - 1 if step == steps else min(n_seg - 1, int(s))
            u = 1.0 if step == steps else (s - seg)
            q0, q1 = knots[seg], knots[seg + 1]
            interp = {j: q0[j] + (q1[j] - q0[j]) * u for j in ARM_JOINTS}
            self._write_pose_ticks(joints_to_ticks(interp, self._calibration))
            rem = (t_start + step * dt) - time.monotonic()
            if rem > 0.0:
                time.sleep(rem)

    def move_to_joints(self, target_deg: dict[str, float], duration_s: float | None = None) -> None:
        """Smoothly interpolate from current pose to target_deg at control_hz."""
        self.ensure_torque_enabled()
        goal = self.clamp_joints(target_deg)
        dur = self.default_duration_s if duration_s is None else max(0.10, float(duration_s))

        if self.dry_run:
            logger.info("[DRY-RUN] Move (%.2fs) -> %s", dur, {k: round(v, 1) for k, v in goal.items()})
            self._virtual_pose = goal
            return

        assert self._bus is not None and self._calibration is not None
        start = self.get_current_pose_deg()
        self._stream_interpolated_trajectory([start, goal], dur)

    def move_through_waypoints(self, targets_deg: list[dict[str, float]], duration_s: float) -> None:
        """Stream through intermediate joint knots under one continuous cosine S-curve without stopping."""
        if not targets_deg:
            return
        if len(targets_deg) == 1:
            self.move_to_joints(targets_deg[0], duration_s=duration_s)
            return

        self.ensure_torque_enabled()
        goals = [self.clamp_joints(p) for p in targets_deg]
        dur = max(0.10, float(duration_s))

        if self.dry_run:
            logger.info(
                "[DRY-RUN] Stream %d knots (%.2fs) -> %s",
                len(goals),
                dur,
                {k: round(v, 1) for k, v in goals[-1].items()},
            )
            self._virtual_pose = goals[-1]
            return

        assert self._bus is not None and self._calibration is not None
        start = self.get_current_pose_deg()
        self._stream_interpolated_trajectory([start, *goals], dur)

    def read_arm_loads(self, joints: tuple[str, ...] = ARM_GUARD_JOINTS) -> dict[str, int]:
        """Read signed STS3215 Present Load (-1000..1000) for selected arm joints."""
        if self.dry_run or self._bus is None or self._calibration is None:
            return {j: 0 for j in joints}
        return {
            j: self._bus.read_load(self._calibration.joints[j].motor_id)
            for j in joints
        }

    def move_to_joints_guarded(
        self,
        target_deg: dict[str, float],
        duration_s: float = 0.45,
        *,
        monitored_joints: tuple[str, ...] = ARM_GUARD_JOINTS,
        baseline_loads: dict[str, int] | None = None,
        load_delta: int = 185,
        load_delta_min_lag_ticks: int = 22,
        load_max: int = 600,
        stall_ticks: int = 30,
        stall_consecutive: int = 2,
        poll_interval_steps: int = 2,
        settle_delay_s: float = 0.07,
        log_telemetry: bool = True,
    ) -> ArmGuardResult:
        """Interpolate to target_deg while monitoring arm joints for obstruction.

        During active motion, `load_delta` requires simultaneous tracking error
        (`abs(lag) >= load_delta_min_lag_ticks`) so normal gravity-direction or
        stiction breakaway swings in free air do not false-trip. After the step
        reaches its final setpoint (`speed ~ 0`), a stationary settled check compares
        resting load directly against `baseline_loads`.
        """
        self.ensure_torque_enabled()
        goal = self.clamp_joints(target_deg)
        dur = max(0.2, float(duration_s))

        if self.dry_run:
            logger.info("[DRY-RUN] Guarded move (%.2fs) -> %s", dur, {k: round(v, 1) for k, v in goal.items()})
            self._virtual_pose = goal
            return ArmGuardResult(
                triggered=False,
                reason="ok",
                max_load_deltas={j: 0 for j in monitored_joints},
                max_lags={j: 0 for j in monitored_joints},
                final_loads={j: 0 for j in monitored_joints},
                stopped_pose_deg=dict(goal),
            )

        assert self._bus is not None and self._calibration is not None
        start = self.get_current_pose_deg()
        base = (
            {j: int(baseline_loads[j]) for j in monitored_joints}
            if baseline_loads is not None
            else self.read_arm_loads(monitored_joints)
        )
        steps = max(1, int(dur * self.control_hz))
        dt = dur / steps
        poll_every = max(1, int(poll_interval_steps))
        stall_req = max(1, int(stall_consecutive))
        min_lag_for_delta = max(0, int(load_delta_min_lag_ticks))

        stall_counts = {j: 0 for j in monitored_joints}
        max_deltas = {j: 0 for j in monitored_joints}
        max_lags = {j: 0 for j in monitored_joints}
        last_loads = dict(base)

        def _fmt_summary() -> str:
            return " ".join(
                f"{j}={last_loads[j]:+d}(base={base[j]:+d},maxΔ={max_deltas[j]},maxLag={max_lags[j]}t)"
                for j in monitored_joints
            )

        def _freeze_and_return(reason: str, j: str, signed_load: int, delta: int, lag: int) -> ArmGuardResult:
            motor_map = {name: self._calibration.joints[name].motor_id for name in ARM_JOINTS}
            actual_all = self._bus.read_all_positions(motor_map)
            for name in ARM_JOINTS:
                self._bus.write_position(motor_map[name], actual_all[name])
            stopped_pose = ticks_to_joints(actual_all, self._calibration)
            logger.warning(
                "Arm torque guard TRIPPED (%s on %s: load=%+d base=%+d Δ=%d/%d lag=%+dt/%dt) | %s",
                reason,
                j,
                signed_load,
                base[j],
                delta,
                int(load_delta),
                lag,
                int(stall_ticks),
                _fmt_summary(),
            )
            return ArmGuardResult(
                triggered=True,
                reason=reason,
                joint=j,
                load=signed_load,
                baseline_load=base[j],
                load_delta=delta,
                lag_ticks=lag,
                max_load_deltas=max_deltas,
                max_lags=max_lags,
                final_loads=last_loads,
                stopped_pose_deg=stopped_pose,
            )

        final_ticks = joints_to_ticks(goal, self._calibration)
        t_start = time.monotonic()
        for step in range(1, steps + 1):
            t = step / steps
            alpha = 0.5 * (1.0 - math.cos(math.pi * t))
            interp = {
                j: start[j] + (goal[j] - start[j]) * alpha
                for j in ARM_JOINTS
            }
            ticks = joints_to_ticks(interp, self._calibration)
            self._write_pose_ticks(ticks)
            rem = (t_start + step * dt) - time.monotonic()
            if rem > 0.0:
                time.sleep(rem)

            if step % poll_every != 0 and step != steps:
                continue

            for j in monitored_joints:
                mid = self._calibration.joints[j].motor_id
                signed_load = self._bus.read_load(mid)
                actual_tick = self._bus.read_position(mid)
                delta = abs(signed_load - base[j])
                lag = actual_tick - ticks[j]
                abs_lag = abs(lag)
                last_loads[j] = signed_load
                if delta > max_deltas[j]:
                    max_deltas[j] = delta
                if abs_lag > max_lags[j]:
                    max_lags[j] = abs_lag
                if abs_lag >= int(stall_ticks):
                    stall_counts[j] += 1
                else:
                    stall_counts[j] = 0

                reason = ""
                if delta >= int(load_delta) and abs_lag >= min_lag_for_delta:
                    reason = "load_delta"
                elif abs(signed_load) >= int(load_max):
                    reason = "load_max"
                elif stall_counts[j] >= stall_req:
                    reason = "stall_lag"

                if reason:
                    return _freeze_and_return(reason, j, signed_load, delta, lag)

        # Stationary settled check after reaching goal setpoint (immune to motion breakaway transients)
        if float(settle_delay_s) > 0.0:
            time.sleep(float(settle_delay_s))
        for j in monitored_joints:
            mid = self._calibration.joints[j].motor_id
            signed_load = self._bus.read_load(mid)
            actual_tick = self._bus.read_position(mid)
            delta = abs(signed_load - base[j])
            lag = actual_tick - final_ticks[j]
            abs_lag = abs(lag)
            last_loads[j] = signed_load
            if abs_lag > max_lags[j]:
                max_lags[j] = abs_lag

            reason = ""
            if delta >= int(load_delta):
                reason = "load_delta"
            elif abs(signed_load) >= int(load_max):
                reason = "load_max"
            elif abs_lag >= int(stall_ticks):
                reason = "stall_lag"

            if reason:
                return _freeze_and_return(reason, j, signed_load, delta, lag)

        if log_telemetry:
            logger.info("Guarded descent OK (%.2fs): %s", dur, _fmt_summary())
        return ArmGuardResult(
            triggered=False,
            reason="ok",
            max_load_deltas=max_deltas,
            max_lags=max_lags,
            final_loads=last_loads,
            stopped_pose_deg=dict(goal),
        )

    def close_gripper_until_contact(
        self,
        min_close_pct: float = 0.0,
        load_threshold: int = 270,
        load_delta: int = 65,
        torque_limit: int = 450,
        step_pct: float = 2.0,
        squeeze_extra_pct: float = 3.0,
        stall_ticks: int = 16,
        trace: bool = False,
    ) -> GripResult:
        """Close the gripper incrementally until STS3215 baseline-delta load or stall detects contact."""
        self.ensure_torque_enabled()
        target_min = max(0.0, min(100.0, float(min_close_pct)))
        if self.dry_run:
            self._virtual_pose["gripper"] = target_min
            logger.info("[DRY-RUN] Tactile close -> %.1f%% (load_thresh=%d)", target_min, load_threshold)
            return GripResult(contact_detected=True, final_pct=target_min, peak_load=0, peak_current_ma=0.0)

        assert self._bus is not None and self._calibration is not None
        grip_cal = self._calibration.joints["gripper"]
        mid = grip_cal.motor_id
        current_pct = float(self.get_current_pose_deg()["gripper"])
        peak_load = 0
        peak_ma = 0.0
        prev_tick = grip_cal.pct_to_tick(current_pct)
        stall_count = 0
        step_idx = 0
        baseline_samples: list[int] = []

        self._bus.set_torque_limit(mid, torque_limit)
        try:
            cmd_pct = current_pct
            span_pct = max(0.0, current_pct - target_min)
            eff_step = max(0.5, float(step_pct))
            if span_pct > 6.0 and eff_step > 0.8:
                # Subdivide short spans (e.g. 21% -> 0% = ~3cm bowl opening) so steps 4-6 sample baseline before pinch contact
                eff_step = max(0.8, min(eff_step, span_pct / 20.0))
            settle_reads = 0
            actual_tick = prev_tick
            actual_pct = current_pct
            load = 0
            current_ma = 0.0
            lag_ticks = 0
            while cmd_pct > target_min or settle_reads < 3 or (step_idx < 7 and lag_ticks >= stall_ticks):
                step_idx += 1
                if cmd_pct > target_min:
                    cmd_pct = max(target_min, cmd_pct - eff_step)
                else:
                    settle_reads += 1
                cmd_tick = grip_cal.pct_to_tick(cmd_pct)
                self._bus.write_position(mid, cmd_tick)
                time.sleep(0.035)

                actual_tick = self._bus.read_position(mid)
                actual_pct = grip_cal.tick_to_pct(actual_tick)
                load = abs(self._bus.read_load(mid))
                current_ma = self._bus.read_current_ma(mid)
                lag_ticks = actual_tick - cmd_tick

                if 4 <= step_idx <= 6:
                    baseline_samples.append(load)
                if step_idx >= 7:
                    peak_load = max(peak_load, load)
                    peak_ma = max(peak_ma, current_ma)

                baseline_load = sum(baseline_samples) / len(baseline_samples) if baseline_samples else float(load_threshold)

                if trace:
                    base_str = f" base={baseline_load:.0f}" if step_idx >= 6 else ""
                    print(
                        f"    step {step_idx:2d}: cmd={cmd_pct:5.1f}% act={actual_pct:5.1f}% "
                        f"load={load:4d}/1000 {current_ma:5.0f}mA lag={lag_ticks:+4d}t{base_str}"
                    )

                not_at_empty_stop = actual_pct > (target_min + 2.2)
                if step_idx >= 5 and not_at_empty_stop and abs(actual_tick - prev_tick) <= 4 and lag_ticks >= stall_ticks:
                    stall_count += 1
                else:
                    stall_count = 0
                prev_tick = actual_tick

                load_rise_hit = step_idx >= 7 and not_at_empty_stop and load >= (baseline_load + load_delta) and lag_ticks >= stall_ticks
                hard_cap_hit = step_idx >= 7 and load >= load_threshold
                if stall_count >= 2 or load_rise_hit or hard_cap_hit:
                    hold_pct = max(target_min, actual_pct - float(squeeze_extra_pct))
                    actual_deg = grip_cal.tick_to_deg(actual_tick)
                    self._bus.write_position(mid, grip_cal.pct_to_tick(hold_pct))
                    logger.info(
                        "Gripper contact at %.1f%% (%.1fdeg) -> hold %.1f%% (load=%d/%d, base=%.0f, torque_lim=%d, lag=%+dt, %.0fmA)",
                        actual_pct,
                        actual_deg,
                        hold_pct,
                        load,
                        load_threshold,
                        baseline_load,
                        torque_limit,
                        lag_ticks,
                        current_ma,
                    )
                    return GripResult(
                        contact_detected=True,
                        final_pct=round(hold_pct, 1),
                        peak_load=peak_load,
                        peak_current_ma=round(peak_ma, 1),
                        final_deg=round(actual_deg, 1),
                        final_load=load,
                        lag_ticks=lag_ticks,
                        torque_limit=torque_limit,
                    )

            final_deg = grip_cal.tick_to_deg(actual_tick)
            logger.info(
                "Gripper reached %.1f%% without load trigger (act=%.1f%% / %.1fdeg, load=%d, peak_load=%d/%d, torque_lim=%d, lag=%+dt, %.0fmA, peak=%.0fmA).",
                target_min,
                actual_pct,
                final_deg,
                load,
                peak_load,
                load_threshold,
                torque_limit,
                lag_ticks,
                current_ma,
                peak_ma,
            )
            return GripResult(
                contact_detected=False,
                final_pct=round(target_min, 1),
                peak_load=peak_load,
                peak_current_ma=round(peak_ma, 1),
                final_deg=round(final_deg, 1),
                final_load=load,
                lag_ticks=lag_ticks,
                torque_limit=torque_limit,
            )
        finally:
            self._bus.set_torque_limit(mid, 1000)

    def verify_gripper_hold(
        self,
        held_pct: float,
        min_close_pct: float = 0.0,
        load_threshold: int = 270,
        load_delta: int = 65,
        torque_limit: int = 450,
        step_pct: float = 2.0,
        stall_ticks: int = 16,
    ) -> GripResult:
        """Re-check in mid-air after LIFT_CLEAR that the target is still held between the jaws."""
        target_pct = max(0.0, min(100.0, float(held_pct)))
        target_min = max(0.0, min(100.0, float(min_close_pct)))
        if self.dry_run:
            return GripResult(contact_detected=True, final_pct=round(target_pct, 1), peak_load=0, peak_current_ma=0.0)

        assert self._bus is not None and self._calibration is not None
        grip_cal = self._calibration.joints["gripper"]
        mid = grip_cal.motor_id
        actual_tick = self._bus.read_position(mid)
        actual_pct = grip_cal.tick_to_pct(actual_tick)
        actual_deg = grip_cal.tick_to_deg(actual_tick)
        lag_ticks = actual_tick - grip_cal.pct_to_tick(target_pct)
        load = abs(self._bus.read_load(mid))
        current_ma = self._bus.read_current_ma(mid)

        if actual_pct > target_min + 2.2 and (load >= load_threshold or lag_ticks >= stall_ticks):
            logger.info(
                "Post-lift hold confirmed at %.1f%% (%.1fdeg, cmd=%.1f%%, load=%d/%d, torque_lim=%d, lag=%+dt, %.0fmA)",
                actual_pct,
                actual_deg,
                target_pct,
                load,
                load_threshold,
                torque_limit,
                lag_ticks,
                current_ma,
            )
            return GripResult(
                contact_detected=True,
                final_pct=round(target_pct, 1),
                peak_load=load,
                peak_current_ma=round(current_ma, 1),
                final_deg=round(actual_deg, 1),
                final_load=load,
                lag_ticks=lag_ticks,
                torque_limit=torque_limit,
            )

        res = self.close_gripper_until_contact(
            min_close_pct=target_min,
            load_threshold=load_threshold,
            load_delta=load_delta,
            torque_limit=torque_limit,
            step_pct=step_pct,
            squeeze_extra_pct=0.0,
            stall_ticks=stall_ticks,
        )
        if not res.contact_detected:
            logger.warning(
                "Post-lift torque re-check found empty jaws: before=(%.1f%% / %.1fdeg, cmd=%.1f%%, load=%d, lag=%+dt, %.0fmA) -> "
                "after=(%.1f%% / %sdeg, load=%s, peak_load=%d/%d, torque_lim=%d, lag=%st, peak=%.0fmA).",
                actual_pct,
                actual_deg,
                target_pct,
                load,
                lag_ticks,
                current_ma,
                res.final_pct,
                f"{res.final_deg:.1f}" if res.final_deg is not None else "n/a",
                res.final_load if res.final_load is not None else "n/a",
                res.peak_load,
                load_threshold,
                torque_limit,
                f"{res.lag_ticks:+d}" if res.lag_ticks is not None else "n/a",
                res.peak_current_ma,
            )
        return res

    def execute_waypoints(
        self,
        waypoints: list[Waypoint],
        contact_cfg: dict[str, Any] | None = None,
    ) -> GripResult | None:
        """Execute waypoints sequentially, optionally using tactile close on GRASP_*."""
        grip_result: GripResult | None = None
        locked_grip_pct: float | None = None
        use_contact = bool(contact_cfg and contact_cfg.get("enabled", False))
        tactile_kwargs: dict[str, Any] = {}
        if contact_cfg:
            tactile_kwargs = {
                "min_close_pct": float(contact_cfg.get("min_close_pct", 0.0)),
                "load_threshold": int(contact_cfg.get("load_threshold", 270)),
                "load_delta": int(contact_cfg.get("load_delta", 65)),
                "torque_limit": int(contact_cfg.get("torque_limit", 450)),
            }

        idx = 0
        n_wps = len(waypoints)
        while idx < n_wps:
            wp = waypoints[idx]
            if wp.label.startswith("DESCEND_STEP_") or wp.label.startswith("LIFT_VERTICAL_STEP_"):
                is_descend = wp.label.startswith("DESCEND_STEP_")
                step_prefix = "DESCEND_STEP_" if is_descend else "LIFT_VERTICAL_STEP_"
                final_label = "DESCEND_TO_ITEM" if is_descend else "LIFT_VERTICAL"
                chain: list[Waypoint] = []
                while idx < n_wps and waypoints[idx].label.startswith(step_prefix):
                    chain.append(waypoints[idx])
                    idx += 1
                if idx < n_wps and waypoints[idx].label == final_label:
                    chain.append(waypoints[idx])
                    idx += 1
                chain_poses: list[dict[str, float]] = []
                for cw in chain:
                    cpose = dict(cw.joints_deg)
                    if not is_descend and locked_grip_pct is not None:
                        cpose["gripper"] = locked_grip_pct
                    chain_poses.append(cpose)
                chain_dur = sum(
                    float(cw.duration_s) if cw.duration_s is not None else self.default_duration_s
                    for cw in chain
                )
                logger.info(
                    "Executing continuous trajectory: %s -> %s (%d knots, %.2fs)",
                    chain[0].label,
                    chain[-1].label,
                    len(chain),
                    chain_dur,
                )
                self.move_through_waypoints(chain_poses, duration_s=chain_dur)
                continue

            logger.info("Executing waypoint: %s", wp.label)
            joints = dict(wp.joints_deg)
            if use_contact and wp.label.startswith("GRASP_"):
                assert contact_cfg is not None
                grip_result = self.close_gripper_until_contact(
                    **tactile_kwargs,
                    squeeze_extra_pct=float(contact_cfg.get("squeeze_extra_pct", 3.0)),
                )
                locked_grip_pct = grip_result.final_pct
                idx += 1
                continue

            if locked_grip_pct is not None and (
                wp.label.startswith(("LIFT_VERTICAL", "LIFT_CLEAR", "DESCEND_TO_CUP", "CUP_DETOUR"))
                or wp.label == "TRANSIT_OVER_CUP"
            ):
                joints["gripper"] = locked_grip_pct
            elif wp.label.startswith("RELEASE"):
                locked_grip_pct = None

            self.move_to_joints(joints, duration_s=wp.duration_s)
            if (
                use_contact
                and grip_result is not None
                and grip_result.contact_detected
                and wp.label == "LIFT_CLEAR"
                and bool(contact_cfg.get("recheck_after_lift", True))
            ):
                grip_result = self.verify_gripper_hold(
                    held_pct=grip_result.final_pct,
                    **tactile_kwargs,
                )
                locked_grip_pct = grip_result.final_pct
            idx += 1
        return grip_result

    def move_home(self) -> None:
        self.move_to_joints(self.home_pose_deg, duration_s=max(self.default_duration_s, 1.8))
