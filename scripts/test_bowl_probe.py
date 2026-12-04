"""Interactive hardware debug script for testing in-bowl tactile step-down probing & arm torque guard.

Example:
  docker compose run --rm robot-tools python3 scripts/test_bowl_probe.py --xy 0.200 0.000
  docker compose run --rm robot-tools python3 scripts/test_bowl_probe.py --xy 0.210 -0.060 --rim-height-mm 85 --start-z-mm 65 --grip-trace
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from dataclasses import dataclass
from typing import Any

from src.config import load_hardware_config
from src.hardware.arm import ARM_GUARD_JOINTS, ArmGuardResult, GripResult, SafeSO101Arm
from src.skills.cup_fence import check_joint_segment_bowl_fence, resolve_bowl_fence_spec
from src.skills.ik_controller import (
    SO101Kinematics,
    Waypoint,
    _build_vertical_z_steps,
    _try_solve_ik_within_limits,
    build_bowl_probe_lift_waypoints,
    parse_joint_limits,
    solve_bowl_probe_pose,
)
from src.skills.pick_planner import (
    apply_radial_reach_comp_xy,
    compute_radial_sag_comp_m,
    resolve_action_contact_cfg,
)


@dataclass(frozen=True)
class BowlProbeRunSummary:
    """Outcome and peak arm telemetry from one debug bowl-probe run."""

    outcome: str
    pitch_deg: float
    start_z_m: float
    final_z_m: float
    probe_steps_run: int
    contact_detected: bool
    post_lift_held: bool | None
    peak_clean_load_deltas: dict[str, int]
    peak_clean_lags: dict[str, int]
    rock_bottom_guard: ArmGuardResult | None = None


def _fmt_arm_loads(loads: dict[str, int]) -> str:
    return " ".join(f"{j}={loads.get(j, 0):+d}" for j in ARM_GUARD_JOINTS)


def _fmt_guard_step(guard: ArmGuardResult, baseline: dict[str, int] | None = None) -> str:
    loads = guard.final_loads or {}
    deltas = guard.max_load_deltas or {}
    lags = guard.max_lags or {}
    parts: list[str] = []
    for j in ARM_GUARD_JOINTS:
        ld = loads.get(j, 0)
        settle_s = f",settleΔ={abs(ld - baseline.get(j, 0))}" if baseline is not None else ""
        parts.append(f"{j}={ld:+d}(motionΔ={deltas.get(j, 0)}{settle_s},maxLag={lags.get(j, 0)}t)")
    return " ".join(parts)


def _fmt_grip(res: GripResult) -> str:
    deg_s = f"{res.final_deg:.1f}deg" if res.final_deg is not None else "n/a"
    load_s = str(res.final_load) if res.final_load is not None else "n/a"
    lag_s = f"{res.lag_ticks:+d}t" if res.lag_ticks is not None else "n/a"
    return (
        f"contact={res.contact_detected} hold={res.final_pct:.1f}%/{deg_s} "
        f"load={load_s} peak={res.peak_load} lag={lag_s} cur={res.peak_current_ma:.0f}mA"
    )


def _merge_peaks(
    peak_deltas: dict[str, int],
    peak_lags: dict[str, int],
    guard: ArmGuardResult,
) -> None:
    if guard.max_load_deltas:
        for j, val in guard.max_load_deltas.items():
            peak_deltas[j] = max(peak_deltas.get(j, 0), int(val))
    if guard.max_lags:
        for j, val in guard.max_lags.items():
            peak_lags[j] = max(peak_lags.get(j, 0), int(val))


def resolve_debug_bowl_pitch(
    ik: SO101Kinematics,
    pick_xy: tuple[float, float],
    z_start_m: float,
    z_hover_m: float,
    open_pct: float,
    pitch_mode: str,
    ws_cfg: dict[str, Any],
    limits: dict[str, tuple[float, float]],
    *,
    bowl_rim_z_m: float,
    bowl_radius_m: float,
) -> tuple[float, dict[str, float], list[Waypoint]]:
    """Resolve -90 or steep bowl pitch and return `(pitch_deg, pre_grasp_pose, descend_wps)`."""
    bcfg = ws_cfg.get("bowl_picking") or {}
    pitched_cfg = ws_cfg.get("pitched_reach") or {}
    z_step_m = float(pitched_cfg.get("z_step_m", 0.008))
    min_pitch = float(bcfg.get("min_pitch_deg", -55.0))
    bowl_spec = resolve_bowl_fence_spec(pick_xy, bowl_rim_z_m, ws_cfg, bowl_radius_m=bowl_radius_m)

    if pitch_mode.strip().lower() == "auto":
        candidates: list[float] = [-90.0]
        p = -85.0
        while p <= min_pitch + 1e-6:
            candidates.append(p)
            p += 5.0
    else:
        candidates = [float(pitch_mode)]

    for cand in candidates:
        min_wz = float(pitched_cfg.get("min_wrist_z_m", 0.055)) if cand > -89.9 else None
        pre = _try_solve_ik_within_limits(
            ik, (pick_xy[0], pick_xy[1], z_hover_m), open_pct, 0.0, cand, limits, min_wrist_z_m=min_wz
        )
        if pre is None:
            continue
        descend = _build_vertical_z_steps(
            ik,
            pick_xy[0],
            pick_xy[1],
            z_hover_m,
            z_start_m,
            open_pct,
            0.0,
            cand,
            limits,
            step_m=z_step_m,
            min_wrist_z_m=min_wz,
            final_label="DESCEND_TO_ITEM",
            mid_prefix="DESCEND_STEP",
            total_duration_s=0.9,
        )
        if not descend:
            continue
        if bowl_spec is not None:
            prev = pre
            blocked = False
            for wp in descend:
                if check_joint_segment_bowl_fence(ik, prev, wp.joints_deg, bowl_spec, allow_pick_mouth=True) < 0.0:
                    blocked = True
                    break
                prev = wp.joints_deg
            if blocked:
                continue
        return round(cand, 1), pre, descend

    raise ValueError(
        f"No reachable/fence-safe bowl descent at xy=({pick_xy[0]:.3f}, {pick_xy[1]:.3f}) "
        f"from hover={z_hover_m * 1000:.0f}mm to start={z_start_m * 1000:.0f}mm "
        f"(rim={bowl_rim_z_m * 1000:.0f}mm, pitch={pitch_mode})."
    )


def run_bowl_probe_debug(
    cfg: dict[str, Any],
    *,
    x_m: float,
    y_m: float,
    rim_height_mm: float | None = None,
    bowl_radius_mm: float | None = None,
    start_z_mm: float | None = None,
    pitch_mode: str = "auto",
    item_type: str = "marshmallow",
    open_pct_override: float | None = None,
    retract_mm: float | None = None,
    descend_mm: float | None = None,
    max_steps: int | None = None,
    min_z_mm: float | None = None,
    arm_load_delta: int | None = None,
    arm_load_delta_min_lag_ticks: int | None = None,
    arm_load_max: int | None = None,
    arm_stall_ticks: int | None = None,
    arm_stall_consecutive: int | None = None,
    grip_trace: bool = False,
    release_back: bool = True,
    dry_run: bool = False,
    port_override: str | None = None,
    arm_instance: SafeSO101Arm | None = None,
) -> BowlProbeRunSummary:
    """Execute one standalone bowl probe test cycle with detailed console telemetry."""
    ws = cfg["workspace"]
    bcfg = ws.get("bowl_picking") or {}
    kin_cfg = cfg["kinematics"]
    ik = SO101Kinematics(kin_cfg)
    limits = parse_joint_limits(cfg.get("arm"))

    rim_z = (float(rim_height_mm) / 1000.0) if rim_height_mm is not None else float(bcfg.get("default_bowl_rim_z_m", 0.080))
    bowl_r = (float(bowl_radius_mm) / 1000.0) if bowl_radius_mm is not None else float(bcfg.get("default_bowl_radius_m", 0.065))
    min_pick_z = (float(min_z_mm) / 1000.0) if min_z_mm is not None else float(bcfg.get("min_bowl_pick_z_m", 0.008))
    retract_m = (float(retract_mm) / 1000.0) if retract_mm is not None else float(bcfg.get("probe_retract_m", 0.012))
    descend_m = (float(descend_mm) / 1000.0) if descend_mm is not None else float(bcfg.get("probe_descend_m", 0.018))
    probe_max = int(max_steps) if max_steps is not None else int(bcfg.get("probe_max_steps", 10))
    load_delta = int(arm_load_delta) if arm_load_delta is not None else int(bcfg.get("probe_arm_load_delta", 185))
    load_delta_min_lag = (
        int(arm_load_delta_min_lag_ticks)
        if arm_load_delta_min_lag_ticks is not None
        else int(bcfg.get("probe_arm_load_delta_min_lag_ticks", 22))
    )
    load_max = int(arm_load_max) if arm_load_max is not None else int(bcfg.get("probe_arm_load_max", 600))
    stall_ticks = int(arm_stall_ticks) if arm_stall_ticks is not None else int(bcfg.get("probe_arm_stall_ticks", 30))
    stall_consec = (
        int(arm_stall_consecutive)
        if arm_stall_consecutive is not None
        else int(bcfg.get("probe_arm_stall_consecutive", 2))
    )
    retract_dur = float(bcfg.get("probe_retract_duration_s", 0.35))
    descend_dur = float(bcfg.get("probe_descend_duration_s", 0.45))
    rim_hover_clear = float(bcfg.get("rim_hover_clearance_m", 0.025))
    rim_transit_clear = float(bcfg.get("rim_transit_clearance_m", 0.035))

    # Apply the same radial reach + sag compensation used in normal pick planning
    comp_x, comp_y = apply_radial_reach_comp_xy(x_m, y_m, kin_cfg)
    sag_z = compute_radial_sag_comp_m(comp_x, comp_y, kin_cfg)
    raw_start_z = (float(start_z_mm) / 1000.0) if start_z_mm is not None else max(min_pick_z + 0.015, rim_z - 0.020)
    z_start = max(min_pick_z, raw_start_z + sag_z)
    z_hover = max(z_start + float(ws.get("pre_grasp_offset_m", 0.052)), rim_z + rim_hover_clear)
    z_clear = max(float(ws.get("transit_z_m", 0.115)), rim_z + rim_transit_clear, z_hover)

    profiles = ws.get("gripper_profiles") or {}
    default_open_pct = float(profiles.get("open_pct", 75.0))
    if open_pct_override is not None:
        open_pct = float(open_pct_override)
    elif bcfg.get("open_jaw_width_m") is not None:
        max_jaw_m = float(profiles.get("max_jaw_width_m", 0.1416))
        min_jaw_m = float(profiles.get("min_jaw_width_m", 0.0007))
        if max_jaw_m > min_jaw_m:
            bowl_open_pct = ((float(bcfg["open_jaw_width_m"]) - min_jaw_m) / (max_jaw_m - min_jaw_m)) * 100.0
            open_pct = max(12.0, min(default_open_pct, round(bowl_open_pct, 1)))
        else:
            open_pct = default_open_pct
    else:
        open_pct = default_open_pct
    contact_cfg = resolve_action_contact_cfg(profiles.get("contact_detection"), item_type, mode="cocoa") or {
        "enabled": True,
        "min_close_pct": 0.0,
        "load_threshold": 250,
        "load_delta": 40,
        "torque_limit": 550,
        "squeeze_extra_pct": 6.0,
    }
    tactile_kwargs = {
        "min_close_pct": float(contact_cfg.get("min_close_pct", 0.0)),
        "load_threshold": int(contact_cfg.get("load_threshold", 250)),
        "load_delta": int(contact_cfg.get("load_delta", 40)),
        "torque_limit": int(contact_cfg.get("torque_limit", 550)),
    }
    squeeze_extra = float(contact_cfg.get("squeeze_extra_pct", 6.0))

    pitch_deg, pre_grasp, descend_wps = resolve_debug_bowl_pitch(
        ik,
        (comp_x, comp_y),
        z_start,
        z_hover,
        open_pct,
        pitch_mode,
        ws,
        limits,
        bowl_rim_z_m=rim_z,
        bowl_radius_m=bowl_r,
    )
    lift_clear_pose = _try_solve_ik_within_limits(
        ik,
        (comp_x, comp_y, z_clear),
        open_pct,
        0.0,
        pitch_deg,
        limits,
        min_wrist_z_m=(float((ws.get("pitched_reach") or {}).get("min_wrist_z_m", 0.055)) if pitch_deg > -89.9 else None),
    ) or pre_grasp
    base_lift_wps = [Waypoint("LIFT_CLEAR", lift_clear_pose, duration_s=1.0)]

    print("\n=== Bowl Probe Debug Test ===")
    print(
        f"  Bowl XY : ({x_m:.3f}, {y_m:.3f})m -> comp ({comp_x:.3f}, {comp_y:.3f})m "
        f"(r={math.hypot(x_m, y_m):.3f}m, sag={sag_z * 1000:+.1f}mm)"
    )
    print(
        f"  Bowl dim: rim={rim_z * 1000:.0f}mm, radius={bowl_r * 1000:.0f}mm, "
        f"hover={z_hover * 1000:.0f}mm, start_z={z_start * 1000:.0f}mm, min_z={min_pick_z * 1000:.0f}mm"
    )
    print(f"  Kinemat : pitch={pitch_deg:.1f}deg, open={open_pct:.1f}%, item={item_type}")
    print(
        f"  Probe   : retract=+{retract_m * 1000:.0f}mm, descend=-{descend_m * 1000:.0f}mm "
        f"(net {(retract_m - descend_m) * 1000:+.0f}mm/step), max_steps={probe_max}"
    )
    print(
        f"  ArmGuard: load_delta={load_delta} (motion minLag={load_delta_min_lag}t), load_max={load_max}, "
        f"stall={stall_ticks}t x {stall_consec}"
    )
    print(
        f"  Gripper : load_thresh={tactile_kwargs['load_threshold']}, "
        f"load_delta={tactile_kwargs['load_delta']}, torque_lim={tactile_kwargs['torque_limit']}, "
        f"squeeze_extra={squeeze_extra:.1f}%"
    )

    peak_deltas: dict[str, int] = {j: 0 for j in ARM_GUARD_JOINTS}
    peak_lags: dict[str, int] = {j: 0 for j in ARM_GUARD_JOINTS}
    outcome = "UNKNOWN"
    z_cur = z_start
    probe_steps_run = 0
    contact_detected = False
    post_lift_held: bool | None = None
    rock_bottom_guard: ArmGuardResult | None = None

    arm_cfg = {**cfg["arm"], "port": port_override or cfg["arm"]["port"]}
    own_arm = arm_instance is None
    arm = SafeSO101Arm(arm_cfg, dry_run=dry_run) if arm_instance is None else arm_instance

    if own_arm:
        arm.connect()
    try:
        print("\n[1/4] Moving HOME -> APPROACH_CLEAR -> PRE_GRASP above bowl rim...")
        arm.move_home()
        if lift_clear_pose is not pre_grasp:
            arm.move_to_joints(lift_clear_pose, duration_s=1.0)
        arm.move_to_joints(pre_grasp, duration_s=0.9)

        pre_base = arm.read_arm_loads()
        print(f"  PRE_GRASP baseline loads: {_fmt_arm_loads(pre_base)}")

        print(f"\n[2/4] Guarded initial descent -> z={z_start * 1000:.0f}mm ({len(descend_wps)} step(s))...")
        down_base: dict[str, int] | None = None
        for step_i, wp in enumerate(descend_wps):
            step_base = pre_base if down_base is None else down_base
            step_delta = max(load_delta + 90, 260) if step_i == 0 else load_delta
            guard = arm.move_to_joints_guarded(
                wp.joints_deg,
                duration_s=wp.duration_s,
                baseline_loads=step_base,
                load_delta=step_delta,
                load_delta_min_lag_ticks=load_delta_min_lag,
                load_max=load_max,
                stall_ticks=stall_ticks,
                stall_consecutive=stall_consec,
                log_telemetry=False,
            )
            print(f"  {wp.label:16s}: triggered={guard.triggered} | {_fmt_guard_step(guard, step_base)}")
            if guard.triggered:
                rock_bottom_guard = guard
                outcome = "ROCK_BOTTOM"
                print(
                    f"  *** ROCK BOTTOM ({guard.reason} on {guard.joint}: "
                    f"load={guard.load}, base={guard.baseline_load}, Δ={guard.load_delta}, lag={guard.lag_ticks}t) ***"
                )
                print('[ROBOT] Oh dear, I\'ve hit rock bottom.')
                break
            _merge_peaks(peak_deltas, peak_lags, guard)
            if step_i == 0:
                down_base = dict(guard.final_loads) if guard.final_loads else arm.read_arm_loads()

        probe_down_base = dict(guard.final_loads) if (rock_bottom_guard is None and descend_wps and guard.final_loads) else arm.read_arm_loads()

        def _pinch_and_confirm(label_prefix: str) -> GripResult:
            res = arm.close_gripper_until_contact(
                **tactile_kwargs,
                squeeze_extra_pct=squeeze_extra,
                trace=grip_trace,
            )
            print(f"  {label_prefix}pinch   : {_fmt_grip(res)}")
            if res.contact_detected:
                if not dry_run:
                    time.sleep(0.22)
                chk = arm.verify_gripper_hold(held_pct=res.final_pct, **tactile_kwargs)
                if not chk.contact_detected:
                    print(f"  {label_prefix}settle  : EMPTY after squeeze ({_fmt_grip(chk)}) -> continuing probe")
                return chk
            return res

        if rock_bottom_guard is None:
            print(f"\n[3/4] Initial tactile pinch at z={z_cur * 1000:.0f}mm...")
            grip_res = _pinch_and_confirm("Initial ")
            contact_detected = bool(grip_res.contact_detected)
            cur_pose = {**descend_wps[-1].joints_deg, "gripper": float(grip_res.final_pct)}

            if not contact_detected and probe_max > 0:
                print("\n[3b/4] Air-pinch detected -> starting in-bowl peck-and-pinch step-down loop...")
                for step_idx in range(1, probe_max + 1):
                    z_retract = z_cur + retract_m
                    z_next = z_retract - descend_m
                    if z_next < min_pick_z - 1e-6:
                        if z_cur - min_pick_z >= 0.003:
                            z_next = min_pick_z
                        else:
                            print(f"  Reached min_z={min_pick_z * 1000:.0f}mm without contact; stopping.")
                            outcome = "EMPTY_MIN_Z"
                            break

                    q_retract = solve_bowl_probe_pose(
                        ik,
                        (comp_x, comp_y),
                        z_retract,
                        open_pct,
                        0.0,
                        pitch_deg,
                        cur_pose,
                        ws,
                        joint_limits_deg=limits,
                        bowl_fence_xy=(comp_x, comp_y),
                        bowl_rim_z_m=rim_z,
                        bowl_radius_m=bowl_r,
                    )
                    if q_retract is None:
                        print(f"  Step {step_idx}/{probe_max}: retract z={z_retract * 1000:.0f}mm blocked by IK/bowl fence.")
                        outcome = "BLOCKED_IK_FENCE"
                        break

                    q_next = solve_bowl_probe_pose(
                        ik,
                        (comp_x, comp_y),
                        z_next,
                        open_pct,
                        0.0,
                        pitch_deg,
                        q_retract,
                        ws,
                        joint_limits_deg=limits,
                        bowl_fence_xy=(comp_x, comp_y),
                        bowl_rim_z_m=rim_z,
                        bowl_radius_m=bowl_r,
                    )
                    if q_next is None:
                        print(f"  Step {step_idx}/{probe_max}: descend z={z_next * 1000:.0f}mm blocked by IK/bowl fence.")
                        outcome = "BLOCKED_IK_FENCE"
                        break

                    probe_steps_run = step_idx
                    print(
                        f"  Step {step_idx}/{probe_max}: retract +{retract_m * 1000:.0f}mm "
                        f"(z={z_retract * 1000:.0f}mm, open={open_pct:.0f}%) -> descend to z={z_next * 1000:.0f}mm"
                    )
                    print(f"    down-ref: {_fmt_arm_loads(probe_down_base)}")
                    arm.move_to_joints(q_retract, duration_s=retract_dur)
                    guard = arm.move_to_joints_guarded(
                        q_next,
                        duration_s=descend_dur,
                        baseline_loads=probe_down_base,
                        load_delta=load_delta,
                        load_delta_min_lag_ticks=load_delta_min_lag,
                        load_max=load_max,
                        stall_ticks=stall_ticks,
                        stall_consecutive=stall_consec,
                        log_telemetry=False,
                    )
                    print(f"    descend : triggered={guard.triggered} | {_fmt_guard_step(guard, probe_down_base)}")
                    if guard.triggered:
                        rock_bottom_guard = guard
                        outcome = "ROCK_BOTTOM"
                        print(
                            f"    *** ROCK BOTTOM ({guard.reason} on {guard.joint}: "
                            f"load={guard.load}, base={guard.baseline_load}, Δ={guard.load_delta}, lag={guard.lag_ticks}t) ***"
                        )
                        print('[ROBOT] Oh dear, I\'ve hit rock bottom.')
                        break
                    _merge_peaks(peak_deltas, peak_lags, guard)

                    grip_res = _pinch_and_confirm("  ")
                    z_cur = z_next
                    cur_pose = {**q_next, "gripper": float(grip_res.final_pct)}
                    if grip_res.contact_detected:
                        contact_detected = True
                        outcome = "CAUGHT"
                        break
                else:
                    if not contact_detected and outcome == "UNKNOWN":
                        outcome = "EMPTY_MAX_STEPS"
            elif contact_detected:
                outcome = "CAUGHT"
            else:
                outcome = "EMPTY_NO_PROBE"

            print(f"\n[4/4] Lifting straight out of bowl from z={z_cur * 1000:.0f}mm...")
            lift_grip = open_pct if rock_bottom_guard is not None else float(grip_res.final_pct)
            lift_wps = build_bowl_probe_lift_waypoints(
                ik,
                (comp_x, comp_y),
                z_cur,
                z_hover,
                lift_grip,
                0.0,
                pitch_deg,
                base_lift_wps,
                ws,
                joint_limits_deg=limits,
            )
            arm.execute_waypoints(lift_wps, contact_cfg=None)

            if contact_detected and rock_bottom_guard is None:
                hold_res = arm.verify_gripper_hold(held_pct=grip_res.final_pct, **tactile_kwargs)
                post_lift_held = bool(hold_res.contact_detected)
                print(f"  Post-lift hold check: {_fmt_grip(hold_res)}")
                if release_back:
                    if not dry_run:
                        print("  Pausing 1.5s above bowl before releasing back into bowl...")
                        time.sleep(1.5)
                    open_hover = {**lift_wps[-1].joints_deg, "gripper": open_pct}
                    arm.move_to_joints(open_hover, duration_s=0.4)
        else:
            print(f"\n[4/4] Lifting clear after rock-bottom abort from z~{z_cur * 1000:.0f}mm...")
            abort_lift = build_bowl_probe_lift_waypoints(
                ik,
                (comp_x, comp_y),
                z_cur,
                z_hover,
                open_pct,
                0.0,
                pitch_deg,
                base_lift_wps,
                ws,
                joint_limits_deg=limits,
            )
            arm.execute_waypoints(abort_lift, contact_cfg=None)
    finally:
        try:
            arm.move_home()
            arm.relax_at_home()
        except Exception as exc:
            print(f"  Warning while returning home: {exc}")
        if own_arm:
            arm.disconnect()

    summary = BowlProbeRunSummary(
        outcome=outcome,
        pitch_deg=pitch_deg,
        start_z_m=z_start,
        final_z_m=z_cur,
        probe_steps_run=probe_steps_run,
        contact_detected=contact_detected,
        post_lift_held=post_lift_held,
        peak_clean_load_deltas=peak_deltas,
        peak_clean_lags=peak_lags,
        rock_bottom_guard=rock_bottom_guard,
    )
    print("\n=== Summary ===")
    print(
        f"  Outcome : {summary.outcome} | pitch={summary.pitch_deg:.1f}deg | "
        f"start_z={summary.start_z_m * 1000:.0f}mm -> final_z={summary.final_z_m * 1000:.0f}mm "
        f"({summary.probe_steps_run} probe step(s)) | post_lift_held={summary.post_lift_held}"
    )
    print(
        "  Peak clean descent deltas : "
        + " ".join(f"{j}={peak_deltas[j]}" for j in ARM_GUARD_JOINTS)
        + f" (threshold={load_delta})"
    )
    print(
        "  Peak clean descent lags   : "
        + " ".join(f"{j}={peak_lags[j]}t" for j in ARM_GUARD_JOINTS)
        + f" (threshold={stall_ticks}t)"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test in-bowl tactile step-down probing & arm torque guard at a known bowl (x, y)."
    )
    parser.add_argument(
        "--xy",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        default=[0.200, 0.000],
        help="Bowl center (x, y) in meters in SO-101 base frame (default: 0.200 0.000).",
    )
    parser.add_argument(
        "--rim-height-mm",
        type=float,
        default=None,
        help="Bowl rim height in mm (default: workspace.bowl_picking.default_bowl_rim_z_m).",
    )
    parser.add_argument(
        "--bowl-radius-mm",
        type=float,
        default=None,
        help="Bowl outer radius in mm (default: workspace.bowl_picking.default_bowl_radius_m).",
    )
    parser.add_argument(
        "--start-z-mm",
        type=float,
        default=None,
        help="Initial pick Z inside the bowl in mm (default: rim_height_mm - 20mm).",
    )
    parser.add_argument(
        "--pitch",
        default="auto",
        help="Bowl descent pitch in deg (-90, -75, -65, ...) or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--item",
        choices=("marshmallow", "sugar_cube", "rigid_object"),
        default="marshmallow",
        help="Item grip profile from hardware.yaml (default: marshmallow).",
    )
    parser.add_argument("--open-pct", type=float, default=None, help="Override open jaw percentage.")
    parser.add_argument("--retract-mm", type=float, default=None, help="Override retract lift per step (default: 12mm).")
    parser.add_argument("--descend-mm", type=float, default=None, help="Override descend distance per step (default: 18mm).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max probe steps (default: 10).")
    parser.add_argument("--min-z-mm", type=float, default=None, help="Override minimum Z floor guard in mm (default: 8mm).")
    parser.add_argument("--arm-load-delta", type=int, default=None, help="Override signed arm-joint load delta (default: 150).")
    parser.add_argument(
        "--arm-min-lag",
        type=int,
        default=None,
        help="Override min tracking lag (ticks) required for in-flight load_delta (default: 16).",
    )
    parser.add_argument("--arm-load-max", type=int, default=None, help="Override absolute arm-joint load ceiling (default: 600).")
    parser.add_argument("--arm-stall-ticks", type=int, default=None, help="Override arm stall lag ticks (default: 30).")
    parser.add_argument("--grip-trace", action="store_true", help="Print per-step gripper tactile close telemetry.")
    parser.add_argument(
        "--no-release",
        action="store_true",
        help="Keep item held when returning home instead of releasing it back into the bowl.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Simulate without moving physical servos.")
    parser.add_argument("--config", default="config/hardware.yaml", help="Path to hardware.yaml.")
    parser.add_argument("--port", default=None, help="Override Feetech serial port.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    cfg = load_hardware_config(args.config)
    try:
        run_bowl_probe_debug(
            cfg,
            x_m=float(args.xy[0]),
            y_m=float(args.xy[1]),
            rim_height_mm=args.rim_height_mm,
            bowl_radius_mm=args.bowl_radius_mm,
            start_z_mm=args.start_z_mm,
            pitch_mode=args.pitch,
            item_type=args.item,
            open_pct_override=args.open_pct,
            retract_mm=args.retract_mm,
            descend_mm=args.descend_mm,
            max_steps=args.max_steps,
            min_z_mm=args.min_z_mm,
            arm_load_delta=args.arm_load_delta,
            arm_load_delta_min_lag_ticks=args.arm_min_lag,
            arm_load_max=args.arm_load_max,
            arm_stall_ticks=args.arm_stall_ticks,
            grip_trace=bool(args.grip_trace),
            release_back=not bool(args.no_release),
            dry_run=bool(args.dry_run),
            port_override=args.port,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
