"""Safe (torque-OFF) SO-101 joint angle monitor, calibration auditor, and servo polarity wizard."""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import load_hardware_config, update_yaml_numeric_keys
from src.hardware.arm import SafeSO101Arm
from scripts.measure_base_height import measure_base_height_from_pose  # noqa: F401 (backward-compat re-export)
from src.hardware.feetech_bus import (
    DEFAULT_SO101_MOTOR_IDS,
    STS_STEPS_PER_REV,
    ArmCalibration,
    FeetechArmBus,
    JointCalibration,
    joints_to_ticks,
    ticks_to_joints,
)
from src.skills.ik_controller import (
    ARM_JOINTS,
    SO101Kinematics,
    _build_vertical_z_steps,
    _try_solve_ik_within_limits,
    parse_joint_limits,
)
from src.skills.pick_planner import apply_radial_reach_comp_xy, compute_radial_sag_comp_m

# Positive direction prompts matching SO101Kinematics conventions
_SIGN_PROMPTS: list[tuple[str, str]] = [
    ("shoulder_pan", "Rotate base ~30 deg to the LEFT (+y looking out from the arm)"),
    ("shoulder_lift", "Tilt ONLY the upper arm ~30 deg FORWARD toward the mat"),
    ("elbow_flex", "Bend ONLY the forearm ~45 deg FORWARD/DOWN"),
    ("wrist_flex", "Bend ONLY the wrist/gripper ~45 deg DOWN toward the mat"),
    ("wrist_roll", "Twist ONLY wrist_roll ~45 deg CLOCKWISE (looking down at gripper)"),
]

_WRAP_MARGIN_TICKS = 400


@dataclass(frozen=True)
class JointAudit:
    """Health summary for one calibrated STS3215 joint."""

    joint: str
    status: str
    reason: str


def audit_joint_calibration(joint: str, jc: JointCalibration) -> JointAudit:
    """Check whether a joint's calibration is safely away from the 0/4095 encoder wrap boundary."""
    if jc.min_tick >= jc.max_tick:
        return JointAudit(joint, "ERROR", f"min_tick ({jc.min_tick}) >= max_tick ({jc.max_tick})")
    if jc.min_tick < _WRAP_MARGIN_TICKS or jc.max_tick > (STS_STEPS_PER_REV - 1 - _WRAP_MARGIN_TICKS):
        return JointAudit(
            joint,
            "WARN_NEAR_WRAP",
            (
                f"range [{jc.min_tick}, {jc.max_tick}] is within {_WRAP_MARGIN_TICKS} ticks of "
                "0/4095 wrap boundary — consider physically re-centering the horn near tick 2048"
            ),
        )
    if jc.zero_tick < jc.min_tick or jc.zero_tick > jc.max_tick:
        return JointAudit(
            joint,
            "WARN_ZERO_OUTSIDE",
            f"zero_tick ({jc.zero_tick}) outside recorded range [{jc.min_tick}, {jc.max_tick}]",
        )
    span_deg = (jc.max_tick - jc.min_tick) * 360.0 / STS_STEPS_PER_REV
    return JointAudit(joint, "OK", f"zero={jc.zero_tick}, range=[{jc.min_tick}, {jc.max_tick}] (~{span_deg:.0f} deg)")


def _run_audit(bus: FeetechArmBus, cal: ArmCalibration) -> None:
    motor_ids = {j: cal.joints[j].motor_id for j in ARM_JOINTS}
    print("\n=== SO-101 Servo Ping & Calibration Audit ===")
    ticks = bus.read_all_positions(motor_ids)
    poses = ticks_to_joints(ticks, cal)

    for joint in ARM_JOINTS:
        mid = motor_ids[joint]
        model = bus.ping(mid)
        audit = audit_joint_calibration(joint, cal.joints[joint])
        unit = "%" if joint == "gripper" else "deg"
        model_str = f"model={model}" if model is not None else "NO_PING"
        print(
            f"  {joint:14s} (ID {mid}, {model_str}): "
            f"now={poses[joint]:6.1f} {unit:3s} (tick={ticks[joint]:4d}) | [{audit.status}] {audit.reason}"
        )


def _run_live(bus: FeetechArmBus, cal: ArmCalibration, hz: float = 10.0) -> None:
    motor_ids = {j: cal.joints[j].motor_id for j in ARM_JOINTS}
    print("\n=== Live Joint Monitor (Torque OFF — move arm by hand, Ctrl+C to stop) ===")
    dt = 1.0 / max(1.0, hz)
    try:
        while True:
            ticks = bus.read_all_positions(motor_ids)
            poses = ticks_to_joints(ticks, cal)
            parts = [
                f"{j}:{poses[j]:6.1f}{'%' if j == 'gripper' else '°'}({ticks[j]})"
                for j in ARM_JOINTS
            ]
            sys.stdout.write("\r" + " | ".join(parts) + "   ")
            sys.stdout.flush()
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopped live monitor.")


def _update_home_pose_in_yaml(config_path: str | Path, home_deg: dict[str, float]) -> bool:
    """Update `arm.home_pose_deg` entries in-place while preserving comments."""
    return update_yaml_numeric_keys(config_path, home_deg, decimals=1, section_header="home_pose_deg")


def _run_capture_home(bus: FeetechArmBus, cal: ArmCalibration, config_path: str) -> None:
    motor_ids = {j: cal.joints[j].motor_id for j in ARM_JOINTS}
    print("\n=== Capture Folded Rest Pose (Torque OFF) ===")
    input("Fold the arm into its natural resting folded position on the desk, then press Enter...")
    ticks = bus.read_all_positions(motor_ids)
    poses = {j: round(v, 1) for j, v in ticks_to_joints(ticks, cal).items()}

    print("\n=== Folded home_pose_deg for config/hardware.yaml under `arm:` ===")
    print("  home_pose_deg:")
    for j in ARM_JOINTS:
        print(f"    {j}: {poses[j]:.1f}")

    ans = input(f"\nUpdate arm.home_pose_deg in {config_path}? [y/N]: ").strip().lower()
    if ans in ("y", "yes"):
        if _update_home_pose_in_yaml(config_path, poses):
            print(f"Updated home_pose_deg in {config_path}.")
        else:
            print(f"Could not update {config_path} in-place; paste the block above manually.")


def fit_gripper_width_range(
    pct_low: float,
    width_low_m: float,
    pct_high: float,
    width_high_m: float,
) -> tuple[float, float]:
    """Fit linear (min_jaw_width_m, max_jaw_width_m) at 0% and 100% from 2 jaw gap samples."""
    if width_high_m <= width_low_m:
        raise ValueError("High jaw gap must exceed low jaw gap.")
    if pct_high <= pct_low:
        raise ValueError(
            f"Gripper % at {width_high_m*100:.1f}cm ({pct_high:.1f}%) must exceed % at "
            f"{width_low_m*100:.1f}cm ({pct_low:.1f}%)."
        )
    pct_per_m = (pct_high - pct_low) / (width_high_m - width_low_m)
    min_w = width_low_m - (pct_low / pct_per_m)
    max_w = width_low_m + ((100.0 - pct_low) / pct_per_m)
    return round(min_w, 4), round(max_w, 4)


def _update_jaw_widths_in_yaml(config_path: str | Path, min_w_m: float, max_w_m: float) -> bool:
    """Update min_jaw_width_m and max_jaw_width_m in config/hardware.yaml preserving comments."""
    return update_yaml_numeric_keys(
        config_path,
        {"min_jaw_width_m": min_w_m, "max_jaw_width_m": max_w_m},
        decimals=4,
    )


def _run_calibrate_gripper(
    bus: FeetechArmBus,
    cal: ArmCalibration,
    config_path: str,
    low_cm: float = 2.0,
    high_cm: float = 5.0,
) -> None:
    grip_cal = cal.joints["gripper"]
    mid = grip_cal.motor_id
    print("\n=== 2-Point Gripper Width Calibration (Torque OFF) ===")

    input(f"Place jaws cleanly at {low_cm:.1f} cm apart (e.g. around a {low_cm:.1f} cm spacer), then press Enter...")
    tick_low = bus.read_position(mid)
    pct_low = grip_cal.tick_to_pct(tick_low)
    print(f"  Recorded {low_cm:.1f} cm: tick={tick_low} ({pct_low:.1f}%)")

    input(f"Place jaws cleanly at {high_cm:.1f} cm apart (e.g. around a {high_cm:.1f} cm spacer), then press Enter...")
    tick_high = bus.read_position(mid)
    pct_high = grip_cal.tick_to_pct(tick_high)
    print(f"  Recorded {high_cm:.1f} cm: tick={tick_high} ({pct_high:.1f}%)")

    min_w_m, max_w_m = fit_gripper_width_range(pct_low, low_cm / 100.0, pct_high, high_cm / 100.0)
    print("\n=== Fitted Gripper Gap Mapping ===")
    print(f"  min_jaw_width_m (  0%): {min_w_m:.4f} m ({min_w_m * 100:.2f} cm)")
    print(f"  max_jaw_width_m (100%): {max_w_m:.4f} m ({max_w_m * 100:.2f} cm)")
    for sample_pct in (0, 25, 50, 75, 100):
        gap_cm = (min_w_m + (sample_pct / 100.0) * (max_w_m - min_w_m)) * 100.0
        print(f"    {sample_pct:3d}% -> {gap_cm:.2f} cm")

    ans = input(f"\nUpdate min_jaw_width_m & max_jaw_width_m in {config_path}? [y/N]: ").strip().lower()
    if ans in ("y", "yes"):
        if _update_jaw_widths_in_yaml(config_path, min_w_m, max_w_m):
            print(f"Updated gripper jaw calibration in {config_path}.")
        else:
            print(f"Could not update {config_path} in-place; paste the values above manually.")


def _run_test_grip(cfg: dict, threshold_override: int | None = None, delta_override: int | None = None) -> None:
    profiles = cfg["workspace"]["gripper_profiles"]
    contact_cfg = profiles.get("contact_detection", {})
    load_thresh = int(threshold_override if threshold_override is not None else contact_cfg.get("load_threshold", 270))
    load_delta = int(delta_override if delta_override is not None else contact_cfg.get("load_delta", 65))
    torque_limit = int(contact_cfg.get("torque_limit", 450))
    squeeze_extra = float(contact_cfg.get("squeeze_extra_pct", 3.0))
    min_w = float(profiles.get("min_jaw_width_m", 0.0))
    max_w = float(profiles.get("max_jaw_width_m", 0.055))

    print(f"\n=== STS3215 Contact-Detection Grip Bench Test (load_delta={load_delta}, cap={load_thresh}) ===")
    with SafeSO101Arm(cfg["arm"]) as arm:
        pose = arm.get_current_pose_deg()
        pose["gripper"] = 70.0
        arm.move_to_joints(pose, duration_s=0.6)
        input("Hold a marshmallow/object between jaws (or leave empty to test empty stop), then press Enter...")
        res = arm.close_gripper_until_contact(
            min_close_pct=0.0,
            load_threshold=load_thresh,
            load_delta=load_delta,
            torque_limit=torque_limit,
            squeeze_extra_pct=squeeze_extra,
            trace=True,
        )
        est_gap_cm = (min_w + (res.final_pct / 100.0) * (max_w - min_w)) * 100.0
        print(
            f"  Result: contact_detected={res.contact_detected} | final={res.final_pct:.1f}% "
            f"(~{est_gap_cm:.2f} cm) | peak_load={res.peak_load}/1000 | peak_current={res.peak_current_ma:.0f} mA"
        )
        input("Press Enter to open jaws and release torque...")
        pose["gripper"] = 60.0
        arm.move_to_joints(pose, duration_s=0.5)


def _run_sign_wizard(bus: FeetechArmBus, motor_ids: dict[str, int]) -> None:
    print("\n=== Interactive Servo Direction / Polarity Wizard (Torque OFF) ===")
    print("First, hold the arm STRAIGHT UPRIGHT (flagpole pose, gripper half-open).")
    input("Press Enter to capture baseline upright ticks...")
    baseline = bus.read_all_positions(motor_ids)

    signs: dict[str, float] = {}
    min_delta_ticks = 90  # ~8 degrees minimum to avoid noise/accidental bumps

    for joint, instruction in _SIGN_PROMPTS:
        mid = motor_ids[joint]
        while True:
            input(f"\n[{joint} (ID {mid})] {instruction}, then press Enter...")
            after = bus.read_position(mid)
            delta = after - baseline[joint]
            if abs(delta) < min_delta_ticks:
                print(
                    f"  Only moved {delta:+d} ticks (~{delta * 360 / STS_STEPS_PER_REV:+.1f} deg). "
                    "Move the joint a bit farther and press Enter again."
                )
                continue
            sign = 1.0 if delta > 0 else -1.0
            signs[joint] = sign
            deg = delta * 360.0 / STS_STEPS_PER_REV
            print(f"  Recorded delta={delta:+d} ticks ({deg:+.1f} deg) -> joint_signs.{joint}: {sign}")
            # Return joint near upright or update baseline for clean isolation
            baseline = bus.read_all_positions(motor_ids)
            break

    # Check gripper open vs closed direction
    input("\n[gripper (ID 6)] Hold gripper CLOSED, then press Enter...")
    closed_tick = bus.read_position(motor_ids["gripper"])
    input("[gripper (ID 6)] Hold gripper WIDE OPEN, then press Enter...")
    open_tick = bus.read_position(motor_ids["gripper"])
    grip_delta = open_tick - closed_tick
    print(f"  Gripper closed={closed_tick}, open={open_tick} (delta={grip_delta:+d} ticks)")
    if grip_delta <= 0:
        print(
            "  WARNING: Open tick <= Closed tick! Our code assumes 0%=closed (min_tick) and "
            "100%=open (max_tick). Physically check servo mounting/horn or invert gripper mapping."
        )
    else:
        print("  Gripper direction OK (open > closed).")

    print("\n=== Paste this verified block into config/hardware.yaml under `kinematics:` ===")
    print("  joint_signs:")
    for joint in ARM_JOINTS:
        print(f"    {joint}: {signs.get(joint, 1.0)}")


_XYZ_STEP_PRESETS_M = {
    "1": 0.001,
    "0.001": 0.001,
    "5": 0.005,
    "0.005": 0.005,
    "0": 0.010,
    "10": 0.010,
    "0.010": 0.010,
    "0.01": 0.010,
}


def resolve_two_angle_jog_ik(
    ik: SO101Kinematics,
    x_m: float,
    y_m: float,
    z_m: float,
    pitch_mode: str = "auto",
    gripper_pct: float = 0.0,
    limits: dict[str, tuple[float, float]] | None = None,
    kin_cfg: dict | None = None,
) -> tuple[float, dict[str, float]]:
    """Solve IK using only -90 deg or -20 deg (applying radial comp if `kin_cfg` is provided)."""
    cx, cy = apply_radial_reach_comp_xy(x_m, y_m, kin_cfg) if kin_cfg else (x_m, y_m)
    cz = z_m + (compute_radial_sag_comp_m(x_m, y_m, kin_cfg) if kin_cfg else 0.0)
    if pitch_mode in ("-90", "-20"):
        p_deg = float(pitch_mode)
        joints = _try_solve_ik_within_limits(ik, (cx, cy, cz), gripper_pct, 0.0, p_deg, limits)
        if joints is None:
            ik.solve_ik(cx, cy, cz, gripper_pct=gripper_pct, wrist_roll_deg=0.0, pitch_deg=p_deg)
            raise ValueError(f"Target ({x_m:.3f}, {y_m:.3f}, {z_m:.3f})m outside joint limits at pitch={p_deg:.0f}deg.")
        return p_deg, joints

    for p_deg in (-90.0, -20.0):
        joints = _try_solve_ik_within_limits(ik, (cx, cy, cz), gripper_pct, 0.0, p_deg, limits)
        if joints is not None:
            return p_deg, joints

    ik.solve_ik(cx, cy, cz, gripper_pct=gripper_pct, wrist_roll_deg=0.0, pitch_deg=-20.0)
    raise ValueError(f"Target ({x_m:.3f}, {y_m:.3f}, {z_m:.3f})m unreachable at -90 or -20 deg.")


def parse_xyz_jog_command(raw: str, current_step_m: float = 0.001) -> tuple[str, Any]:
    """Parse one interactive XYZ micro-jog line (step presets 0.001/0.005/0.010m, WASD/UN, jump, pitch, gripper)."""
    txt = raw.strip().lower()
    if txt in {"q", "quit", "exit", "h", "home"}:
        return ("quit", None)
    if txt in _XYZ_STEP_PRESETS_M:
        return ("step", _XYZ_STEP_PRESETS_M[txt])
    if txt == "p":
        return ("toggle_pitch", None)
    if txt == "o":
        return ("gripper", 75.0)
    if txt == "c":
        return ("gripper", 0.0)

    parts = txt.split()
    if not parts:
        raise ValueError("Empty command.")
    if parts[0] == "step" and len(parts) == 2:
        step_val = float(parts[1])
        if step_val <= 0.0:
            raise ValueError("Step size must be positive.")
        return ("step", step_val)
    if parts[0] == "g" and len(parts) == 2:
        return ("gripper", max(0.0, min(100.0, float(parts[1]))))

    axis_map = {
        "w": (1.0, 0.0, 0.0),
        "s": (-1.0, 0.0, 0.0),
        "a": (0.0, 1.0, 0.0),
        "d": (0.0, -1.0, 0.0),
        "u": (0.0, 0.0, 1.0),
        "n": (0.0, 0.0, -1.0),
    }
    if parts[0] in axis_map and len(parts) in (1, 2):
        step_m = float(parts[1]) if len(parts) == 2 else float(current_step_m)
        ux, uy, uz = axis_map[parts[0]]
        return ("delta", (ux * step_m, uy * step_m, uz * step_m))

    if len(parts) == 3:
        return ("goto", (float(parts[0]), float(parts[1]), float(parts[2])))

    raise ValueError(f"Unrecognized command: '{raw}'")


_PID_PRESETS: dict[str, dict[str, dict[str, int]]] = {
    "stock": {
        j: {"p": 16, "d": 32, "i": 0, "cw_dead": 1, "ccw_dead": 1}
        for j in ARM_JOINTS
    },
    "firm": {
        "shoulder_pan": {"p": 24, "d": 32, "i": 4, "cw_dead": 1, "ccw_dead": 1},
        "shoulder_lift": {"p": 32, "d": 32, "i": 6, "cw_dead": 1, "ccw_dead": 1},
        "elbow_flex": {"p": 32, "d": 32, "i": 6, "cw_dead": 1, "ccw_dead": 1},
        "wrist_flex": {"p": 28, "d": 32, "i": 4, "cw_dead": 1, "ccw_dead": 1},
        "wrist_roll": {"p": 16, "d": 32, "i": 0, "cw_dead": 1, "ccw_dead": 1},
        "gripper": {"p": 16, "d": 32, "i": 0, "cw_dead": 1, "ccw_dead": 1},
    },
}


def parse_pid_command(raw: str, motor_ids: dict[str, int]) -> tuple[str, Any]:
    """Parse an interactive --pid inspector/tuner command."""
    txt = raw.strip().lower()
    if not txt or txt in {"r", "refresh"}:
        return ("refresh", None)
    if txt in {"q", "quit", "exit"}:
        return ("quit", None)

    parts = txt.split()
    if parts[0] == "preset" and len(parts) == 2 and parts[1] in _PID_PRESETS:
        return ("preset", _PID_PRESETS[parts[1]])
    if parts[0] == "hold" and len(parts) in (1, 4):
        xyz = (0.300, 0.000, 0.020) if len(parts) == 1 else (float(parts[1]), float(parts[2]), float(parts[3]))
        return ("hold", xyz)

    # Resolve target motor ID from joint name or numeric ID
    id_to_joint = {int(mid): j for j, mid in motor_ids.items()}
    if parts[0] in motor_ids:
        target_id = int(motor_ids[parts[0]])
    elif parts[0].isdigit() and int(parts[0]) in id_to_joint:
        target_id = int(parts[0])
    else:
        raise ValueError(f"Unrecognized command or joint '{parts[0]}'.")

    if len(parts) < 2:
        raise ValueError("Provide values: e.g. 'shoulder_lift 32 32 6 1' or '2 p=32 i=6'")

    updates: dict[str, int] = {}
    if any("=" in tok for tok in parts[1:]):
        for tok in parts[1:]:
            if "=" not in tok:
                raise ValueError(f"Expected key=val token, got '{tok}'")
            k, v = tok.split("=", 1)
            val = int(v)
            if k in {"p", "d", "i"}:
                updates[k] = max(0, min(254, val))
            elif k in {"dead", "deadband"}:
                updates["cw_dead"] = max(0, min(32, val))
                updates["ccw_dead"] = max(0, min(32, val))
            elif k in {"cw", "cw_dead"}:
                updates["cw_dead"] = max(0, min(32, val))
            elif k in {"ccw", "ccw_dead"}:
                updates["ccw_dead"] = max(0, min(32, val))
            else:
                raise ValueError(f"Unknown PID field '{k}' (use p, d, i, dead, cw_dead, ccw_dead)")
    else:
        nums = [int(tok) for tok in parts[1:]]
        if len(nums) > 4:
            raise ValueError("Too many numbers (expected: <p> [<d> [<i> [<dead>]]]).")
        keys = ("p", "d", "i", "dead")
        for k, val in zip(keys, nums):
            if k == "dead":
                updates["cw_dead"] = max(0, min(32, val))
                updates["ccw_dead"] = max(0, min(32, val))
            else:
                updates[k] = max(0, min(254, val))

    return ("set", (target_id, id_to_joint[target_id], updates))


def _print_pid_table(bus: FeetechArmBus, motor_ids: dict[str, int]) -> None:
    print("\n=== STS3215 Power & PID Table ===")
    print("  Joint          ID |  Volt  Temp | MaxTrq TrqLim |   P   D   I | Dead(CW/CCW)")
    print("  " + "-" * 74)
    for joint in ARM_JOINTS:
        mid = motor_ids[joint]
        info = bus.read_pid_and_power(mid)
        v_warn = "!" if info["voltage_v"] < 6.8 else " "
        print(
            f"  {joint:14s} {mid:2d} | {info['voltage_v']:4.1f}V{v_warn} {info['temp_c']:3d}C | "
            f"{info['max_torque']:6d} {info['torque_limit']:6d} | "
            f"{info['p']:3d} {info['d']:3d} {info['i']:3d} | "
            f"{info['cw_dead']:2d} / {info['ccw_dead']:2d}"
        )


def _run_pid_hold_test(
    cfg: dict,
    motor_ids: dict[str, int],
    xyz: tuple[float, float, float],
    *,
    port_override: str | None = None,
) -> None:
    ik = SO101Kinematics(cfg["kinematics"])
    limits = parse_joint_limits(cfg.get("arm"))
    pitch_deg, cmd_joints = resolve_two_angle_jog_ik(ik, xyz[0], xyz[1], xyz[2], pitch_mode="auto", limits=limits)
    arm_cfg = {**cfg["arm"], "port": port_override or cfg["arm"]["port"]}
    print(f"\nRunning live torque-ON hold test at {xyz} (pitch={pitch_deg:.1f} deg)...")
    with SafeSO101Arm(arm_cfg, dry_run=False) as arm:
        try:
            arm.move_home()
            _move_xyz_safely(
                arm, ik, xyz[0], xyz[1], xyz[2], pitch_deg=pitch_deg, gripper_pct=0.0, limits=limits, lift_first=True
            )
            time.sleep(0.6)
            live = arm.get_current_pose_deg()
            fk = ik.solve_fk(live)
            print(f"  Req: ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})m | Enc FK: ({fk[0]:.4f}, {fk[1]:.4f}, {fk[2]:.4f})m")
            assert arm._bus is not None
            for joint in ARM_JOINTS:
                err = live[joint] - cmd_joints[joint]
                load = arm._bus.read_load(motor_ids[joint])
                cur_ma = arm._bus.read_current_ma(motor_ids[joint])
                print(
                    f"  {joint:14s}: cmd={cmd_joints[joint]:7.2f} live={live[joint]:7.2f} "
                    f"(err={err:+6.2f}) | load={load:+5d} cur={cur_ma:5.0f}mA"
                )
        finally:
            try:
                safe_j = _try_solve_ik_within_limits(ik, (xyz[0], xyz[1], xyz[2] + 0.05), 0.0, 0.0, pitch_deg, limits)
                if safe_j is not None:
                    arm.move_to_joints(safe_j, duration_s=0.7)
            except Exception:
                pass
            arm.move_home()


def _run_pid_tuner(
    bus: FeetechArmBus,
    cal: ArmCalibration | None,
    cfg: dict,
    motor_ids: dict[str, int],
    *,
    port_override: str | None = None,
) -> None:
    _ = cal
    _print_pid_table(bus, motor_ids)
    print(
        "\nCommands: '<joint|id> <p> [<d> [<i> [<dead>]]]' (e.g. 'shoulder_lift 32 32 6 1') | "
        "'2 p=32 i=6' | 'preset stock' / 'preset firm' | 'hold [x y z]' | 'r' refresh | 'q' quit"
    )
    while True:
        try:
            raw = input("[pid]> ")
        except EOFError:
            break
        try:
            action, payload = parse_pid_command(raw, motor_ids)
        except ValueError as exc:
            print(f"  {exc}")
            continue

        if action == "quit":
            break
        if action == "refresh":
            _print_pid_table(bus, motor_ids)
            continue
        if action == "preset":
            bus.set_torque(list(motor_ids.values()), enabled=False)
            for joint, vals in payload.items():
                bus.write_pid(motor_ids[joint], **vals)
            print("  Applied preset to all 6 servos.")
            _print_pid_table(bus, motor_ids)
            continue
        if action == "set":
            mid, jname, updates = payload
            bus.set_torque([mid], enabled=False)
            bus.write_pid(mid, **updates)
            print(f"  Updated {jname} (ID {mid}): {updates}")
            _print_pid_table(bus, motor_ids)
            continue
        if action == "hold":
            bus.close()
            try:
                _run_pid_hold_test(cfg, motor_ids, payload, port_override=port_override)
            finally:
                bus.open()
                bus.set_torque(list(motor_ids.values()), enabled=False)
            _print_pid_table(bus, motor_ids)


def _move_xyz_safely(
    arm: SafeSO101Arm,
    ik: SO101Kinematics,
    x_m: float,
    y_m: float,
    z_m: float,
    *,
    pitch_deg: float,
    gripper_pct: float,
    limits: dict[str, tuple[float, float]],
    lift_first: bool = True,
) -> dict[str, float]:
    if lift_first:
        cur = arm.get_current_pose_deg()
        cx, cy, cz = ik.solve_fk(cur)
        transit_z = max(cz + 0.04, z_m + 0.045, 0.090)
        lift_try = _try_solve_ik_within_limits(ik, (cx, cy, transit_z), gripper_pct, 0.0, -90.0, limits) or _try_solve_ik_within_limits(
            ik, (cx, cy, transit_z), gripper_pct, 0.0, -20.0, limits
        )
        if lift_try is not None:
            arm.move_to_joints(lift_try, duration_s=0.9)
        hover_z = max(z_m + 0.045, 0.055)
        hover = _try_solve_ik_within_limits(ik, (x_m, y_m, hover_z), gripper_pct, 0.0, pitch_deg, limits)
        if hover is not None:
            arm.move_to_joints(hover, duration_s=1.1)
            z_wps = _build_vertical_z_steps(
                ik,
                x_m,
                y_m,
                hover_z,
                z_m,
                gripper_pct,
                0.0,
                pitch_deg,
                limits,
                step_m=0.008,
                final_label="XYZ_TARGET",
                mid_prefix="XYZ_Z_STEP",
                total_duration_s=0.8,
            )
            if z_wps is not None:
                for wp in z_wps:
                    arm.move_to_joints(wp.joints_deg, duration_s=wp.duration_s)
                return z_wps[-1].joints_deg

    target_joints = ik.solve_ik(x_m, y_m, z_m, gripper_pct=gripper_pct, wrist_roll_deg=0.0, pitch_deg=pitch_deg)
    arm.move_to_joints(target_joints, duration_s=0.30)
    return target_joints


def _print_xyz_telemetry(
    ik: SO101Kinematics,
    arm: SafeSO101Arm,
    cal: ArmCalibration | None,
    req_xyz: tuple[float, float, float],
    cmd_xyz: tuple[float, float, float],
    start_xyz: tuple[float, float, float],
    cmd_joints: dict[str, float],
    pitch_deg: float,
    step_m: float,
    *,
    use_comp: bool = True,
) -> None:
    rx, ry, rz = req_xyz
    cx, cy, cz = cmd_xyz
    sx, sy, sz = start_xyz
    live_deg = arm.get_current_pose_deg()
    fk_x, fk_y, fk_z = ik.solve_fk(live_deg)
    live_ticks = joints_to_ticks(live_deg, cal) if cal is not None else {j: 0 for j in ARM_JOINTS}
    dx_mm = (rx - sx) * 1000.0
    dy_mm = (ry - sy) * 1000.0
    dz_mm = (rz - sz) * 1000.0
    sr_m = math.hypot(sx, sy)
    sang_deg = math.degrees(math.atan2(sy, sx)) if sr_m > 1e-6 else 0.0
    r_m = math.hypot(rx, ry)
    ang_deg = math.degrees(math.atan2(ry, rx)) if r_m > 1e-6 else 0.0
    dr_mm = (r_m - sr_m) * 1000.0

    comp_str = "ON" if use_comp else "OFF(--raw)"
    print(
        f"\nOrigXYZ: ({sx:.4f}, {sy:.4f}, {sz:.4f}) m | r={sr_m:.4f}m ang={sang_deg:+.1f}deg "
        f"| pitch={pitch_deg:.1f}deg | comp={comp_str}"
    )
    print(
        f"CurrXYZ: ({rx:.4f}, {ry:.4f}, {rz:.4f}) m | r={r_m:.4f}m ang={ang_deg:+.1f}deg "
        f"| step={step_m:.3f}m ({step_m * 1000:.0f}mm)"
    )
    print(f"Delta  : dx={dx_mm:+.1f}mm dy={dy_mm:+.1f}mm dz={dz_mm:+.1f}mm (dr={dr_mm:+.1f}mm)")
    if abs(cx - rx) > 1e-5 or abs(cy - ry) > 1e-5 or abs(cz - rz) > 1e-5:
        print(f"CmdComp: ({cx:.4f}, {cy:.4f}, {cz:.4f}) m (runtime radial sag + reach comp)")
    print(f"Enc FK : ({fk_x:.4f}, {fk_y:.4f}, {fk_z:.4f}) m")
    for joint in ARM_JOINTS:
        unit = "%" if joint == "gripper" else "deg"
        print(
            f"  {joint:14s}: cmd={cmd_joints[joint]:7.2f} {unit:3s} | "
            f"live={live_deg[joint]:7.2f} {unit:3s} (tick={live_ticks[joint]:4d})"
        )


def _read_xyz_command_line(prompt: str) -> str:
    """Read one instant keypress on interactive TTYs (or full line after 'j'/'g', or from piped stdin)."""
    if not sys.stdin.isatty():
        return input(prompt)
    try:
        import termios
        import tty
    except ImportError:
        return input(prompt)

    sys.stdout.write(prompt)
    sys.stdout.flush()
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    if ch in ("\n", "\r"):
        sys.stdout.write("\n")
        return ""
    if ch == "\x03":
        raise KeyboardInterrupt
    if ch == "\x04":
        raise EOFError

    low = ch.lower()
    if low in {"j", "/", ":"}:
        sys.stdout.write("\n")
        return input("Enter XYZ jump ('x y z' in m) or command: ")
    if low == "g":
        sys.stdout.write("g ")
        sys.stdout.flush()
        rest = input()
        return f"g {rest}"
    sys.stdout.write(ch + "\n")
    sys.stdout.flush()
    return ch


def _run_xyz_jog(
    cfg: dict,
    x_m: float,
    y_m: float,
    z_m: float,
    *,
    pitch_mode: str = "auto",
    step_m: float = 0.001,
    gripper_pct: float = 0.0,
    use_comp: bool = True,
    dry_run: bool = False,
) -> None:
    kin_cfg = cfg["kinematics"]
    ik = SO101Kinematics(kin_cfg)
    limits = parse_joint_limits(cfg.get("arm"))
    cur_step = float(step_m)
    cur_grip = float(gripper_pct)
    start_xyz = (float(x_m), float(y_m), float(z_m))
    rx, ry, rz = start_xyz
    active_kin = kin_cfg if use_comp else None

    def _comp_xyz(tx: float, ty: float, tz: float) -> tuple[float, float, float]:
        if active_kin is None:
            return tx, ty, tz
        cx_, cy_ = apply_radial_reach_comp_xy(tx, ty, active_kin)
        cz_ = tz + compute_radial_sag_comp_m(tx, ty, active_kin)
        return cx_, cy_, cz_

    active_pitch, cmd_joints = resolve_two_angle_jog_ik(
        ik, rx, ry, rz, pitch_mode=pitch_mode, gripper_pct=cur_grip, limits=limits, kin_cfg=active_kin
    )
    cx, cy, cz = _comp_xyz(rx, ry, rz)

    with SafeSO101Arm(cfg["arm"], dry_run=dry_run) as arm:
        cal = arm._calibration
        arm.move_home()
        cmd_joints = _move_xyz_safely(
            arm, ik, cx, cy, cz, pitch_deg=active_pitch, gripper_pct=cur_grip, limits=limits, lift_first=True
        )
        _print_xyz_telemetry(
            ik, arm, cal, (rx, ry, rz), (cx, cy, cz), start_xyz, cmd_joints, active_pitch, cur_step, use_comp=use_comp
        )
        print(
            "\nCommands (instant keypress, no Enter needed): "
            "w/s (+/-X) a/d (+/-Y) u/n (+/-Z) | "
            "1/5/0 (step 0.001/0.005/0.010m) | p (toggle -90/-20) | "
            "g <pct>/o/c | j ('x y z' jump) | h/q (home & exit)"
        )

        try:
            while True:
                try:
                    raw = _read_xyz_command_line(
                        f"[xyz @ ({rx:.4f},{ry:.4f},{rz:.4f}) step={cur_step:.3f}m p={active_pitch:.0f}]> "
                    )
                except EOFError:
                    break
                if not raw.strip():
                    continue
                try:
                    action, payload = parse_xyz_jog_command(raw, current_step_m=cur_step)
                except ValueError as exc:
                    print(f"  {exc}")
                    continue

                if action == "quit":
                    break
                if action == "step":
                    cur_step = float(payload)
                    print(f"  Step size -> {cur_step:.3f} m ({cur_step * 1000:.1f} mm)")
                    continue

                nx, ny, nz = rx, ry, rz
                next_mode = pitch_mode
                next_grip = cur_grip
                lift_jump = False
                if action == "delta":
                    nx, ny, nz = rx + payload[0], ry + payload[1], rz + payload[2]
                elif action == "goto":
                    nx, ny, nz = payload[0], payload[1], payload[2]
                    lift_jump = True
                elif action == "toggle_pitch":
                    next_mode = "-20" if active_pitch <= -89.9 else "-90"
                elif action == "gripper":
                    next_grip = float(payload)

                try:
                    new_pitch, new_joints = resolve_two_angle_jog_ik(
                        ik, nx, ny, nz, pitch_mode=next_mode, gripper_pct=next_grip, limits=limits, kin_cfg=active_kin
                    )
                except ValueError as exc:
                    print(f"  Unreachable: {exc}")
                    continue

                rx, ry, rz = nx, ny, nz
                if action == "goto":
                    start_xyz = (rx, ry, rz)
                active_pitch = new_pitch
                pitch_mode = next_mode
                cur_grip = next_grip
                cx, cy, cz = _comp_xyz(rx, ry, rz)
                cmd_joints = _move_xyz_safely(
                    arm,
                    ik,
                    cx,
                    cy,
                    cz,
                    pitch_deg=active_pitch,
                    gripper_pct=cur_grip,
                    limits=limits,
                    lift_first=lift_jump,
                )
                _print_xyz_telemetry(
                    ik, arm, cal, (rx, ry, rz), (cx, cy, cz), start_xyz, cmd_joints, active_pitch, cur_step, use_comp=use_comp
                )
        finally:
            try:
                safe_z = max(cz + 0.05, 0.085)
                lift_back = _try_solve_ik_within_limits(ik, (cx, cy, safe_z), cur_grip, 0.0, active_pitch, limits)
                if lift_back is not None:
                    arm.move_to_joints(lift_back, duration_s=0.7)
            except Exception:
                pass
            arm.move_home()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect SO-101 joint angles, calibration margins, and servo polarity (Torque OFF)."
    )
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--port", default=None, help="Override serial port.")
    parser.add_argument("--live", action="store_true", help="Continuously stream joint angles & ticks.")
    parser.add_argument("--check-signs", action="store_true", help="Run interactive servo polarity wizard.")
    parser.add_argument("--capture-home", action="store_true", help="Record folded rest pose into home_pose_deg.")
    parser.add_argument(
        "--calibrate-gripper",
        action="store_true",
        help="Calibrate gripper jaw width at 2cm and 5cm into config/hardware.yaml.",
    )
    parser.add_argument("--low-cm", type=float, default=2.0, help="Small gripper gauge width in cm (default: 2.0).")
    parser.add_argument("--high-cm", type=float, default=5.0, help="Large gripper gauge width in cm (default: 5.0).")
    parser.add_argument(
        "--test-grip",
        action="store_true",
        help="Test STS3215 load/current contact detection stationary on the gripper.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Override hard load_threshold cap (0..1000) for --test-grip.",
    )
    parser.add_argument(
        "--delta",
        type=int,
        default=None,
        help="Override baseline load_delta rise (0..1000) for --test-grip.",
    )
    parser.add_argument(
        "--xyz",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Move arm to (X, Y, Z) meters using -90/-20 IK, print servo angles, and enter 0.001m micro-jog loop.",
    )
    parser.add_argument(
        "--pitch",
        choices=("auto", "-90", "-20"),
        default="auto",
        help="Pitch angle policy for --xyz (default: auto = -90 first, -20 fallback).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.001,
        help="Initial micro-jog step size in meters for --xyz (default: 0.001 = 1mm).",
    )
    parser.add_argument(
        "--gripper",
        type=float,
        default=0.0,
        help="Initial gripper opening %% for --xyz (default: 0.0 closed tip).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run --xyz without moving physical servos.")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Disable runtime radial_sag/reach compensation during --xyz (test raw uncompensated IK).",
    )
    parser.add_argument(
        "--pid",
        action="store_true",
        help="Inspect servo voltage, temperature, and STS3215 PID/deadband registers with interactive tuning.",
    )
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    if args.xyz is not None:
        _run_xyz_jog(
            cfg,
            args.xyz[0],
            args.xyz[1],
            args.xyz[2],
            pitch_mode=args.pitch,
            step_m=args.step,
            gripper_pct=args.gripper,
            use_comp=not args.raw,
            dry_run=args.dry_run,
        )
        return
    if args.test_grip:
        _run_test_grip(cfg, threshold_override=args.threshold, delta_override=args.delta)
        return
    arm_cfg = cfg["arm"]
    port = args.port or arm_cfg["port"]
    baudrate = int(arm_cfg.get("baudrate", 1_000_000))
    motor_ids = {j: int(arm_cfg.get("motor_ids", DEFAULT_SO101_MOTOR_IDS)[j]) for j in ARM_JOINTS}

    cal_path = arm_cfg.get("calibration_path", "config/arm_calibration.yaml")
    cal: ArmCalibration | None = None
    try:
        cal = ArmCalibration.load(cal_path)
    except FileNotFoundError:
        if not args.check_signs:
            raise FileNotFoundError(
                f"Calibration file not found at {cal_path}. Run scripts/calibrate_arm.py first "
                "or pass --check-signs to check raw servo directions."
            )

    bus = FeetechArmBus(port=port, baudrate=baudrate)
    bus.open()
    try:
        bus.set_torque(list(motor_ids.values()), enabled=False)
        if cal is not None:
            _run_audit(bus, cal)
        if args.pid:
            _run_pid_tuner(bus, cal, cfg, motor_ids, port_override=args.port)
        elif args.check_signs:
            _run_sign_wizard(bus, motor_ids)
        elif args.capture_home:
            assert cal is not None
            _run_capture_home(bus, cal, args.config)
        elif args.calibrate_gripper:
            assert cal is not None
            _run_calibrate_gripper(bus, cal, args.config, low_cm=args.low_cm, high_cm=args.high_cm)
        elif args.live:
            assert cal is not None
            _run_live(bus, cal)
    finally:
        bus.close()


if __name__ == "__main__":
    main()
