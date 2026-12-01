"""Two-stage SO-101 base_height_m calibration: torque-OFF sample -> home -> under-torque 1mm Z trim."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from src.config import load_hardware_config, update_yaml_numeric_keys
from src.hardware.arm import SafeSO101Arm
from src.hardware.feetech_bus import (
    DEFAULT_SO101_MOTOR_IDS,
    ArmCalibration,
    FeetechArmBus,
    ticks_to_joints,
)
from src.skills.ik_controller import (
    ARM_JOINTS,
    SO101Kinematics,
    _try_solve_ik_within_limits,
    parse_joint_limits,
)

_STEP_PRESETS_M = {
    "1": 0.001,
    "0.001": 0.001,
    "5": 0.005,
    "0.005": 0.005,
    "0": 0.010,
    "10": 0.010,
    "0.010": 0.010,
    "0.01": 0.010,
}


def compute_pitch_deg_from_pose(ik: SO101Kinematics, pose_deg: dict[str, float]) -> float:
    """Compute end-effector pitch angle in degrees (-90 = straight down) from joint angles."""
    raw_deg = {
        j: (float(pose_deg[j]) - ik.offsets[j]) / ik.signs[j]
        for j in ("shoulder_lift", "elbow_flex", "wrist_flex")
    }
    theta1 = (math.pi / 2.0) - math.radians(raw_deg["shoulder_lift"]) - ik.dogleg_rad
    elbow_rad = math.radians(raw_deg["elbow_flex"]) - ik.dogleg_rad
    theta2 = theta1 - elbow_rad
    theta3 = theta2 - math.radians(raw_deg["wrist_flex"])
    return math.degrees(theta3)


def measure_base_height_from_pose(
    ik: SO101Kinematics,
    pose_deg: dict[str, float],
    z_ref_m: float = 0.0,
) -> tuple[float, tuple[float, float, float]]:
    """Infer kinematics.base_height_m from a pose touching known height `z_ref_m`."""
    fk_x, fk_y, fk_z = ik.solve_fk(pose_deg)
    measured = ik.base_height_m + (float(z_ref_m) - fk_z)
    return round(measured, 4), (fk_x, fk_y, fk_z)


def parse_height_trim_command(raw: str, current_step_m: float = 0.001) -> tuple[str, Any]:
    """Parse one interactive u/n Z-trim line for base_height_m calibration."""
    txt = raw.strip().lower()
    if not txt:
        raise ValueError("Empty command.")
    if txt in {"y", "yes", "s", "save", "accept"}:
        return ("save", None)
    if txt in {"q", "quit", "exit"}:
        return ("quit", None)
    if txt in _STEP_PRESETS_M:
        return ("step", _STEP_PRESETS_M[txt])
    if txt == "u":
        return ("dz", float(current_step_m))
    if txt == "n":
        return ("dz", -float(current_step_m))

    parts = txt.split()
    if parts[0] in {"u", "n"} and len(parts) == 2:
        step_m = float(parts[1])
        return ("dz", step_m if parts[0] == "u" else -step_m)

    raise ValueError(f"Unrecognized command: '{raw}'")


def _read_single_key_or_line(prompt: str) -> str:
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
        return "y"
    if ch == "\x03":
        raise KeyboardInterrupt
    if ch == "\x04":
        raise EOFError
    sys.stdout.write(ch + "\n")
    sys.stdout.flush()
    return ch


def _print_height_status(
    ik: SO101Kinematics,
    live_pose: dict[str, float],
    *,
    cmd_z: float,
    torque_off_z: float,
    old_h: float,
    z_ref_m: float,
    step_m: float,
    pitch_deg: float,
) -> float:
    measured, (fk_x, fk_y, fk_z) = measure_base_height_from_pose(ik, live_pose, z_ref_m=z_ref_m)
    sag_diff_mm = (cmd_z - torque_off_z) * 1000.0
    delta_old_cm = (measured - old_h) * 100.0
    print(
        f"  xy=({fk_x:+.4f}, {fk_y:+.4f})m pitch={pitch_deg:.1f}deg | "
        f"cmd_z={cmd_z:+.4f}m fk_z={fk_z:+.4f}m (trim={sag_diff_mm:+.1f}mm) | "
        f"base_height_m={measured:.4f}m (vs cfg {delta_old_cm:+.2f}cm) | step={step_m:.3f}m"
    )
    return measured


def run_measure_base_height(
    cfg: dict[str, Any],
    config_path: str | Path,
    *,
    z_ref_m: float = 0.0,
    step_m: float = 0.001,
    once: bool = False,
    port_override: str | None = None,
    dry_run: bool = False,
) -> None:
    """Sample torque-OFF pose touching z_ref_m, home, return to those joint angles, and u/n trim 1mm."""
    arm_cfg = cfg["arm"]
    port = port_override or arm_cfg["port"]
    baudrate = int(arm_cfg.get("baudrate", 1_000_000))
    motor_ids = {j: int(arm_cfg.get("motor_ids", DEFAULT_SO101_MOTOR_IDS)[j]) for j in ARM_JOINTS}
    cal_path = arm_cfg.get("calibration_path", "config/arm_calibration.yaml")
    cal = ArmCalibration.load(cal_path)

    ik = SO101Kinematics(cfg["kinematics"])
    ik_jog = SO101Kinematics({**cfg["kinematics"], "min_z_m": -0.100})
    limits = parse_joint_limits(arm_cfg)
    old_h = ik.base_height_m

    print(f"\n=== Measure Base Height (`base_height_m`, Torque OFF -> Under-Torque Trim, z_ref={z_ref_m * 100:.1f} cm) ===")
    print(f"Current config kinematics.base_height_m: {old_h:.4f} m ({old_h * 100:.2f} cm)")

    # 1. Stage 1: Torque OFF sample
    if dry_run:
        sampled_pose = ik.solve_ik(0.20, 0.0, z_ref_m, gripper_pct=0.0, pitch_deg=-90.0)
    else:
        bus = FeetechArmBus(port=port, baudrate=baudrate)
        bus.open()
        try:
            bus.set_torque(list(motor_ids.values()), enabled=False)
            if not once:
                input("Close the gripper tips together, hold lightly on the z=0 mat, then press Enter to record angles...")
            sampled_pose = ticks_to_joints(bus.read_all_positions(motor_ids), cal)
        finally:
            bus.close()

    off_h, (fx0, fy0, fz0) = measure_base_height_from_pose(ik, sampled_pose, z_ref_m=z_ref_m)
    pitch0 = compute_pitch_deg_from_pose(ik, sampled_pose)
    print(
        f"\nRecorded torque-OFF pose at xy=({fx0:+.4f}, {fy0:+.4f})m, fk_z={fz0:+.4f}m, pitch={pitch0:.1f}deg -> "
        f"torque-OFF base_height_m={off_h:.4f} m ({off_h * 100:.2f} cm)"
    )
    if once:
        return

    if not dry_run:
        input("Lift/clear the arm ~3 cm above the mat safely, then press Enter to enable torque, home, and return...")

    # 2. Stage 2: Torque ON -> move_home() -> approach safely above -> start +5mm above untorqued pose -> n/u 1mm trim
    cur_z = fz0 + 0.005
    cur_step = float(step_m)
    start_joints = _try_solve_ik_within_limits(
        ik_jog,
        (fx0, fy0, cur_z),
        sampled_pose["gripper"],
        sampled_pose["wrist_roll"],
        pitch0,
        limits,
    )
    if start_joints is None:
        cur_z = fz0
        start_joints = sampled_pose

    with SafeSO101Arm(arm_cfg, dry_run=dry_run) as arm:
        try:
            arm.move_home()
            hover_z = max(cur_z + 0.040, 0.050)
            hover_joints = _try_solve_ik_within_limits(
                ik_jog,
                (fx0, fy0, hover_z),
                sampled_pose["gripper"],
                sampled_pose["wrist_roll"],
                pitch0,
                limits,
            )
            if hover_joints is not None:
                arm.move_to_joints(hover_joints, duration_s=1.2)
            arm.move_to_joints(start_joints, duration_s=1.0)

            live_pose = arm.get_current_pose_deg()
            candidate = _print_height_status(
                ik,
                live_pose,
                cmd_z=cur_z,
                torque_off_z=fz0,
                old_h=old_h,
                z_ref_m=z_ref_m,
                step_m=cur_step,
                pitch_deg=pitch0,
            )
            print(
                "\nStarting 5mm higher than the untorqued measurement. Lower the arm with 'n' (1mm down) / 'u' (1mm up) "
                "until the tip just touches the mat, then press 'y'/Enter to save (1/5/0 step toggle | q quit)."
            )

            save_requested = False
            while True:
                try:
                    raw = _read_single_key_or_line(f"[z_trim @ cmd_z={cur_z:+.4f}m step={cur_step:.3f}m]> ")
                except EOFError:
                    break
                try:
                    action, payload = parse_height_trim_command(raw, current_step_m=cur_step)
                except ValueError as exc:
                    print(f"  {exc}")
                    continue

                if action == "quit":
                    break
                if action == "save":
                    save_requested = True
                    break
                if action == "step":
                    cur_step = float(payload)
                    print(f"  Step size -> {cur_step:.3f} m ({cur_step * 1000:.1f} mm)")
                    continue

                next_z = cur_z + float(payload)
                next_joints = _try_solve_ik_within_limits(
                    ik_jog,
                    (fx0, fy0, next_z),
                    sampled_pose["gripper"],
                    sampled_pose["wrist_roll"],
                    pitch0,
                    limits,
                )
                if next_joints is None:
                    print(f"  Unreachable at Z={next_z:+.4f}m within joint limits.")
                    continue

                cur_z = next_z
                arm.move_to_joints(next_joints, duration_s=0.25)
                live_pose = arm.get_current_pose_deg()
                candidate = _print_height_status(
                    ik,
                    live_pose,
                    cmd_z=cur_z,
                    torque_off_z=fz0,
                    old_h=old_h,
                    z_ref_m=z_ref_m,
                    step_m=cur_step,
                    pitch_deg=pitch0,
                )

            if save_requested:
                if update_yaml_numeric_keys(
                    config_path, {"base_height_m": candidate}, decimals=4, section_header="kinematics"
                ):
                    print(f"\nUpdated kinematics.base_height_m={candidate:.4f} in {config_path}.")
                else:
                    print(f"\nCould not update {config_path} in-place; set `base_height_m: {candidate:.4f}` manually.")
        finally:
            try:
                lift_joints = _try_solve_ik_within_limits(
                    ik_jog,
                    (fx0, fy0, max(cur_z + 0.05, 0.065)),
                    sampled_pose["gripper"],
                    sampled_pose["wrist_roll"],
                    pitch0,
                    limits,
                )
                if lift_joints is not None:
                    arm.move_to_joints(lift_joints, duration_s=0.7)
            except Exception:
                pass
            arm.move_home()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure SO-101 base_height_m: torque-OFF sample -> home -> under-torque 1mm Z trim."
    )
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--port", default=None, help="Override serial port.")
    parser.add_argument(
        "--z-ref",
        type=float,
        default=0.0,
        help="Reference surface height in meters (default: 0.0 mat surface).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.001,
        help="Initial Z trim step in meters (default: 0.001 = 1mm).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Read one torque-OFF sample immediately and print inferred base_height_m.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run without driving physical servos.")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    run_measure_base_height(
        cfg,
        args.config,
        z_ref_m=args.z_ref,
        step_m=args.step,
        once=args.once,
        port_override=args.port,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
