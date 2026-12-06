"""Offline tests for Feetech servo calibration, gripper sizing, tactile profiles, and YAML helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_joints import audit_joint_calibration, fit_gripper_width_range
from src.config import update_yaml_numeric_keys
from src.hardware.arm import SafeSO101Arm
from src.hardware.feetech_bus import ArmCalibration, JointCalibration, decode_sts_load, joints_to_ticks
from src.skills.ik_controller import SO101Kinematics, build_cup_safe_waypoints, compute_open_pct_for_width
from src.skills.pick_planner import resolve_action_contact_cfg


def _sample_kin_cfg() -> dict:
    return {
        "base_height_m": 0.115,
        "shoulder_offset_x_m": 0.030,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.095,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.32,
        "min_z_m": 0.008,
    }


def _sample_workspace_cfg() -> dict:
    return {
        "pre_grasp_offset_m": 0.065,
        "item_pick_z_m": {"sugar_cube": 0.012, "marshmallow": 0.018, "rigid_object": 0.012},
        "cup_rim_z_m": 0.110,
        "transit_z_m": 0.170,
        "cup_drop_z_m": 0.135,
        "gripper_profiles": {
            "open_pct": 75.0,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 36.0},
            "rigid_object": {"close_pct": 18.0},
        },
    }


def test_arm_dry_run_clamps_joints() -> None:
    arm_cfg = {
        "port": "/dev/null",
        "id": "test",
        "home_pose_deg": {
            "shoulder_pan": 0.0,
            "shoulder_lift": -35.0,
            "elbow_flex": 75.0,
            "wrist_flex": 40.0,
            "wrist_roll": 0.0,
            "gripper": 70.0,
        },
        "joint_limits_deg": {
            "shoulder_pan": [-110.0, 110.0],
            "shoulder_lift": [-95.0, 95.0],
            "elbow_flex": [-100.0, 100.0],
            "wrist_flex": [-100.0, 100.0],
            "wrist_roll": [-150.0, 150.0],
            "gripper": [0.0, 100.0],
        },
    }
    with SafeSO101Arm(arm_cfg, dry_run=True) as arm:
        clamped = arm.clamp_joints(
            {
                "shoulder_pan": 180.0,
                "shoulder_lift": -35.0,
                "elbow_flex": 75.0,
                "wrist_flex": 40.0,
                "wrist_roll": 0.0,
                "gripper": -10.0,
            }
        )
        assert clamped["shoulder_pan"] == pytest.approx(110.0)
        assert clamped["gripper"] == pytest.approx(0.0)


def test_feetech_calibration_conversions_and_clamping() -> None:
    cal = ArmCalibration(
        robot_id="test",
        joints={
            "shoulder_pan": JointCalibration(1, zero_tick=2048, min_tick=1024, max_tick=3072),
            "shoulder_lift": JointCalibration(2, zero_tick=2048, min_tick=1024, max_tick=3072),
            "elbow_flex": JointCalibration(3, zero_tick=2048, min_tick=1024, max_tick=3072),
            "wrist_flex": JointCalibration(4, zero_tick=2048, min_tick=1024, max_tick=3072),
            "wrist_roll": JointCalibration(5, zero_tick=2048, min_tick=1024, max_tick=3072),
            "gripper": JointCalibration(6, zero_tick=1500, min_tick=1200, max_tick=2200),
        },
    )
    ticks = joints_to_ticks(
        {
            "shoulder_pan": 90.0,
            "shoulder_lift": -180.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
            "gripper": 50.0,
        },
        cal,
    )
    assert ticks["shoulder_pan"] == 3072
    assert ticks["shoulder_lift"] == 1024
    assert ticks["elbow_flex"] == 2048
    assert ticks["gripper"] == 1700


def test_audit_joint_calibration_flags_wrap_boundary() -> None:
    healthy = audit_joint_calibration(
        "shoulder_pan", JointCalibration(1, zero_tick=2048, min_tick=1000, max_tick=3100)
    )
    near_wrap = audit_joint_calibration(
        "wrist_roll", JointCalibration(5, zero_tick=831, min_tick=194, max_tick=2833)
    )
    assert healthy.status == "OK"
    assert near_wrap.status == "WARN_NEAR_WRAP"


def test_gripper_2cm_5cm_fit_snug_open_and_sts_contact() -> None:
    min_w, max_w = fit_gripper_width_range(25.0, 0.020, 62.5, 0.050)
    assert min_w == pytest.approx(0.0)
    assert max_w == pytest.approx(0.080)

    profiles = {"min_jaw_width_m": min_w, "max_jaw_width_m": max_w}
    assert compute_open_pct_for_width(0.016, profiles, clearance_m=0.018, max_open_pct=90.0) == pytest.approx(42.5)
    assert compute_open_pct_for_width(0.080, profiles, clearance_m=0.018, max_open_pct=90.0) == pytest.approx(90.0)

    assert decode_sts_load(250) == 250
    assert decode_sts_load(0x0400 | 310) == -310

    arm_cfg = {
        "port": "/dev/null",
        "id": "test",
        "home_pose_deg": {
            "shoulder_pan": 0.0,
            "shoulder_lift": -35.0,
            "elbow_flex": 75.0,
            "wrist_flex": 40.0,
            "wrist_roll": 0.0,
            "gripper": 70.0,
        },
        "joint_limits_deg": {
            "shoulder_pan": [-110.0, 110.0],
            "shoulder_lift": [-95.0, 95.0],
            "elbow_flex": [-100.0, 178.0],
            "wrist_flex": [-100.0, 110.0],
            "wrist_roll": [-150.0, 150.0],
            "gripper": [0.0, 100.0],
        },
    }
    wps = build_cup_safe_waypoints(
        SO101Kinematics(_sample_kin_cfg()),
        (0.18, 0.06, 0.012),
        (0.22, -0.06, 0.110),
        "rigid_object",
        _sample_workspace_cfg(),
        arm_cfg["home_pose_deg"],
    )
    with SafeSO101Arm(arm_cfg, dry_run=True) as arm:
        res = arm.execute_waypoints(wps, contact_cfg={"enabled": True, "min_close_pct": 12.0})
        assert res is not None
        assert res.contact_detected is True
        assert res.final_pct == pytest.approx(12.0)


def test_toy_mode_soft_tactile_profile_resolution() -> None:
    contact_cfg = {
        "enabled": True,
        "item_types": ["rigid_object", "sugar_cube"],
        "load_threshold": 350,
        "load_delta": 90,
        "torque_limit": 650,
        "squeeze_extra_pct": 7.0,
        "toy_soft_profile": {
            "enabled": True,
            "load_threshold": 250,
            "load_delta": 40,
            "torque_limit": 550,
            "squeeze_extra_pct": 6.0,
        },
    }
    soft = resolve_action_contact_cfg(contact_cfg, "marshmallow")
    assert soft is not None
    assert soft["load_delta"] == 40
    assert soft["load_threshold"] == 250
    rigid = resolve_action_contact_cfg(contact_cfg, "rigid_object")
    assert rigid is not None
    assert rigid["load_delta"] == 90


def test_update_yaml_numeric_keys_preserves_comments(tmp_path: Path) -> None:
    cfg_file = tmp_path / "hardware.yaml"
    cfg_file.write_text(
        "arm:\n"
        "  home_pose_deg:\n"
        "    shoulder_pan: -5.0  # keep comment\n"
        "    gripper: 20.0\n"
        "  other_section:\n"
        "    gripper: 99.0\n",
        encoding="utf-8",
    )
    ok = update_yaml_numeric_keys(
        cfg_file, {"shoulder_pan": -10.5, "gripper": 25.0}, decimals=1, section_header="home_pose_deg"
    )
    assert ok is True
    text = cfg_file.read_text(encoding="utf-8")
    assert "shoulder_pan: -10.5  # keep comment" in text
    assert "gripper: 25.0" in text
    assert "gripper: 99.0" in text


def test_measure_base_height_from_pose(tmp_path: Path) -> None:
    from scripts.measure_base_height import (
        compute_pitch_deg_from_pose,
        measure_base_height_from_pose,
        parse_height_trim_command,
    )

    true_kin = {**_sample_kin_cfg(), "base_height_m": 0.1625, "min_z_m": -0.003}
    ik_true = SO101Kinematics(true_kin)
    pose_at_mat = ik_true.solve_topdown_ik(0.18, 0.0, 0.0, gripper_pct=0.0)
    assert compute_pitch_deg_from_pose(ik_true, pose_at_mat) == pytest.approx(-90.0, abs=1e-6)

    # Even when config still holds an older base_height_m, FK difference recovers 0.1625m
    ik_guess = SO101Kinematics({**_sample_kin_cfg(), "base_height_m": 0.125})
    measured, (fk_x, fk_y, _) = measure_base_height_from_pose(ik_guess, pose_at_mat, z_ref_m=0.0)
    assert measured == pytest.approx(0.1625, abs=1e-4)
    assert fk_x == pytest.approx(0.18, abs=1e-3)
    assert fk_y == pytest.approx(0.0, abs=1e-3)

    assert parse_height_trim_command("u", 0.001) == ("dz", pytest.approx(0.001))
    assert parse_height_trim_command("n", 0.001) == ("dz", pytest.approx(-0.001))
    assert parse_height_trim_command("5") == ("step", 0.005)
    assert parse_height_trim_command("0") == ("step", 0.010)
    assert parse_height_trim_command("y") == ("save", None)

    cfg_file = tmp_path / "hardware.yaml"
    cfg_file.write_text("kinematics:\n  base_height_m: 0.125\nworkspace:\n  cup_rim_z_m: 0.088\n", encoding="utf-8")
    assert update_yaml_numeric_keys(cfg_file, {"base_height_m": measured}, decimals=4, section_header="kinematics")
    assert "base_height_m: 0.1625" in cfg_file.read_text(encoding="utf-8")


def test_pid_command_parser_and_eeprom_write_locking() -> None:
    from unittest.mock import MagicMock

    from scripts.check_joints import parse_pid_command
    from src.hardware.feetech_bus import (
        DEFAULT_SO101_MOTOR_IDS,
        STS_REG_CW_DEAD,
        STS_REG_I_COEFF,
        STS_REG_LOCK,
        STS_REG_P_COEFF,
        FeetechArmBus,
    )

    assert parse_pid_command("shoulder_lift 32 32 6 1", DEFAULT_SO101_MOTOR_IDS) == (
        "set",
        (2, "shoulder_lift", {"p": 32, "d": 32, "i": 6, "cw_dead": 1, "ccw_dead": 1}),
    )
    assert parse_pid_command("2 p=300 i=8 dead=40", DEFAULT_SO101_MOTOR_IDS) == (
        "set",
        (2, "shoulder_lift", {"p": 254, "i": 8, "cw_dead": 32, "ccw_dead": 32}),
    )
    assert parse_pid_command("hold", DEFAULT_SO101_MOTOR_IDS) == ("hold", (0.300, 0.000, 0.020))
    assert parse_pid_command("preset firm", DEFAULT_SO101_MOTOR_IDS)[0] == "preset"

    bus = FeetechArmBus("/dev/null")
    pkt = MagicMock()
    pkt.write1ByteTxRx.return_value = (0, 0)
    bus._packet_handler = pkt
    bus._port_handler = object()
    bus._comm_success = 0

    bus.write_pid(2, p=32, i=6, cw_dead=1)
    writes = [(c.args[2], c.args[3]) for c in pkt.write1ByteTxRx.call_args_list]
    assert writes[0] == (STS_REG_LOCK, 0)
    assert (STS_REG_P_COEFF, 32) in writes
    assert (STS_REG_I_COEFF, 6) in writes
    assert (STS_REG_CW_DEAD, 1) in writes
    assert writes[-1] == (STS_REG_LOCK, 1)


def test_post_lift_verify_gripper_hold_and_drop_detection(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from src.skills.ik_controller import Waypoint

    monkeypatch.setattr("src.hardware.arm.time.sleep", lambda _s: None)
    arm_cfg = {
        "port": "/dev/null",
        "id": "test",
        "home_pose_deg": {
            "shoulder_pan": 0.0,
            "shoulder_lift": -35.0,
            "elbow_flex": 75.0,
            "wrist_flex": 40.0,
            "wrist_roll": 0.0,
            "gripper": 60.0,
        },
        "joint_limits_deg": {
            "shoulder_pan": [-110.0, 110.0],
            "shoulder_lift": [-95.0, 95.0],
            "elbow_flex": [-100.0, 178.0],
            "wrist_flex": [-100.0, 110.0],
            "wrist_roll": [-150.0, 150.0],
            "gripper": [0.0, 100.0],
        },
    }
    cal = ArmCalibration(
        robot_id="test",
        joints={
            "shoulder_pan": JointCalibration(1, zero_tick=2048, min_tick=1024, max_tick=3072),
            "shoulder_lift": JointCalibration(2, zero_tick=2048, min_tick=1024, max_tick=3072),
            "elbow_flex": JointCalibration(3, zero_tick=2048, min_tick=1024, max_tick=3072),
            "wrist_flex": JointCalibration(4, zero_tick=2048, min_tick=1024, max_tick=3072),
            "wrist_roll": JointCalibration(5, zero_tick=2048, min_tick=1024, max_tick=3072),
            "gripper": JointCalibration(6, zero_tick=1500, min_tick=1000, max_tick=2000),
        },
    )

    arm = SafeSO101Arm(arm_cfg, dry_run=False)
    arm._calibration = cal
    arm._bus = MagicMock()

    # 1) Passive confirmation at LIFT_CLEAR (lag >= 16 ticks, no extra squeeze needed)
    arm._bus.read_position.return_value = 1170  # 17% vs held 12% -> lag = 50 ticks
    arm._bus.read_load.return_value = 180
    arm._bus.read_current_ma.return_value = 110.0
    res_held = arm.verify_gripper_hold(held_pct=12.0, load_threshold=250, load_delta=40, torque_limit=550)
    assert res_held.contact_detected is True
    assert res_held.final_pct == pytest.approx(12.0)
    assert res_held.final_deg == pytest.approx(cal.joints["gripper"].tick_to_deg(1170), abs=0.1)
    assert res_held.final_load == 180
    assert res_held.lag_ticks == 50
    assert res_held.torque_limit == 550
    arm._bus.write_position.assert_not_called()

    # 2) Dropped during lift: close_gripper_until_contact closes freely to 0% -> contact_detected=False
    last_written = {"tick": 1120}

    def _write_pos(_mid: int, tick: int) -> None:
        last_written["tick"] = tick

    arm._bus.write_position.side_effect = _write_pos
    arm._bus.read_all_positions.return_value = {j: 2048 for j in cal.joints} | {"gripper": 1120}
    arm._bus.read_position.side_effect = lambda _mid: last_written["tick"]
    arm._bus.read_load.side_effect = None
    arm._bus.read_load.return_value = 90
    arm._bus.read_current_ma.return_value = 50.0
    res_empty = arm.verify_gripper_hold(held_pct=12.0, load_threshold=250, load_delta=40, torque_limit=550)
    assert res_empty.contact_detected is False
    assert res_empty.final_pct == pytest.approx(0.0)
    assert res_empty.final_deg == pytest.approx(cal.joints["gripper"].tick_to_deg(1000), abs=0.1)
    assert res_empty.final_load == 90
    assert res_empty.torque_limit == 550

    # 2b) Empty jaws sitting at 0% closed endstop with +16t residual lag must NOT false-trigger stall_count
    arm._bus.read_all_positions.return_value = {j: 2048 for j in cal.joints} | {"gripper": 1208}
    arm._bus.read_position.side_effect = lambda _mid: max(1010, last_written["tick"] + 16)
    arm._bus.read_load.return_value = 64
    res_endstop = arm.close_gripper_until_contact(
        min_close_pct=0.0, load_threshold=290, load_delta=45, torque_limit=550, squeeze_extra_pct=6.0
    )
    assert res_endstop.contact_detected is False
    assert arm.verify_gripper_hold(held_pct=0.0, load_threshold=290, load_delta=45, torque_limit=550).contact_detected is False

    # 3) End-to-end execute_waypoints: GRASP hits mat load, LIFT_CLEAR re-check catches empty jaws
    poses = {j: 0.0 for j in arm_cfg["home_pose_deg"]}
    grasp_poses = {**poses, "gripper": 40.0}
    lift_poses = {**poses, "gripper": 0.0}
    wps = [
        Waypoint("GRASP_MARSHMALLOW", grasp_poses, duration_s=0.4),
        Waypoint("LIFT_CLEAR", lift_poses, duration_s=0.4),
    ]
    stage = {"idx": 0}
    init_positions = [
        {j: 2048 for j in cal.joints} | {"gripper": 1200},  # start of GRASP (20%)
        {j: 2048 for j in cal.joints} | {"gripper": 1140},  # start of move_to_joints(LIFT_CLEAR)
        {j: 2048 for j in cal.joints} | {"gripper": 1140},  # start of re-check close (14%)
    ]

    def _read_all_seq(_map: dict[str, int]) -> dict[str, int]:
        pos = init_positions[min(stage["idx"], len(init_positions) - 1)]
        stage["idx"] += 1
        return pos

    arm._bus.read_all_positions.side_effect = _read_all_seq
    arm._bus.read_position.side_effect = lambda _mid: 1200 if stage["idx"] == 1 else last_written["tick"]
    arm._bus.read_load.side_effect = lambda _mid: 260 if stage["idx"] == 1 else 90
    final_res = arm.execute_waypoints(
        wps,
        contact_cfg={
            "enabled": True,
            "load_threshold": 250,
            "load_delta": 40,
            "torque_limit": 550,
            "squeeze_extra_pct": 6.0,
        },
    )
    assert final_res is not None
    assert final_res.contact_detected is False
    assert final_res.final_pct == pytest.approx(0.0)


def test_relax_at_home_disables_torque_only_at_home_and_reenables_on_move(monkeypatch) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr("src.hardware.arm.time.sleep", lambda _s: None)
    home_pose = {
        "shoulder_pan": -5.0,
        "shoulder_lift": -95.0,
        "elbow_flex": 180.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    arm_cfg = {
        "port": "/dev/null",
        "id": "test",
        "home_pose_deg": home_pose,
        "joint_limits_deg": {
            "shoulder_pan": [-110.0, 110.0],
            "shoulder_lift": [-95.0, 95.0],
            "elbow_flex": [-100.0, 181.0],
            "wrist_flex": [-100.0, 110.0],
            "wrist_roll": [-150.0, 150.0],
            "gripper": [0.0, 100.0],
        },
    }
    cal = ArmCalibration(
        robot_id="test",
        joints={
            "shoulder_pan": JointCalibration(1, zero_tick=2048, min_tick=1024, max_tick=3072),
            "shoulder_lift": JointCalibration(2, zero_tick=2048, min_tick=512, max_tick=3584),
            "elbow_flex": JointCalibration(3, zero_tick=2048, min_tick=512, max_tick=4095),
            "wrist_flex": JointCalibration(4, zero_tick=2048, min_tick=512, max_tick=3584),
            "wrist_roll": JointCalibration(5, zero_tick=2048, min_tick=1024, max_tick=3072),
            "gripper": JointCalibration(6, zero_tick=1500, min_tick=1000, max_tick=2000),
        },
    )
    arm = SafeSO101Arm(arm_cfg, dry_run=False)
    arm._calibration = cal
    arm._bus = MagicMock()
    arm._torque_enabled = True

    home_ticks = joints_to_ticks(home_pose, cal)
    arm._bus.read_all_positions.return_value = dict(home_ticks)

    # 1) At home -> relax_at_home turns torque OFF
    assert arm.relax_at_home() is True
    assert arm._torque_enabled is False
    arm._bus.set_torque.assert_called_once_with([1, 2, 3, 4, 5, 6], enabled=False)

    # 2) Moving re-enables torque before writing positions
    arm._bus.set_torque.reset_mock()
    moved_pose = {**home_pose, "shoulder_lift": 5.0}
    arm.move_to_joints(moved_pose, duration_s=0.2)
    assert arm._torque_enabled is True
    arm._bus.set_torque.assert_called_once_with([1, 2, 3, 4, 5, 6], enabled=True)

    # 3) Away from home -> relax_at_home refuses to turn torque OFF
    arm._bus.set_torque.reset_mock()
    arm._bus.read_all_positions.return_value = joints_to_ticks(moved_pose, cal)
    assert arm.relax_at_home() is False
    assert arm._torque_enabled is True
    arm._bus.set_torque.assert_not_called()


def test_move_to_joints_guarded_detects_signed_load_delta_ceiling_and_stall(monkeypatch) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr("src.hardware.arm.time.sleep", lambda _s: None)
    pose0 = {
        "shoulder_pan": 0.0,
        "shoulder_lift": 0.0,
        "elbow_flex": 0.0,
        "wrist_flex": 0.0,
        "wrist_roll": 0.0,
        "gripper": 75.0,
    }
    target = {**pose0, "shoulder_lift": 10.0, "elbow_flex": -10.0}
    arm_cfg = {
        "port": "/dev/null",
        "id": "test",
        "control_hz": 20,
        "home_pose_deg": pose0,
        "joint_limits_deg": {
            "shoulder_pan": [-110.0, 110.0],
            "shoulder_lift": [-95.0, 95.0],
            "elbow_flex": [-100.0, 181.0],
            "wrist_flex": [-100.0, 110.0],
            "wrist_roll": [-150.0, 150.0],
            "gripper": [0.0, 100.0],
        },
    }
    cal = ArmCalibration(
        robot_id="test",
        joints={
            "shoulder_pan": JointCalibration(1, zero_tick=2048, min_tick=1024, max_tick=3072),
            "shoulder_lift": JointCalibration(2, zero_tick=2048, min_tick=1024, max_tick=3072),
            "elbow_flex": JointCalibration(3, zero_tick=2048, min_tick=1024, max_tick=3072),
            "wrist_flex": JointCalibration(4, zero_tick=2048, min_tick=1024, max_tick=3072),
            "wrist_roll": JointCalibration(5, zero_tick=2048, min_tick=1024, max_tick=3072),
            "gripper": JointCalibration(6, zero_tick=1500, min_tick=1000, max_tick=2000),
        },
    )
    arm = SafeSO101Arm(arm_cfg, dry_run=False)
    arm._calibration = cal
    arm._bus = MagicMock()
    arm._torque_enabled = True

    written: dict[int, int] = {jc.motor_id: jc.zero_tick for jc in cal.joints.values()}
    written[6] = cal.joints["gripper"].pct_to_tick(75.0)
    arm._bus.write_position.side_effect = lambda mid, tick: written.__setitem__(mid, tick)
    arm._bus.read_all_positions.side_effect = lambda m: {j: written[mid] for j, mid in m.items()}
    arm._bus.read_position.side_effect = lambda mid: written[mid]

    # 1) Clean move with normal steady gravity load (+240 on shoulder_lift) -> no trigger
    base = {"shoulder_pan": 10, "shoulder_lift": 240, "elbow_flex": -180, "wrist_flex": 40}
    arm._bus.read_load.side_effect = lambda mid: {1: 15, 2: 265, 3: -160, 4: 45}[mid]
    res_ok = arm.move_to_joints_guarded(target, duration_s=0.3, baseline_loads=base, load_delta=150)
    assert res_ok.triggered is False
    assert res_ok.reason == "ok"

    # 1b) Free-air motion breakaway PWM swing (elbow_flex +116 -> -52 with lag=-9t < min_lag) settling back to +110 MUST NOT trip!
    written.update({1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048})
    base2 = {"shoulder_pan": -26, "shoulder_lift": 163, "elbow_flex": 116, "wrist_flex": 36}
    poll_count = {"n": 0}

    def _free_air_breakaway_load(mid: int) -> int:
        if mid == 3:
            poll_count["n"] += 1
            # First few motion polls swing negative during downward breakaway, final settled poll returns near baseline
            return -52 if poll_count["n"] <= 3 else 110
        return {1: -26, 2: 145, 4: 36}[mid]

    arm._bus.read_load.side_effect = _free_air_breakaway_load
    arm._bus.read_position.side_effect = lambda mid: (written[mid] - 9) if mid == 3 and poll_count["n"] < 3 else written[mid]
    res_breakaway = arm.move_to_joints_guarded(
        target,
        duration_s=0.3,
        baseline_loads=base2,
        load_delta=150,
        load_delta_min_lag_ticks=16,
    )
    assert res_breakaway.triggered is False
    assert res_breakaway.reason == "ok"

    # 2) Bowl floor relieves/reverses gravity load on shoulder_lift (+240 -> +40, signed Δ=200 >= 150) at settle -> triggers!
    written.update({1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048})
    arm._bus.read_position.side_effect = lambda mid: written[mid]
    arm._bus.read_load.side_effect = lambda mid: {1: 10, 2: 40, 3: -180, 4: 40}[mid]
    res_delta = arm.move_to_joints_guarded(target, duration_s=0.3, baseline_loads=base, load_delta=150)
    assert res_delta.triggered is True
    assert res_delta.reason == "load_delta"
    assert res_delta.joint == "shoulder_lift"
    assert res_delta.load_delta == 200

    # 3) Mechanical stall lag on elbow_flex (>= 30 ticks for 2 consecutive polls) -> triggers!
    written.update({1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048})
    arm._bus.read_load.side_effect = lambda mid: {1: 10, 2: 240, 3: -180, 4: 40}[mid]
    arm._bus.read_position.side_effect = lambda mid: (written[mid] + 45) if mid == 3 else written[mid]
    res_stall = arm.move_to_joints_guarded(
        target, duration_s=0.4, baseline_loads=base, load_delta=150, stall_ticks=30, stall_consecutive=2
    )
    assert res_stall.triggered is True
    assert res_stall.reason == "stall_lag"
    assert res_stall.joint == "elbow_flex"


def test_bowl_probe_debug_script_dry_run_catch_and_rock_bottom() -> None:
    from unittest.mock import MagicMock

    from scripts.test_bowl_probe import main as bowl_probe_main
    from scripts.test_bowl_probe import run_bowl_probe_debug
    from src.config import load_hardware_config
    from src.hardware.arm import ArmGuardResult, GripResult

    # 1) CLI dry-run against real config/hardware.yaml succeeds cleanly
    assert bowl_probe_main(["--xy", "0.200", "0.000", "--rim-height-mm", "80", "--start-z-mm", "55", "--dry-run"]) == 0

    cfg = load_hardware_config("config/hardware.yaml")

    # 2) Mocked arm: misses initial pinch, misses step 1, catches on step 2
    arm_catch = MagicMock()
    arm_catch.read_arm_loads.return_value = {"shoulder_pan": 0, "shoulder_lift": 220, "elbow_flex": -140, "wrist_flex": 30}
    arm_catch.move_to_joints_guarded.return_value = ArmGuardResult(
        triggered=False,
        reason="ok",
        max_load_deltas={"shoulder_pan": 8, "shoulder_lift": 35, "elbow_flex": 24, "wrist_flex": 12},
        max_lags={"shoulder_pan": 2, "shoulder_lift": 6, "elbow_flex": 5, "wrist_flex": 3},
        final_loads={"shoulder_pan": 4, "shoulder_lift": 245, "elbow_flex": -130, "wrist_flex": 35},
    )
    arm_catch.close_gripper_until_contact.side_effect = [
        GripResult(contact_detected=False, final_pct=0.0, peak_load=80, peak_current_ma=40.0),
        GripResult(contact_detected=False, final_pct=0.0, peak_load=85, peak_current_ma=45.0),
        GripResult(contact_detected=True, final_pct=15.0, peak_load=255, peak_current_ma=130.0),
    ]
    arm_catch.verify_gripper_hold.return_value = GripResult(
        contact_detected=True, final_pct=15.0, peak_load=255, peak_current_ma=130.0
    )

    s_catch = run_bowl_probe_debug(
        cfg,
        x_m=0.200,
        y_m=0.000,
        rim_height_mm=80,
        start_z_mm=55,
        retract_mm=12,
        descend_mm=18,
        max_steps=6,
        release_back=False,
        dry_run=True,
        arm_instance=arm_catch,
    )
    assert s_catch.outcome == "CAUGHT"
    assert s_catch.probe_steps_run == 2
    assert s_catch.post_lift_held is True
    assert s_catch.final_z_m == pytest.approx(s_catch.start_z_m - 0.012, abs=1e-4)
    assert s_catch.peak_clean_load_deltas["shoulder_lift"] == 35
    # Verify bowl debug script defaults to configured bowl open_jaw_width_m (~3.0cm), not 75%
    ws = cfg["workspace"]
    profiles = ws["gripper_profiles"]
    expected_open_pct = round(
        ((float(ws["bowl_picking"]["open_jaw_width_m"]) - float(profiles["min_jaw_width_m"]))
         / (float(profiles["max_jaw_width_m"]) - float(profiles["min_jaw_width_m"]))) * 100.0,
        1,
    )
    pre_call_pose = arm_catch.move_to_joints.call_args_list[1].args[0]
    assert pre_call_pose["gripper"] == pytest.approx(expected_open_pct, abs=0.2)
    assert pre_call_pose["gripper"] < 40.0
    arm_catch.move_home.assert_called()

    # 3) Mocked arm: trips rock-bottom guard on probe step 1 -> aborts cleanly
    arm_rb = MagicMock()
    arm_rb.read_arm_loads.return_value = {"shoulder_pan": 0, "shoulder_lift": 220, "elbow_flex": -140, "wrist_flex": 30}
    arm_rb.close_gripper_until_contact.return_value = GripResult(
        contact_detected=False, final_pct=0.0, peak_load=80, peak_current_ma=40.0
    )
    arm_rb.move_to_joints_guarded.side_effect = lambda *_a, **_kw: (
        ArmGuardResult(
            triggered=True,
            reason="load_delta",
            joint="shoulder_lift",
            load=30,
            baseline_load=220,
            load_delta=190,
            lag_ticks=14,
        )
        if arm_rb.close_gripper_until_contact.call_count >= 1
        else ArmGuardResult(triggered=False, reason="ok")
    )

    s_rb = run_bowl_probe_debug(
        cfg,
        x_m=0.200,
        y_m=0.000,
        rim_height_mm=80,
        start_z_mm=55,
        release_back=False,
        dry_run=True,
        arm_instance=arm_rb,
    )
    assert s_rb.outcome == "ROCK_BOTTOM"
    assert s_rb.rock_bottom_guard is not None
    assert s_rb.rock_bottom_guard.triggered is True
    arm_rb.move_home.assert_called()


def test_xyz_telemetry_prints_orig_curr_and_delta(capsys) -> None:
    from unittest.mock import MagicMock

    from scripts.check_joints import _print_xyz_telemetry
    from src.skills.ik_controller import SO101Kinematics

    ik = SO101Kinematics(_sample_kin_cfg())
    cmd_joints = ik.solve_ik(0.305, 0.002, 0.017, gripper_pct=0.0, wrist_roll_deg=0.0, pitch_deg=-20.0)
    arm = MagicMock()
    arm.get_current_pose_deg.return_value = dict(cmd_joints)

    _print_xyz_telemetry(
        ik,
        arm,
        None,
        (0.305, 0.002, 0.011),
        (0.3066, 0.002, 0.0171),
        (0.300, 0.000, 0.011),
        cmd_joints,
        -20.0,
        0.001,
        use_comp=True,
    )
    out = capsys.readouterr().out
    assert "OrigXYZ: (0.3000, 0.0000, 0.0110) m" in out
    assert "CurrXYZ: (0.3050, 0.0020, 0.0110) m" in out
    assert "Delta  : dx=+5.0mm dy=+2.0mm dz=+0.0mm (dr=+5.0mm)" in out
    assert "CmdComp: (0.3066, 0.0020, 0.0171) m" in out
    assert "comp=ON" in out


def test_continuous_vertical_trajectory_streaming_and_sync_write(monkeypatch) -> None:
    """Vertical DESCEND_STEP/LIFT_VERTICAL_STEP chains stream in one S-curve via GroupSyncWrite."""
    from unittest.mock import MagicMock

    from src.hardware.arm import GripResult, SafeSO101Arm
    from src.hardware.feetech_bus import ArmCalibration, FeetechArmBus, JointCalibration
    from src.skills.ik_controller import ARM_JOINTS, Waypoint

    # 1) FeetechArmBus.write_positions encodes little-endian [lo, hi] and clamps to [0, 4095]
    class _FakeSyncWrite:
        def __init__(self) -> None:
            self.cleared = 0
            self.params: list[tuple[int, list[int]]] = []
            self.tx_calls = 0

        def clearParam(self) -> None:
            self.cleared += 1
            self.params.clear()

        def addParam(self, mid: int, data: list[int]) -> bool:
            self.params.append((mid, list(data)))
            return True

        def txPacket(self) -> int:
            self.tx_calls += 1
            self.last_tx = list(self.params)
            return 0

    bus = FeetechArmBus(port="/dev/null")
    fake_sw = _FakeSyncWrite()
    bus._sync_write_pos = fake_sw
    bus._comm_success = 0
    bus.write_positions({1: 2048, 2: -5, 3: 5000})
    assert fake_sw.tx_calls == 1
    assert fake_sw.cleared == 2
    assert fake_sw.last_tx == [
        (1, [2048 & 0xFF, (2048 >> 8) & 0xFF]),
        (2, [0, 0]),
        (3, [4095 & 0xFF, (4095 >> 8) & 0xFF]),
    ]

    # 2) execute_waypoints streams DESCEND_STEP_* -> DESCEND_TO_ITEM & LIFT_VERTICAL_STEP_* -> LIFT_VERTICAL
    monkeypatch.setattr("src.hardware.arm.time.sleep", lambda _s: None)
    t_now = [0.0]

    def _fake_mono() -> float:
        t_now[0] += 0.005
        return t_now[0]

    monkeypatch.setattr("src.hardware.arm.time.monotonic", _fake_mono)

    cal = ArmCalibration(
        robot_id="test",
        joints={
            name: JointCalibration(motor_id=i + 1, zero_tick=2048, min_tick=0, max_tick=4095)
            for i, name in enumerate(ARM_JOINTS)
        },
    )
    arm = SafeSO101Arm(
        {
            "port": "/dev/null",
            "id": "test",
            "control_hz": 50,
            "move_duration_s": 0.4,
            "home_pose_deg": {j: 0.0 for j in ARM_JOINTS},
            "joint_limits_deg": {
                "shoulder_pan": [-110.0, 110.0],
                "shoulder_lift": [-95.0, 95.0],
                "elbow_flex": [-100.0, 181.0],
                "wrist_flex": [-100.0, 110.0],
                "wrist_roll": [-150.0, 150.0],
                "gripper": [0.0, 100.0],
            },
        },
        dry_run=False,
    )
    arm._calibration = cal
    arm._torque_enabled = True

    read_calls = {"n": 0}
    pose_ticks = {j: 2048 for j in ARM_JOINTS}
    written_batches: list[dict[int, int]] = []

    live_bus = MagicMock(spec=FeetechArmBus)
    live_bus._sync_write_pos = fake_sw

    def _read_all(mids):
        read_calls["n"] += 1
        return {name: pose_ticks[name] for name in mids}

    def _write_positions(motor_ticks: dict[int, int]) -> None:
        written_batches.append(dict(motor_ticks))
        for j in ARM_JOINTS:
            pose_ticks[j] = motor_ticks[cal.joints[j].motor_id]

    live_bus.read_all_positions.side_effect = _read_all
    live_bus.write_positions.side_effect = _write_positions
    arm._bus = live_bus

    def _pose(**ov: float) -> dict[str, float]:
        p = {j: 0.0 for j in ARM_JOINTS}
        p.update(ov)
        return p

    held = GripResult(contact_detected=True, final_pct=15.0, peak_load=305, peak_current_ma=60.0)

    def _fake_close(**_kw):
        pose_ticks["gripper"] = cal.joints["gripper"].pct_to_tick(15.0)
        return held

    monkeypatch.setattr(arm, "close_gripper_until_contact", _fake_close)

    wps = [
        Waypoint("PRE_GRASP", _pose(shoulder_lift=0.0, gripper=60.0), duration_s=0.2),
        Waypoint("DESCEND_STEP_1", _pose(shoulder_lift=-10.0, gripper=60.0), duration_s=0.15),
        Waypoint("DESCEND_STEP_2", _pose(shoulder_lift=-20.0, gripper=60.0), duration_s=0.15),
        Waypoint("DESCEND_STEP_3", _pose(shoulder_lift=-30.0, gripper=60.0), duration_s=0.15),
        Waypoint("DESCEND_TO_ITEM", _pose(shoulder_lift=-40.0, gripper=60.0), duration_s=0.15),
        Waypoint("GRASP_MARSHMALLOW", _pose(shoulder_lift=-40.0, gripper=0.0), duration_s=0.6),
        Waypoint("LIFT_VERTICAL_STEP_1", _pose(shoulder_lift=-25.0, gripper=0.0), duration_s=0.15),
        Waypoint("LIFT_VERTICAL_STEP_2", _pose(shoulder_lift=-12.0, gripper=0.0), duration_s=0.15),
        Waypoint("LIFT_VERTICAL", _pose(shoulder_lift=0.0, gripper=0.0), duration_s=0.15),
        Waypoint("LIFT_CLEAR", _pose(shoulder_lift=5.0, gripper=0.0), duration_s=0.2),
    ]
    res = arm.execute_waypoints(
        wps,
        contact_cfg={"enabled": True, "recheck_after_lift": False},
    )
    assert res == held
    # Only 4 pose readbacks (PRE_GRASP, whole DESCEND chain, whole LIFT chain, LIFT_CLEAR) instead of 9!
    assert read_calls["n"] == 4

    # Check DESCEND trajectory batches (after first 10 PRE_GRASP ticks = 0.2s * 50Hz)
    descend_batches = written_batches[10 : 10 + 30]  # 0.60s * 50Hz = 30 ticks
    sl_ticks = [b[2] for b in descend_batches]
    diffs = [sl_ticks[i] - sl_ticks[i + 1] for i in range(len(sl_ticks) - 1)]
    assert all(d >= 0 for d in diffs)  # Monotonic continuous descent
    # Single outer S-curve keeps midpoint velocity strictly positive (no stop-and-go dips to 0 in middle third)
    assert all(d > 5 for d in diffs[8:22])
    assert cal.joints["shoulder_lift"].tick_to_deg(sl_ticks[-1]) == pytest.approx(-40.0, abs=0.2)

    # Check LIFT_VERTICAL batches locked gripper to final_pct=15.0%
    lift_batches = written_batches[40 : 40 + 22]  # round(0.45s * 50Hz) = 22 ticks
    expected_grip_tick = cal.joints["gripper"].pct_to_tick(15.0)
    assert all(abs(b[6] - expected_grip_tick) <= 1 for b in lift_batches)
