"""Offline tests for ArUco calibration, parallax math, box/height sizing, and IK/FK safety."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.calibrate_mat import parse_jog_command
from src.brain.gemini_hydrogen import PickDropAction, norm_yx_to_pixel
from src.skills.calibration import (
    MatCalibration,
    align_corner_markers_from_measured,
    estimate_box_dimensions_m,
    estimate_grasp_span_and_angle_rad,
    pick_point_to_base_xyz,
    resolve_toy_pick_heights,
    solve_homography_from_points,
)
from src.skills.ik_controller import (
    DEFAULT_JOINT_LIMITS_DEG,
    SO101Kinematics,
    build_cup_safe_waypoints,
    compute_close_pct_for_width,
    compute_wrist_roll_deg,
    resolve_cup_safe_plan,
)
from src.voice.gatekeeper import parse_gatekeeper_json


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


def test_norm_yx_to_pixel() -> None:
    u, v = norm_yx_to_pixel([500, 250], width=1280, height=720)
    assert u == pytest.approx(320.0)
    assert v == pytest.approx(360.0)


def test_calibration_parallax_scales_toward_camera_nadir() -> None:
    homography = np.diag([0.001, 0.001, 1.0])
    cal = MatCalibration(
        homography=homography,
        camera_position_m=(0.20, 0.00, 0.60),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0,
    )
    x, y, z = cal.pixel_to_base_xyz(300.0, 100.0, z_target_m=0.15)
    assert x == pytest.approx(0.275)
    assert y == pytest.approx(0.075)
    assert z == pytest.approx(0.15)


def test_ik_topdown_and_safety_bounds() -> None:
    ik = SO101Kinematics(_sample_kin_cfg())
    joints = ik.solve_topdown_ik(0.20, 0.05, 0.02, gripper_pct=36.0)
    assert joints["gripper"] == pytest.approx(36.0)
    assert joints["shoulder_pan"] > 0.0

    with pytest.raises(ValueError, match="safety floor"):
        ik.solve_topdown_ik(0.20, 0.0, 0.001, gripper_pct=50.0)

    with pytest.raises(ValueError, match="safe workspace"):
        ik.solve_topdown_ik(0.50, 0.0, 0.05, gripper_pct=50.0)


def test_ik_dogleg_compensation() -> None:
    base_ik = SO101Kinematics(_sample_kin_cfg())
    dogleg_cfg = {**_sample_kin_cfg(), "upper_arm_dogleg_deg": 14.0}
    dogleg_ik = SO101Kinematics(dogleg_cfg)
    j0 = base_ik.solve_topdown_ik(0.20, 0.0, 0.05, gripper_pct=50.0)
    j1 = dogleg_ik.solve_topdown_ik(0.20, 0.0, 0.05, gripper_pct=50.0)
    assert j1["shoulder_lift"] == pytest.approx(j0["shoulder_lift"] - 14.0)
    assert j1["elbow_flex"] == pytest.approx(j0["elbow_flex"] + 14.0)
    assert j1["wrist_flex"] == pytest.approx(j0["wrist_flex"])


def test_cup_safe_waypoints_and_grip_profiles() -> None:
    ik = SO101Kinematics(_sample_kin_cfg())
    home = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -35.0,
        "elbow_flex": 75.0,
        "wrist_flex": 40.0,
        "wrist_roll": 0.0,
        "gripper": 70.0,
    }
    sugar_wps = build_cup_safe_waypoints(
        ik, (0.18, 0.06, 0.012), (0.22, -0.06, 0.110), "sugar_cube", _sample_workspace_cfg(), home
    )
    marshmallow_wps = build_cup_safe_waypoints(
        ik, (0.18, 0.06, 0.018), (0.22, -0.06, 0.110), "marshmallow", _sample_workspace_cfg(), home
    )
    rigid_wps = build_cup_safe_waypoints(
        ik, (0.18, 0.06, 0.012), (0.22, -0.06, 0.110), "rigid_object", _sample_workspace_cfg(), home
    )
    assert sugar_wps[2].joints_deg["gripper"] == pytest.approx(22.0)
    assert marshmallow_wps[2].joints_deg["gripper"] == pytest.approx(36.0)
    assert rigid_wps[2].joints_deg["gripper"] == pytest.approx(18.0)
    assert sugar_wps[-1].label == "RETURN_HOME"


def test_fk_inverts_topdown_ik_with_signs_offsets_and_dogleg() -> None:
    cfg = {
        **_sample_kin_cfg(),
        "upper_arm_dogleg_deg": 14.0,
        "joint_signs": {
            "shoulder_pan": -1.0,
            "shoulder_lift": 1.0,
            "elbow_flex": 1.0,
            "wrist_flex": 1.0,
            "wrist_roll": -1.0,
        },
        "joint_offsets_deg": {"shoulder_pan": -5.2, "shoulder_lift": 2.0},
    }
    ik = SO101Kinematics(cfg)
    for target in ((0.20, 0.00, 0.024), (0.205, 0.108, 0.024), (0.18, -0.09, 0.08)):
        joints = ik.solve_topdown_ik(*target, gripper_pct=0.0)
        fk_x, fk_y, fk_z = ik.solve_fk(joints)
        assert fk_x == pytest.approx(target[0], abs=1e-6)
        assert fk_y == pytest.approx(target[1], abs=1e-6)
        assert fk_z == pytest.approx(target[2], abs=1e-6)


def test_align_corner_markers_from_measured() -> None:
    cfg_corners = {
        1: [0.205, 0.108],
        2: [0.205, -0.108],
        3: [0.490, -0.108],
        4: [0.490, 0.108],
    }
    shifted = align_corner_markers_from_measured(cfg_corners, {1: (0.215, 0.103)})
    assert shifted[3] == pytest.approx([0.500, -0.113], abs=1e-4)

    measured_rot = {1: (-0.108, 0.205), 2: (0.108, 0.205)}
    rotated = align_corner_markers_from_measured(cfg_corners, measured_rot)
    assert rotated[3] == pytest.approx([0.108, 0.490], abs=1e-4)
    assert rotated[4] == pytest.approx([-0.108, 0.490], abs=1e-4)

    direct_in = {1: (0.20, 0.10), 2: (0.20, -0.10), 3: (0.30, -0.10), 4: (0.30, 0.10)}
    direct = align_corner_markers_from_measured(cfg_corners, direct_in)
    assert direct[4] == pytest.approx([0.30, 0.10], abs=1e-4)


def test_parse_jog_command() -> None:
    assert parse_jog_command("") == ("accept", None)
    assert parse_jog_command("free") == ("free", None)
    act, val = parse_jog_command("w 10")
    assert act == "delta" and val == pytest.approx((0.01, 0.0, 0.0))
    act2, val2 = parse_jog_command("-4 6")
    assert act2 == "delta" and val2 == pytest.approx((-0.004, 0.006, 0.0))
    act3, val3 = parse_jog_command("goto 0.205 0.108")
    assert act3 == "goto" and val3 == pytest.approx((0.205, 0.108, 0.0))


def test_bowtie_marker_swap_raises() -> None:
    cfg_corners = {
        1: [0.205, 0.108],
        2: [0.205, -0.108],
        3: [0.490, -0.108],
        4: [0.490, 0.108],
    }
    swapped_3_4_pixels = {
        1: (714.0, 528.0),
        2: (1055.0, 543.0),
        3: (718.0, 104.0),
        4: (1059.0, 119.0),
    }
    with pytest.raises(RuntimeError, match="bowtie"):
        solve_homography_from_points(swapped_3_4_pixels, cfg_corners, (0.0, 0.115, 0.45), 1280, 720)

    fixed_corners = {**cfg_corners, 3: [0.490, 0.108], 4: [0.490, -0.108]}
    cal = solve_homography_from_points(swapped_3_4_pixels, fixed_corners, (0.0, 0.115, 0.45), 1280, 720)
    assert cal.reprojection_error_m < 1e-3


def test_pick_point_parallax_uses_item_point_z() -> None:
    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.0, 0.115, 0.45),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0,
    )
    ws = {
        **_sample_workspace_cfg(),
        "item_pick_z_m": {"marshmallow": 0.000},
        "item_point_z_m": {"marshmallow": 0.012},
    }
    px, py, pz = pick_point_to_base_xyz(cal, ws, "marshmallow", 200.0, 15.0)
    assert px == pytest.approx(0.200 * (1.0 - 0.012 / 0.45))
    assert py == pytest.approx(0.115 + (0.015 - 0.115) * (1.0 - 0.012 / 0.45))
    assert pz == pytest.approx(0.0)


def test_cup_safe_waypoints_allows_far_pick_retract() -> None:
    kin_cfg = {
        **_sample_kin_cfg(),
        "base_height_m": 0.125,
        "shoulder_offset_x_m": 0.045,
        "wrist_to_tip_m": 0.170,
        "min_z_m": -0.003,
    }
    ws_cfg = {
        **_sample_workspace_cfg(),
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
    }
    ik = SO101Kinematics(kin_cfg)
    home = {
        "shoulder_pan": -40.0,
        "shoulder_lift": -92.0,
        "elbow_flex": 170.0,
        "wrist_flex": 80.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    wps = build_cup_safe_waypoints(
        ik, (0.272, 0.006, 0.0), (0.19, -0.06, 0.088), "marshmallow", ws_cfg, home
    )
    labels = [w.label for w in wps]
    assert "APPROACH_CLEAR" in labels
    assert "LIFT_VERTICAL" in labels
    assert labels[-1] == "RETURN_HOME"

    with pytest.raises(ValueError, match="out of link reach"):
        build_cup_safe_waypoints(
            ik, (0.272, 0.006, 0.0), (0.187, 0.155, 0.088), "marshmallow", ws_cfg, home
        )


def test_pick_box_width_estimation_and_adaptive_close_pct() -> None:
    action = PickDropAction(
        item_type="rigid_object",
        pick_point=[500, 500],
        pick_box=[480, 490, 520, 510],
        grasp_p1=[500, 490],
        grasp_p2=[500, 510],
        estimated_height_mm=12,
        cup_point=[300, 700],
    )
    assert action.pick_box == [480, 490, 520, 510]

    with pytest.raises(ValueError):
        PickDropAction(
            item_type="marshmallow",
            pick_point=[500, 500],
            pick_box=[600, 490, 520, 510],
            grasp_p1=[500, 490],
            grasp_p2=[500, 510],
            estimated_height_mm=15,
            cup_point=[300, 700],
        )

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.50, 0.50, 1.00),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    width_m, length_m = estimate_box_dimensions_m(cal, action.pick_box, z_visual_m=0.0)
    assert width_m == pytest.approx(0.020)
    assert length_m == pytest.approx(0.040)

    grasp_w, grasp_ang = estimate_grasp_span_and_angle_rad(cal, action.grasp_p1, action.grasp_p2, z_visual_m=0.0)
    assert grasp_w == pytest.approx(0.020)
    assert grasp_ang == pytest.approx(0.0)

    profiles = {
        "open_pct": 75.0,
        "max_jaw_width_m": 0.055,
        "min_jaw_width_m": 0.0,
        "squeeze_margin_m": 0.006,
        "marshmallow": {"close_pct": 0.0, "squeeze_margin_m": 0.016},
        "rigid_object": {"close_pct": 18.0},
    }
    assert compute_close_pct_for_width(0.015, profiles, "marshmallow") == pytest.approx(0.0)
    assert compute_close_pct_for_width(0.032, profiles, "marshmallow") == pytest.approx(29.1)
    assert compute_close_pct_for_width(0.025, profiles, "rigid_object") == pytest.approx(34.5)

    wps = build_cup_safe_waypoints(
        SO101Kinematics(_sample_kin_cfg()),
        (0.18, 0.06, 0.012),
        (0.22, -0.06, 0.110),
        "rigid_object",
        _sample_workspace_cfg(),
        {
            "shoulder_pan": 0.0,
            "shoulder_lift": -35.0,
            "elbow_flex": 75.0,
            "wrist_flex": 40.0,
            "wrist_roll": 0.0,
            "gripper": 70.0,
        },
        close_pct_override=34.5,
        wrist_roll_deg=25.0,
    )
    assert wps[2].joints_deg["gripper"] == pytest.approx(34.5)
    assert wps[2].joints_deg["wrist_roll"] == pytest.approx(25.0)
    assert wps[-2].joints_deg["wrist_roll"] == pytest.approx(0.0)


def test_toy_mode_heights_roll_window_and_gatekeeper_switch() -> None:
    toy_ht_cfg = {
        "bite_fraction": 0.75,
        "tall_object_threshold_m": 0.060,
        "max_jaw_depth_m": 0.045,
        "tip_grab_offset_m": 0.002,
        "max_pick_z_m": 0.035,
    }
    zv_coin, zp_coin = resolve_toy_pick_heights(2, toy_ht_cfg, min_z_m=-0.003)
    assert zv_coin == pytest.approx(0.004)
    assert zp_coin == pytest.approx(0.0)

    zv_toy, zp_toy = resolve_toy_pick_heights(40, toy_ht_cfg, min_z_m=-0.003)
    assert zv_toy == pytest.approx(0.028)
    assert zp_toy == pytest.approx(0.008)

    zv_tall, zp_tall = resolve_toy_pick_heights(70, toy_ht_cfg, min_z_m=-0.003)
    assert zv_tall == pytest.approx(0.045)
    assert zp_tall == pytest.approx(0.025)

    kin_cfg = {
        "joint_signs": {"wrist_roll": -1.0},
        "joint_offsets_deg": {"wrist_roll": 0.0},
    }
    toy_cfg = {"wrist_zero_pinch_axis": "y", "wrist_roll_window_deg": [-40.0, 140.0]}
    for deg_in in range(-180, 180, 15):
        raw_roll = compute_wrist_roll_deg(np.radians(deg_in), (0.20, 0.0), kin_cfg, toy_cfg)
        servo_deg = -1.0 * raw_roll
        assert -40.0 <= servo_deg <= 140.0

    # Check unified height + wrist_roll window + gatekeeper JSON parsing
    ok_decision = parse_gatekeeper_json(
        '{"dispatch": true, "reply": "Right away!", "request_text": "put marshmallow in cup"}'
    )
    assert ok_decision.dispatch is True
    assert ok_decision.reply == "Right away!"
    assert ok_decision.request_text == "put marshmallow in cup"


def test_workspace_print_pdf_geometry_and_markers(tmp_path) -> None:
    from scripts.generate_workspace_print import (
        CANVAS_H_MM,
        DEFAULT_PRINT_MARKERS,
        SO101_BASE_FOOTPRINT_MM,
        X_MIN_MM,
        compute_x_pos_reach_polygon,
        generate_workspace_pdf,
    )

    xs_foot = [p[0] for p in SO101_BASE_FOOTPRINT_MM]
    ys_foot = [p[1] for p in SO101_BASE_FOOTPRINT_MM]
    assert min(xs_foot) >= X_MIN_MM + 5.0
    assert max(xs_foot) == pytest.approx(25.8, abs=0.5)
    assert min(xs_foot) == pytest.approx(-61.2, abs=0.5)
    assert max(ys_foot) == pytest.approx(-min(ys_foot), abs=1e-6)
    assert max(p[0] * 1000.0 for p in DEFAULT_PRINT_MARKERS.values()) <= X_MIN_MM + CANVAS_H_MM - 10.0

    kin = {
        **_sample_kin_cfg(),
        "base_height_m": 0.125,
        "shoulder_offset_x_m": 0.0375,
        "wrist_to_tip_m": 0.170,
        "min_z_m": -0.003,
    }
    pick_poly = compute_x_pos_reach_polygon(kin, z_m=0.0)
    cup_poly = compute_x_pos_reach_polygon(kin, z_m=0.110)
    assert len(pick_poly) > 20
    assert all(px >= -1e-6 for px, _ in pick_poly)
    max_pick_x = max(px for px, _ in pick_poly)
    max_cup_x = max(cx for cx, _ in cup_poly)
    assert max_pick_x == pytest.approx(0.2844, abs=0.005)
    assert max_cup_x < max_pick_x

    # All 4 markers sit outside the z=0 reachable zone and form a convex quad
    ik = SO101Kinematics(kin)
    for mid in (1, 2, 3, 4):
        with pytest.raises(ValueError, match="out of link reach|outside safe workspace"):
            ik.solve_topdown_ik(*DEFAULT_PRINT_MARKERS[mid], 0.0, gripper_pct=50.0)

    out_pdf = tmp_path / "WORKSPACE_PRINT.pdf"
    generate_workspace_pdf(
        {"kinematics": kin, "workspace": {**_sample_workspace_cfg(), "transit_z_m": 0.110}, "aruco": {"dictionary": "DICT_4X4_50"}},
        out_path=out_pdf,
    )
    pdf_bytes = out_pdf.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"/Count 6" in pdf_bytes
    assert b"/M1 " in pdf_bytes and b"/M4 " in pdf_bytes


def test_workspace_print_457x762_preset_geometry_and_markers(tmp_path) -> None:
    import re
    import zlib

    from scripts.generate_workspace_print import (
        MAT_457X762_GRID_ROWS,
        MAT_457X762_HEIGHT_MM,
        MAT_457X762_PRINT_MARKERS,
        MAT_457X762_TILE_H_MM,
        MAT_457X762_WIDTH_MM,
        MAT_457X762_X_MIN_MM,
        SO101_BASE_FOOTPRINT_MM,
        TILE_W_MM,
        generate_workspace_pdf,
    )
    from src.skills.calibration import solve_homography_from_points

    assert MAT_457X762_WIDTH_MM == pytest.approx(762.0)
    assert MAT_457X762_HEIGHT_MM == pytest.approx(457.0)
    assert MAT_457X762_X_MIN_MM == pytest.approx(min(x for x, _ in SO101_BASE_FOOTPRINT_MM), abs=1e-6)
    assert set(MAT_457X762_PRINT_MARKERS) == {1, 2, 3, 4, 5, 6}

    # 1 pair per row and each full 57mm marker box fits cleanly within one tile without crossing seams
    half_box_mm = 28.5
    row_bounds = [
        (MAT_457X762_X_MIN_MM + r * MAT_457X762_TILE_H_MM, MAT_457X762_X_MIN_MM + (r + 1) * MAT_457X762_TILE_H_MM)
        for r in range(MAT_457X762_GRID_ROWS)
    ]
    row_counts = [0, 0, 0]
    half_w_mm = MAT_457X762_WIDTH_MM * 0.5
    for mx_m, my_m in MAT_457X762_PRINT_MARKERS.values():
        mx_mm, my_mm = mx_m * 1000.0, my_m * 1000.0
        assert abs(my_mm) + half_box_mm <= half_w_mm
        assert abs(my_mm) - half_box_mm > TILE_W_MM * 0.5  # never crosses +/-127mm column seams
        matched_rows = [
            idx for idx, (lo, hi) in enumerate(row_bounds)
            if mx_mm - half_box_mm >= lo and mx_mm + half_box_mm <= hi
        ]
        assert len(matched_rows) == 1
        row_counts[matched_rows[0]] += 1
    assert row_counts == [2, 2, 2]

    dummy_px = {mid: (500.0 - my * 1000.0, 500.0 - mx * 1000.0) for mid, (mx, my) in MAT_457X762_PRINT_MARKERS.items()}
    cal = solve_homography_from_points(
        dummy_px, {k: list(v) for k, v in MAT_457X762_PRINT_MARKERS.items()}, (0.2, 0.0, 0.45), 1280, 720
    )
    assert cal.homography.shape == (3, 3)

    kin = {
        **_sample_kin_cfg(),
        "base_height_m": 0.125,
        "shoulder_offset_x_m": 0.0375,
        "wrist_to_tip_m": 0.170,
        "min_z_m": -0.003,
    }
    out_pdf = tmp_path / "WORKSPACE_PRINT_457x762.pdf"
    generate_workspace_pdf(
        {"kinematics": kin, "workspace": {**_sample_workspace_cfg(), "transit_z_m": 0.110}, "aruco": {"dictionary": "DICT_4X4_50"}},
        out_path=out_pdf,
        preset="457x762",
    )
    pdf_bytes = out_pdf.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"/Count 9" in pdf_bytes
    for mid in range(1, 7):
        assert f"/M{mid} ".encode("ascii") in pdf_bytes

    streams = [
        zlib.decompress(m.group(1)).decode("latin1", errors="ignore")
        for m in re.finditer(rb"stream\n(.*?)\nendstream", pdf_bytes, flags=re.S)
    ]
    assert any("457x762 mm" in s for s in streams)


def test_solve_ik_pitched_fk_roundtrip_and_auto_pitch_fallback(tmp_path) -> None:
    from scripts.generate_workspace_print import compute_pitched_reach_polygon, generate_workspace_pdf

    kin_cfg = {
        **_sample_kin_cfg(),
        "base_height_m": 0.1199,
        "shoulder_offset_x_m": 0.0405,
        "wrist_to_tip_m": 0.170,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.003,
        "joint_signs": {"shoulder_pan": -1.0, "wrist_roll": -1.0},
        "joint_offsets_deg": {"shoulder_pan": -9.1},
    }
    ik = SO101Kinematics(kin_cfg)
    for target, pitch in (
        ((0.20, 0.04, 0.015), -90.0),
        ((0.36, 0.04, 0.015), -45.0),
        ((0.36, 0.04, 0.015), -30.0),
    ):
        j = ik.solve_ik(*target, gripper_pct=25.0, pitch_deg=pitch)
        assert ik.solve_fk(j) == pytest.approx(target, abs=1e-6)

    ws_cfg = {
        **_sample_workspace_cfg(),
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "pitched_reach": {
            "enabled": True,
            "min_pitch_deg": -25.0,
            "cup_min_pitch_deg": -35.0,
            "min_wrist_z_m": 0.055,
            "approach_back_m": 0.045,
            "approach_up_m": 0.025,
        },
    }
    home = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}

    # Inside top-down reach: stays at -90 deg and honors requested wrist_roll
    plan_near = resolve_cup_safe_plan(
        ik, (0.20, 0.02, 0.005), (0.14, -0.12, 0.088), "marshmallow", ws_cfg, home, wrist_roll_deg=35.0
    )
    assert plan_near.pick_pitch_deg == pytest.approx(-90.0)
    assert plan_near.cup_pitch_deg == pytest.approx(-90.0)
    assert plan_near.wrist_roll_deg == pytest.approx(35.0)

    # Far pick (r=0.362m) AND far cup (r=0.295m): both fall back to valid pitched reach with wrist_roll=0
    plan_far = resolve_cup_safe_plan(
        ik, (0.36, 0.04, 0.005), (0.26, -0.14, 0.088), "rigid_object", ws_cfg, home, wrist_roll_deg=42.0
    )
    assert -85.0 <= plan_far.pick_pitch_deg <= -25.0
    assert -85.0 <= plan_far.cup_pitch_deg <= -35.0
    assert plan_far.wrist_roll_deg == pytest.approx(0.0)
    for wp in plan_far.waypoints:
        for joint, (lo, hi) in DEFAULT_JOINT_LIMITS_DEG.items():
            assert lo - 1e-6 <= wp.joints_deg[joint] <= hi + 1e-6

    pre_wp = next(w for w in plan_far.waypoints if w.label == "PRE_GRASP")
    px_pre, py_pre, pz_pre = ik.solve_fk(pre_wp.joints_deg)
    assert math.hypot(px_pre, py_pre) < math.hypot(0.36, 0.04)
    assert pz_pre > 0.005

    pitched_poly = compute_pitched_reach_polygon(kin_cfg, ws_cfg, z_m=0.0)
    assert max(p[0] for p in pitched_poly) > 0.39
    pdf_pitched = tmp_path / "WORKSPACE_PITCHED_9.pdf"
    generate_workspace_pdf(
        {"kinematics": kin_cfg, "workspace": ws_cfg, "aruco": {"dictionary": "DICT_4X4_50"}},
        out_path=pdf_pitched,
        grid_rows=3,
    )
    assert pdf_pitched.read_bytes().startswith(b"%PDF-1.4")
    assert b"/Count 9" in pdf_pitched.read_bytes()


def test_dynamic_cup_height_parallax_and_clearances() -> None:
    from src.skills.pick_planner import compute_action_targets, resolve_cup_heights

    ws = {
        **_sample_workspace_cfg(),
        "use_estimated_cup_height": True,
        "cup_rim_z_m": 0.078,
        "cup_drop_z_m": 0.092,
        "transit_z_m": 0.110,
    }
    assert resolve_cup_heights(None, ws) == pytest.approx((0.078, 0.092, 0.110))

    rim_tall, drop_tall, transit_tall = resolve_cup_heights(125, ws)
    assert rim_tall == pytest.approx(0.125)
    assert drop_tall == pytest.approx(0.139)
    assert transit_tall == pytest.approx(0.147)

    cal = MatCalibration(
        homography=np.array([[0.0005, 0.0, 0.0], [0.0, -0.0005, 0.3], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0,
    )
    cfg = {"kinematics": _sample_kin_cfg(), "workspace": ws}

    base_kwargs = dict(
        item_type="marshmallow",
        pick_point=[500, 400],
        pick_box=[480, 380, 520, 420],
        grasp_p1=[500, 380],
        grasp_p2=[500, 420],
        estimated_height_mm=15,
        cup_point=[300, 700],
    )
    t_short = compute_action_targets(cfg, cal, PickDropAction(**base_kwargs, cup_height_mm=60))
    t_tall = compute_action_targets(cfg, cal, PickDropAction(**base_kwargs, cup_height_mm=120))

    assert t_short.cup_xyz[2] == pytest.approx(0.060)
    assert t_short.cup_drop_z_m == pytest.approx(0.074)
    assert t_short.transit_z_m == pytest.approx(0.110)

    assert t_tall.cup_xyz[2] == pytest.approx(0.120)
    assert t_tall.cup_drop_z_m == pytest.approx(0.134)
    assert t_tall.transit_z_m == pytest.approx(0.142)

    # Taller cup pulls cup_xyz radially closer to camera nadir (0, 0)
    assert math.hypot(t_tall.cup_xyz[0], t_tall.cup_xyz[1]) < math.hypot(
        t_short.cup_xyz[0], t_short.cup_xyz[1]
    )


def test_six_aruco_markers_and_occlusion_fallback() -> None:
    markers = {
        1: [0.04, 0.30],
        2: [0.04, -0.30],
        3: [0.40, 0.22],
        4: [0.40, -0.22],
        5: [0.26, 0.34],
        6: [0.26, -0.34],
    }
    px = {mid: (640.0 - my * 1000.0, 500.0 - mx * 1000.0) for mid, (mx, my) in markers.items()}
    cal6 = solve_homography_from_points(px, markers, (0.0, 0.0, 0.56), 1280, 720)
    assert cal6.reprojection_error_m < 1e-6

    # Occluding 1 of 6 markers (5 visible) still succeeds cleanly
    px_occluded = {k: v for k, v in px.items() if k != 6}
    cal5 = solve_homography_from_points(px_occluded, markers, (0.0, 0.0, 0.56), 1280, 720)
    assert cal5.reprojection_error_m < 1e-6

    # Less than 4 visible raises RuntimeError
    px_too_few = {k: px[k] for k in (1, 2, 3)}
    with pytest.raises(RuntimeError, match="at least 4 visible"):
        solve_homography_from_points(px_too_few, markers, (0.0, 0.0, 0.56), 1280, 720)


def test_radial_sag_compensation_lifts_far_targets() -> None:
    from src.skills.pick_planner import compute_action_targets, compute_radial_sag_comp_m

    kin_sag = {
        **_sample_kin_cfg(),
        "radial_sag_m_per_m": 0.08,
        "radial_reach_comp_m_per_m": 0.09,
        "sag_ref_r_m": 0.20,
    }
    assert compute_radial_sag_comp_m(0.15, 0.0, kin_sag) == pytest.approx(0.0)
    assert compute_radial_sag_comp_m(0.30, 0.0, kin_sag) == pytest.approx(0.008)
    assert compute_radial_sag_comp_m(0.0, -0.35, kin_sag) == pytest.approx(0.012)

    kin_signed = {**kin_sag, "radial_sag_inner_m_per_m": 0.075}
    assert compute_radial_sag_comp_m(0.12, 0.0, kin_signed) == pytest.approx(-0.006)
    assert compute_radial_sag_comp_m(0.20, 0.0, kin_signed) == pytest.approx(0.0)
    assert compute_radial_sag_comp_m(0.30, 0.0, kin_signed) == pytest.approx(0.008)

    cal = MatCalibration(
        homography=np.array([[0.0, -0.0005, 0.35], [-0.0005, 0.0, 0.30], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0,
    )
    ws = {
        **_sample_workspace_cfg(),
        "use_estimated_cup_height": True,
        "cup_rim_z_m": 0.078,
        "cup_drop_z_m": 0.106,
        "transit_z_m": 0.115,
    }
    action_far = PickDropAction(
        item_type="marshmallow",
        pick_point=[0, 500],  # v=0, u=640 -> x=0.35, y=-0.02 (r ~ 0.35m)
        pick_box=[0, 480, 30, 520],
        grasp_p1=[15, 480],
        grasp_p2=[15, 520],
        estimated_height_mm=15,
        cup_point=[300, 1000],
        cup_height_mm=80,
    )
    t_no_sag = compute_action_targets({"kinematics": _sample_kin_cfg(), "workspace": ws}, cal, action_far)
    t_sag = compute_action_targets({"kinematics": kin_sag, "workspace": ws}, cal, action_far)
    assert t_sag.pick_xyz[2] > t_no_sag.pick_xyz[2] + 0.010
    assert math.hypot(t_sag.pick_xyz[0], t_sag.pick_xyz[1]) > math.hypot(t_no_sag.pick_xyz[0], t_no_sag.pick_xyz[1]) + 0.010
    assert t_sag.cup_drop_z_m > t_no_sag.cup_drop_z_m


def test_two_angle_90_or_20_cartesian_z_and_xyz_jog_cli(tmp_path) -> None:
    from scripts.check_joints import parse_xyz_jog_command, resolve_two_angle_jog_ik
    from scripts.generate_workspace_print import generate_workspace_pdf

    kin_cfg = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0405,
        "base_height_m": 0.1199,
        "wrist_to_tip_m": 0.170,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
    }
    ik = SO101Kinematics(kin_cfg)
    ws_two = {
        **_sample_workspace_cfg(),
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.106,
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
    }
    home = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}

    # Near pick (-90 deg) & far cup (-20 deg): strictly -90 or -20 with pure Cartesian -Z descent
    plan_mixed = resolve_cup_safe_plan(
        ik, (0.20, 0.02, 0.012), (0.24, -0.18, 0.078), "marshmallow", ws_two, home, wrist_roll_deg=25.0
    )
    assert plan_mixed.pick_pitch_deg == pytest.approx(-90.0)
    assert plan_mixed.cup_pitch_deg == pytest.approx(-20.0)
    assert plan_mixed.wrist_roll_deg == pytest.approx(0.0)
    descend_wps = [w for w in plan_mixed.waypoints if w.label.startswith("DESCEND_STEP") or w.label == "DESCEND_TO_ITEM"]
    assert len(descend_wps) >= 2
    for wp in descend_wps:
        fx, fy, _ = ik.solve_fk(wp.joints_deg)
        assert fx == pytest.approx(0.20, abs=1e-4)
        assert fy == pytest.approx(0.02, abs=1e-4)

    # Far pick (0.34m) & far cup (0.28m): both strictly -20 deg, PRE_GRASP directly over (px, py) with zero XY pullback
    plan_outer = resolve_cup_safe_plan(
        ik, (0.34, 0.04, 0.012), (0.24, -0.16, 0.078), "marshmallow", ws_two, home, wrist_roll_deg=30.0
    )
    assert plan_outer.pick_pitch_deg == pytest.approx(-20.0)
    assert plan_outer.cup_pitch_deg == pytest.approx(-20.0)
    pre_wp = next(w for w in plan_outer.waypoints if w.label == "PRE_GRASP")
    px_pre, py_pre, pz_pre = ik.solve_fk(pre_wp.joints_deg)
    assert px_pre == pytest.approx(0.34, abs=1e-4)
    assert py_pre == pytest.approx(0.04, abs=1e-4)
    assert pz_pre == pytest.approx(0.062, abs=1e-4)

    # check_joints.py --xyz two-angle solver & 0.001 / 0.005 / 0.010 step parser
    p_inner, _ = resolve_two_angle_jog_ik(ik, 0.20, 0.0, 0.015, pitch_mode="auto")
    p_outer, _ = resolve_two_angle_jog_ik(ik, 0.34, 0.0, 0.015, pitch_mode="auto")
    assert p_inner == pytest.approx(-90.0)
    assert p_outer == pytest.approx(-20.0)
    assert parse_xyz_jog_command("1") == ("step", 0.001)
    assert parse_xyz_jog_command("5") == ("step", 0.005)
    assert parse_xyz_jog_command("10") == ("step", 0.010)
    assert parse_xyz_jog_command("w", 0.001) == ("delta", pytest.approx((0.001, 0.0, 0.0)))
    assert parse_xyz_jog_command("0.260 -0.150 0.015") == ("goto", (0.260, -0.150, 0.015))

    # Mat PDF includes light-grey 10cm x 30deg labeled ticks
    pdf_ticks = tmp_path / "WORKSPACE_POLAR.pdf"
    generate_workspace_pdf(
        {"kinematics": kin_cfg, "workspace": ws_two, "aruco": {"dictionary": "DICT_4X4_50"}},
        out_path=pdf_ticks,
        grid_rows=3,
    )
    raw_pdf = pdf_ticks.read_bytes()
    assert raw_pdf.startswith(b"%PDF-1.4")
    # Decompress streams to confirm polar tick text strings are present
    import re as _re, zlib as _zlib
    streams = [
        raw_pdf[m.end() : m.end() + int(m.group(1))]
        for m in _re.finditer(rb"/Length (\d+) >>\r?\nstream\r?\n", raw_pdf)
    ]
    assert streams
    text_blob = b"\n".join(_zlib.decompress(s) for s in streams).decode("latin1", errors="ignore")
    assert r"20cm: \(0.173,+0.100\)" in text_blob
    assert "+30deg" in text_blob
    assert "90 ZONE: Full -90 Safe" in text_blob
    assert "90/20 ZONE: -90 Pick / -20 Cup Drop" in text_blob
    assert "20 ZONE: -20 Pitched Pick" in text_blob
    assert "0.086 0.149 0.098 rg" in text_blob
    assert "0.114 0.176 0.122 rg" in text_blob
    assert "0.137 0.196 0.141 rg" in text_blob
    assert "0.275 0.125 0.125 rg" in text_blob


def test_six_marker_barrel_distortion_auto_fit(tmp_path) -> None:
    """6-marker homography automatically fits radial k1 to remove wide-angle barrel bow in workspace center."""
    import cv2
    from src.skills.calibration import MatCalibration, solve_homography_from_points

    w, h = 1280, 720
    f = 950.0
    cx, cy = w * 0.5, h * 0.5
    k1_true = -0.24

    def world_to_distorted_px(x_m: float, y_m: float) -> tuple[float, float]:
        # Simple overhead perspective (table z=0 at Z_cam=0.58m ahead of camera (0.20, 0.0)) + barrel k1
        z_cam = 0.58
        xn = (-y_m) / z_cam
        yn = (0.20 - x_m) / z_cam
        r2 = xn * xn + yn * yn
        factor = 1.0 + k1_true * r2
        return (cx + f * xn * factor, cy + f * yn * factor)

    markers = {
        1: (0.04, 0.30),
        2: (0.04, -0.30),
        3: (0.40, 0.22),
        4: (0.40, -0.22),
        5: (0.26, 0.34),
        6: (0.26, -0.34),
    }
    detected = {mid: world_to_distorted_px(*xy) for mid, xy in markers.items()}
    cal = solve_homography_from_points(detected, markers, (0.0, 0.0, 0.56), w, h)
    assert cal.lens_k1 < -0.15
    assert cal.reprojection_error_m < 0.001

    # Round-trip save/load & verify interior point (0.100, -0.173) maps accurately (< 2mm)
    cal_path = tmp_path / "cal.yaml"
    cal.save(cal_path)
    loaded = MatCalibration.load(cal_path)
    u_test, v_test = world_to_distorted_px(0.100, -0.173)
    wx, wy, _ = loaded.pixel_to_base_xyz(u_test, v_test, z_target_m=0.0)
    assert wx == pytest.approx(0.100, abs=0.002)
    assert wy == pytest.approx(-0.173, abs=0.002)


def test_locate_marshmallow_xyz_debug_helper() -> None:
    """scripts/locate_marshmallow.py projects Gemini's [y, x] through MatCalibration without moving the arm."""
    from unittest.mock import MagicMock
    from scripts.locate_marshmallow import locate_marshmallow_xyz
    from src.brain.gemini_hydrogen import LocateItemResponse
    from src.skills.calibration import MatCalibration

    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    brain = MagicMock()
    brain.locate_item.return_value = LocateItemResponse(found=True, pick_point=[173, 100], reason="center")
    cams = MagicMock()
    cams.encode_jpeg.return_value = b"jpg"
    cfg = {
        "brain": {"plan_jpeg_quality": 78, "plan_image_max_width": 800},
        "workspace": {"item_pick_z_m": {"marshmallow": 0.003}, "item_point_z_m": {"marshmallow": 0.012}},
        "kinematics": {"radial_sag_m_per_m": 0.058, "radial_reach_comp_m_per_m": 0.015, "sag_ref_r_m": 0.20},
    }
    res = locate_marshmallow_xyz(cfg, cal, brain, cams, np.zeros((1000, 1000, 3), dtype=np.uint8))
    assert res["found"] is True
    scale = 1.0 - 0.012 / 0.56
    assert res["xyz"] == pytest.approx((0.100 * scale, -0.173 * scale, 0.003), abs=1e-4)


def test_pitched_grip_pocket_offset_extends_only_pitched_picks() -> None:
    """Radial pocket inset (+R) applies only to -20 deg picks; fixed-jaw clearance (+Y_grip) applies to both -90 and -20 deg mat picks."""
    from src.skills.pick_planner import (
        compute_action_targets,
        compute_fixed_jaw_clearance_xy,
        compute_pitched_pocket_offset_xy,
    )
    from src.skills.wrist_vision import grip_delta_to_base_xy

    pitched_cfg = {
        "enabled": True,
        "fallback_pitch_deg": -20.0,
        "cup_fallback_pitch_deg": -20.0,
        "pure_z_descent": True,
        "z_step_m": 0.008,
        "min_wrist_z_m": 0.055,
        "approach_up_m": 0.050,
        "grip_pocket_inset_m": 0.012,
        "max_grip_pocket_inset_m": 0.018,
        "fixed_jaw_clearance_m": 0.012,
        "max_fixed_jaw_clearance_m": 0.016,
    }
    # Helpers directly: radial pocket inset applies only at -20 deg; fixed-jaw clearance applies at both -90 and -20 deg
    assert compute_pitched_pocket_offset_xy(0.20, 0.0, -90.0, 0.017, pitched_cfg) == pytest.approx((0.20, 0.0))
    assert compute_fixed_jaw_clearance_xy(0.20, 0.0, -90.0, 0.017, pitched_cfg) == pytest.approx((0.20, 0.012))
    assert compute_fixed_jaw_clearance_xy(
        0.20, 0.0, -90.0, 0.017, pitched_cfg, wrist_roll_deg=90.0
    ) == pytest.approx((0.212, 0.0))
    px_out, py_out = compute_pitched_pocket_offset_xy(0.26, -0.15, -20.0, 0.017, pitched_cfg, max_radius_m=0.42)
    assert math.hypot(px_out, py_out) == pytest.approx(
        math.hypot(0.26, -0.15) + 0.012 * math.cos(math.radians(-20.0)), abs=1e-4
    )
    cx_max, cy_max = compute_pitched_pocket_offset_xy(0.415, 0.0, -20.0, 0.020, pitched_cfg, max_radius_m=0.42)
    assert math.hypot(cx_max, cy_max) == pytest.approx(0.4199, abs=1e-4)
    assert compute_fixed_jaw_clearance_xy(0.32, 0.0, -20.0, 0.017, pitched_cfg) == pytest.approx((0.32, 0.012))

    # Full compute_action_targets: inner -90 deg pick has no pocket shift, outer -20 deg extends +R
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    kin_two = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0345,
        "base_height_m": 0.1127,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
    }
    ws_two = {**_sample_workspace_cfg(), "transit_z_m": 0.115, "pitched_reach": pitched_cfg}
    cfg = {"kinematics": kin_two, "workspace": ws_two}

    inner = PickDropAction(
        item_type="marshmallow",
        pick_point=[0, 180],
        pick_box=[0, 172, 16, 188],
        grasp_p1=[8, 172],
        grasp_p2=[8, 188],
        estimated_height_mm=14,
        cup_point=[0, 260],
        cup_height_mm=78,
    )
    outer = PickDropAction(
        item_type="marshmallow",
        pick_point=[0, 320],
        pick_box=[0, 312, 16, 328],
        grasp_p1=[8, 312],
        grasp_p2=[8, 328],
        estimated_height_mm=14,
        cup_point=[0, 260],
        cup_height_mm=78,
    )
    t_in = compute_action_targets(cfg, cal, inner)
    t_out = compute_action_targets(cfg, cal, outer)
    ws_no_inset = {
        **ws_two,
        "pitched_reach": {**pitched_cfg, "grip_pocket_inset_m": 0.0, "fixed_jaw_clearance_m": 0.0},
    }
    cfg_no_inset = {"kinematics": kin_two, "workspace": ws_no_inset}
    t_in_base = compute_action_targets(cfg_no_inset, cal, inner)
    t_out_base = compute_action_targets(cfg_no_inset, cal, outer)
    assert t_in.pick_pitch_deg == pytest.approx(-90.0)
    assert t_out.pick_pitch_deg == pytest.approx(-20.0)
    exp_dx_in, exp_dy_in = grip_delta_to_base_xy(
        0.0,
        0.012,
        math.atan2(t_in_base.pick_xyz[1], t_in_base.pick_xyz[0]),
        t_in.wrist_roll_deg,
    )
    assert t_in.pick_xyz[0] - t_in_base.pick_xyz[0] == pytest.approx(exp_dx_in, abs=1e-4)
    assert t_in.pick_xyz[1] - t_in_base.pick_xyz[1] == pytest.approx(exp_dy_in, abs=1e-4)
    assert t_in.pick_xyz[2] == pytest.approx(t_in_base.pick_xyz[2], abs=1e-6)
    assert t_out.pick_xyz[0] - t_out_base.pick_xyz[0] == pytest.approx(
        0.012 * math.cos(math.radians(-20.0)), abs=1e-4
    )
    assert t_out.pick_xyz[1] - t_out_base.pick_xyz[1] == pytest.approx(0.012, abs=1e-4)

    # Wide -90 deg rigid_object (28mm) clamps fixed-jaw clearance to max_fixed_jaw_clearance_m (16mm) along +Y_grip
    rigid_wide = PickDropAction(
        item_type="rigid_object",
        pick_point=[0, 180],
        pick_box=[0, 166, 28, 194],
        grasp_p1=[0, 180],
        grasp_p2=[28, 180],
        estimated_height_mm=20,
        cup_point=[0, 260],
        cup_height_mm=78,
    )
    t_wide_base = compute_action_targets(cfg_no_inset, cal, rigid_wide)
    t_wide = compute_action_targets(cfg, cal, rigid_wide)
    assert t_wide.pick_pitch_deg == pytest.approx(-90.0)
    assert t_wide.wrist_roll_deg == pytest.approx(0.0, abs=1e-4)
    assert t_wide.pick_xyz[0] == pytest.approx(t_wide_base.pick_xyz[0], abs=1e-4)
    assert t_wide.pick_xyz[1] - t_wide_base.pick_xyz[1] == pytest.approx(0.016, abs=1e-4)

    # Pitched Z offset & tighter open_clearance_m apply only to -20 deg picks, leaving -90 deg picks untouched
    cfg_pitched_clear = {
        "kinematics": kin_two,
        "workspace": {
            **ws_two,
            "gripper_profiles": {
                **ws_two["gripper_profiles"],
                "use_width_estimate": True,
                "max_jaw_width_m": 0.1416,
                "min_jaw_width_m": 0.0007,
                "open_clearance_m": 0.024,
            },
            "pitched_reach": {
                **pitched_cfg,
                "pick_z_offset_m": 0.006,
                "open_clearance_m": 0.016,
            },
        },
    }
    t_in_pc = compute_action_targets(cfg_pitched_clear, cal, inner)
    t_out_pc = compute_action_targets(cfg_pitched_clear, cal, outer)
    assert t_in_pc.pick_xyz[2] == pytest.approx(t_in_base.pick_xyz[2], abs=1e-6)
    assert t_out_pc.pick_xyz[2] == pytest.approx(t_out_base.pick_xyz[2] + 0.006, abs=1e-6)
    assert t_out_pc.open_pct < t_in_pc.open_pct


def test_non_marshmallow_radial_pick_offset_extends_3mm_along_r() -> None:
    """Non-marshmallows advance +3mm along +R (both -90 and -20 deg) while marshmallows stay unshifted."""
    from src.config import load_hardware_config
    from src.skills.pick_planner import apply_item_radial_offset_xy, compute_action_targets

    offsets = {"marshmallow": 0.0, "sugar_cube": 0.003, "rigid_object": 0.003}
    ws_off = {**_sample_workspace_cfg(), "item_pick_radial_offset_m": offsets}

    # Direct helper check at angled target (0.16, -0.12) -> r = 0.20 m
    base_angle = math.atan2(-0.12, 0.16)
    assert apply_item_radial_offset_xy(0.16, -0.12, "marshmallow", ws_off) == pytest.approx((0.16, -0.12))
    for item_type in ("rigid_object", "sugar_cube"):
        nx, ny = apply_item_radial_offset_xy(0.16, -0.12, item_type, ws_off)
        assert math.hypot(nx, ny) == pytest.approx(0.203, abs=1e-6)
        assert math.atan2(ny, nx) == pytest.approx(base_angle, abs=1e-6)

    # Max radius clamping prevents overshooting workspace_radius_max_m
    cx, cy = apply_item_radial_offset_xy(0.419, 0.0, "rigid_object", ws_off, max_radius_m=0.42)
    assert math.hypot(cx, cy) == pytest.approx(0.4199, abs=1e-6)

    # Full compute_action_targets: -90 deg inner & -20 deg outer
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    kin_two = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0345,
        "base_height_m": 0.1127,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
    }
    pitched_cfg = {
        "enabled": True,
        "fallback_pitch_deg": -20.0,
        "cup_fallback_pitch_deg": -20.0,
        "pure_z_descent": True,
        "z_step_m": 0.008,
        "min_wrist_z_m": 0.055,
        "approach_up_m": 0.050,
        "grip_pocket_inset_m": 0.012,
        "max_grip_pocket_inset_m": 0.018,
        "fixed_jaw_clearance_m": 0.0,
    }
    ws_zero = {**_sample_workspace_cfg(), "transit_z_m": 0.115, "pitched_reach": pitched_cfg}
    ws_plus3 = {**ws_zero, "item_pick_radial_offset_m": offsets}
    cfg_zero = {"kinematics": kin_two, "workspace": ws_zero}
    cfg_plus3 = {"kinematics": kin_two, "workspace": ws_plus3}

    for item_type in ("marshmallow", "sugar_cube", "rigid_object"):
        expected_dr = 0.0 if item_type == "marshmallow" else 0.003
        inner_act = PickDropAction(
            item_type=item_type,
            pick_point=[0, 180],
            pick_box=[0, 172, 16, 188],
            grasp_p1=[8, 172],
            grasp_p2=[8, 188],
            estimated_height_mm=14,
            cup_point=[0, 260],
            cup_height_mm=78,
        )
        t_base = compute_action_targets(cfg_zero, cal, inner_act)
        t_shift = compute_action_targets(cfg_plus3, cal, inner_act)
        assert t_shift.pick_pitch_deg == pytest.approx(-90.0)
        dr = math.hypot(t_shift.pick_xyz[0], t_shift.pick_xyz[1]) - math.hypot(
            t_base.pick_xyz[0], t_base.pick_xyz[1]
        )
        assert dr == pytest.approx(expected_dr, abs=1e-6)

    outer_rigid = PickDropAction(
        item_type="rigid_object",
        pick_point=[0, 320],
        pick_box=[0, 312, 16, 328],
        grasp_p1=[8, 312],
        grasp_p2=[8, 328],
        estimated_height_mm=14,
        cup_point=[0, 260],
        cup_height_mm=78,
    )
    t_out_base = compute_action_targets(cfg_zero, cal, outer_rigid)
    t_out_plus3 = compute_action_targets(cfg_plus3, cal, outer_rigid)
    assert t_out_plus3.pick_pitch_deg == pytest.approx(-20.0)
    assert t_out_plus3.pick_xyz[0] - t_out_base.pick_xyz[0] == pytest.approx(0.003, abs=1e-6)
    assert t_out_plus3.pick_xyz[1] == pytest.approx(0.0, abs=1e-6)

    hw_offsets = load_hardware_config("config/hardware.yaml")["workspace"]["item_pick_radial_offset_m"]
    assert hw_offsets == pytest.approx({"marshmallow": 0.0, "sugar_cube": 0.003, "rigid_object": 0.003})


def test_cup_fencing_link_fk_detours_and_refusal(tmp_path, monkeypatch) -> None:
    """Cup fencing validates arm links + camera sphere across splines, injects detours, and refuses too-close items."""
    from unittest.mock import MagicMock
    from src.brain.gemini_hydrogen import PlanResponse
    from src.main import DrinkAssistantOrchestrator
    from src.skills.cup_fence import CupFenceViolation, check_joint_segment_cup_fence, resolve_cup_fence_spec

    kin_cfg = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0345,
        "base_height_m": 0.1127,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    ik = SO101Kinematics(kin_cfg)
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }

    # 1. Link geometry & dorsal wrist-camera sphere at -90 deg (+R) and -20 deg (+Z above wrist)
    j90 = ik.solve_ik(0.20, 0.0, 0.010, gripper_pct=0.0, pitch_deg=-90.0)
    g90 = ik.solve_link_geometry(j90, cam_along_m=0.045, cam_up_m=0.035)
    assert g90.tip == pytest.approx((0.20, 0.0, 0.010), abs=1e-5)
    assert g90.camera[0] > g90.wrist[0] + 0.030  # dorsal normal faces +R when pointing -90 deg
    assert g90.elbow[2] > g90.wrist[2]

    j20 = ik.solve_ik(0.30, 0.0, 0.010, gripper_pct=0.0, pitch_deg=-20.0)
    g20 = ik.solve_link_geometry(j20, cam_along_m=0.045, cam_up_m=0.035)
    assert g20.camera[2] > g20.wrist[2] + 0.015  # dorsal normal tilts upward (+Z) at -20 deg

    # 2. Tall mug beside pick triggers spline violation without detour and recovers cleanly via detour
    ws_fence = {
        **_sample_workspace_cfg(),
        "cup_rim_z_m": 0.110,
        "cup_drop_z_m": 0.138,
        "transit_z_m": 0.145,
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "cup_fencing": {
            "enabled": True,
            "default_cup_radius_m": 0.050,
            "cup_margin_xy_m": 0.025,
            "cup_margin_z_m": 0.025,
            "wrist_camera_along_m": 0.045,
            "wrist_camera_up_m": 0.035,
            "wrist_camera_radius_m": 0.040,
            "spline_samples_per_segment": 20,
        },
    }
    plan_detour = resolve_cup_safe_plan(
        ik,
        (0.18, 0.14, 0.005),
        (0.20, -0.01, 0.110),
        "marshmallow",
        ws_fence,
        home,
        cup_radius_m=0.050,
        cup_fence_xy=(0.20, -0.01),
    )
    assert plan_detour.min_cup_clearance_m is not None
    assert plan_detour.min_cup_clearance_m >= 0.0
    assert plan_detour.detour_applied is True
    assert any("DETOUR" in w.label for w in plan_detour.waypoints)

    # Confirm returned waypoint sequence satisfies full cosine spline clearance at every step
    spec = resolve_cup_fence_spec((0.20, -0.01), 0.110, ws_fence, cup_radius_m=0.050)
    assert spec is not None
    prev_q = dict(home)
    for wp in plan_detour.waypoints:
        allow_drop = wp.label in {"TRANSIT_OVER_CUP", "DESCEND_TO_CUP_DROP", "RELEASE_IN_CUP", "RETRACT_ABOVE_CUP"}
        assert check_joint_segment_cup_fence(ik, prev_q, wp.joints_deg, spec, allow_drop_mouth=allow_drop) >= -1e-6
        prev_q = wp.joints_deg

    # 3. Marshmallow tucked behind tall cup (forearm passes through mug) or inside fence refuses before moving arm
    for bad_pick in ((0.35, 0.01, 0.005), (0.23, -0.01, 0.005)):
        with pytest.raises(CupFenceViolation) as exc_info:
            resolve_cup_safe_plan(
                ik,
                bad_pick,
                (0.20, -0.01, 0.110),
                "marshmallow",
                ws_fence,
                home,
                cup_radius_m=0.050,
                cup_fence_xy=(0.20, -0.01),
            )
        assert exc_info.value.item_too_close is True

    # 4. End-to-end orchestrator + cup_box + blocked debug overlay & zero motor commands
    cal_dist = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.50], [-0.001, 0.0, 0.50], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
        lens_k1=-0.20,
        lens_focal_px=750.0,
    )
    u_rt, v_rt = cal_dist.base_xyz_to_pixel(0.22, -0.05, z_target_m=0.05)
    bx, by, _ = cal_dist.pixel_to_base_xyz(u_rt, v_rt, z_target_m=0.05)
    assert (bx, by) == pytest.approx((0.22, -0.05), abs=0.002)

    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.50], [-0.001, 0.0, 0.50], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cfg_orch = {
        "arm": {"home_pose_deg": home, "joint_limits_deg": DEFAULT_JOINT_LIMITS_DEG},
        "kinematics": kin_cfg,
        "workspace": {
            **_sample_workspace_cfg(),
            "cup_rim_z_m": 0.078,
            "cup_drop_z_m": 0.106,
            "transit_z_m": 0.115,
            "pitched_reach": ws_fence["pitched_reach"],
            "cup_fencing": ws_fence["cup_fencing"],
            "wrist_servo": {"enabled": False},
        },
        "brain": {},
    }
    arm_mock = MagicMock()
    arm_mock.home_pose_deg = home
    gk_mock = MagicMock()
    orch = DrinkAssistantOrchestrator(cfg_orch, cal, MagicMock(), MagicMock(), arm_mock, gk_mock)
    monkeypatch.chdir(tmp_path)
    blocked_plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[230, 480],  # x~0.268, y=0.020
                pick_box=[222, 472, 238, 488],
                grasp_p1=[222, 480],
                grasp_p2=[238, 480],
                estimated_height_mm=14,
                cup_point=[175, 480],   # x_rim~0.280, y_rim~0.017 (1.2cm from pick -> fenced!)
                cup_box=[125, 420, 225, 540],
                cup_height_mm=78,
            )
        ],
    )
    ok = orch._execute_plan(blocked_plan, frame=np.zeros((1000, 1000, 3), dtype=np.uint8))
    assert ok is False
    arm_mock.execute_waypoints.assert_not_called()
    gk_mock.speak.assert_called_once()
    spoken_block = gk_mock.speak.call_args.args[0].lower()
    assert "oh my, i can't serve any marshmallows" in spoken_block
    assert "away from any cups or bowls" in spoken_block

    # 5. Runtime wrist nudge guard refuses an inward shift that crosses into cup fence
    from dataclasses import replace
    from src.skills.pick_planner import compute_action_targets
    from unittest.mock import patch

    edge_action = PickDropAction(
        item_type="marshmallow",
        pick_point=[215, 380],  # x~0.282, y~0.119
        pick_box=[207, 372, 223, 388],
        grasp_p1=[207, 380],
        grasp_p2=[223, 380],
        estimated_height_mm=14,
        cup_point=[175, 500],   # x_rim~0.280, y=0.000
        cup_box=[125, 440, 225, 560],
        cup_height_mm=78,
    )
    cfg_nudge = {
        **cfg_orch,
        "workspace": {
            **cfg_orch["workspace"],
            "wrist_servo": {"enabled": True, "max_nudge_passes": 1, "min_correction_m": 0.001, "max_correction_m": 0.05},
        },
    }
    orch_nudge = DrinkAssistantOrchestrator(cfg_nudge, cal, MagicMock(), MagicMock(), arm_mock, gk_mock)
    t_edge = compute_action_targets(cfg_nudge, cal, edge_action)
    t_edge = replace(t_edge, cup_xyz=(t_edge.pick_xyz[0], t_edge.pick_xyz[1] - 0.135, t_edge.cup_xyz[2]), cup_fence_xy=(t_edge.pick_xyz[0], t_edge.pick_xyz[1] - 0.135))
    wp_edge = build_cup_safe_waypoints(ik, t_edge.pick_xyz, t_edge.cup_xyz, "marshmallow", cfg_nudge["workspace"], home, cup_radius_m=0.050, cup_fence_xy=t_edge.cup_fence_xy)
    orch_nudge.cameras.capture_wrist.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch("src.main.detect_target_in_wrist_frame") as mock_det, patch(
        "src.main.grip_delta_to_base_xy", return_value=(0.0, -0.045)
    ):
        mock_det.return_value = (MagicMock(found=True, offset_grip_m=(0.0, -0.045), reason="ok"), np.zeros((480, 640, 3), dtype=np.uint8))
        t_after, _, _ = orch_nudge._wrist_nudge_pick_xy(edge_action, t_edge, wp_edge)
    assert t_after.pick_xyz == pytest.approx(t_edge.pick_xyz)
    arm_mock.move_to_joints.assert_not_called()


def test_orchestrator_replans_alternate_pick_when_first_is_fenced(tmp_path, monkeypatch) -> None:
    """When first chosen treat fails cup fence, _execute_plan masks it with a red X and replans to a clear treat."""
    from unittest.mock import MagicMock
    from src.brain.gemini_hydrogen import PlanResponse
    from src.main import DrinkAssistantOrchestrator

    monkeypatch.chdir(tmp_path)
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    kin_cfg = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0345,
        "base_height_m": 0.1127,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.50], [-0.001, 0.0, 0.50], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cfg = {
        "arm": {"home_pose_deg": home, "joint_limits_deg": DEFAULT_JOINT_LIMITS_DEG},
        "kinematics": kin_cfg,
        "workspace": {
            **_sample_workspace_cfg(),
            "cup_rim_z_m": 0.078,
            "cup_drop_z_m": 0.106,
            "transit_z_m": 0.115,
            "pitched_reach": {
                "enabled": True,
                "fallback_pitch_deg": -20.0,
                "cup_fallback_pitch_deg": -20.0,
                "pure_z_descent": True,
                "z_step_m": 0.008,
                "min_wrist_z_m": 0.055,
                "approach_up_m": 0.050,
            },
            "cup_fencing": {
                "enabled": True,
                "default_cup_radius_m": 0.050,
                "cup_margin_xy_m": 0.012,
                "cup_margin_z_m": 0.015,
                "wrist_camera_along_m": 0.045,
                "wrist_camera_up_m": 0.035,
                "wrist_camera_radius_m": 0.032,
                "max_alternate_picks": 2,
            },
            "wrist_servo": {"enabled": False},
        },
        "brain": {"plan_image_max_width": 800, "plan_jpeg_quality": 78},
    }

    fenced_action = PickDropAction(
        item_type="marshmallow",
        pick_point=[230, 480],
        pick_box=[222, 472, 238, 488],
        grasp_p1=[222, 480],
        grasp_p2=[238, 480],
        estimated_height_mm=14,
        cup_point=[175, 480],
        cup_box=[125, 420, 225, 540],
        cup_height_mm=78,
    )
    clear_action = PickDropAction(
        item_type="marshmallow",
        pick_point=[290, 340],  # x~0.21, y~0.16 (well clear of cup)
        pick_box=[282, 332, 298, 348],
        grasp_p1=[282, 340],
        grasp_p2=[298, 340],
        estimated_height_mm=14,
        cup_point=[175, 480],
        cup_box=[125, 420, 225, 540],
        cup_height_mm=78,
    )
    brain_mock = MagicMock()
    brain_mock.plan_task.return_value = PlanResponse(
        feasible=True, spoken_reply="All set!", actions=[clear_action]
    )
    cams_mock = MagicMock()
    cams_mock.encode_jpeg.return_value = b"masked_jpg"
    arm_mock = MagicMock()
    arm_mock.home_pose_deg = home
    gk_mock = MagicMock()
    gk_mock.generate_item_joke.return_value = "Here comes a clear marshmallow!"

    orch = DrinkAssistantOrchestrator(cfg, cal, brain_mock, cams_mock, arm_mock, gk_mock)
    ok = orch._execute_plan(
        PlanResponse(feasible=True, spoken_reply="Done!", actions=[fenced_action]),
        frame=np.zeros((1000, 1000, 3), dtype=np.uint8),
        request_text="put a marshmallow in the cup",
    )
    assert ok is True
    brain_mock.plan_task.assert_called_once()
    assert "[230, 480]" in brain_mock.plan_task.call_args.args[1]
    assert arm_mock.execute_waypoints.called
    gk_mock.speak.assert_called_once_with("Here comes a clear marshmallow!")
    assert (tmp_path / "data" / "last_plan_debug.png").exists()


def test_orchestrator_exhausts_local_plan_candidates_before_replanning_on_fence(tmp_path, monkeypatch) -> None:
    """When plan.actions has [fenced, clear], try clear locally with 0 Gemini replan calls, and verify coarse Z steps."""
    from unittest.mock import MagicMock
    from src.brain.gemini_hydrogen import PlanResponse
    from src.main import DrinkAssistantOrchestrator
    from src.skills.ik_controller import _build_vertical_z_steps

    monkeypatch.chdir(tmp_path)
    home = {"shoulder_pan": -5.4, "shoulder_lift": -95.0, "elbow_flex": 181.0, "wrist_flex": -100.0, "wrist_roll": 0.4, "gripper": 19.9}
    kin_cfg = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0345,
        "base_height_m": 0.1127,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.50], [-0.001, 0.0, 0.50], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cfg = {
        "arm": {"home_pose_deg": home, "joint_limits_deg": DEFAULT_JOINT_LIMITS_DEG},
        "kinematics": kin_cfg,
        "workspace": {
            **_sample_workspace_cfg(),
            "cup_rim_z_m": 0.078,
            "cup_drop_z_m": 0.106,
            "transit_z_m": 0.115,
            "pitched_reach": {
                "enabled": True,
                "fallback_pitch_deg": -20.0,
                "cup_fallback_pitch_deg": -20.0,
                "pure_z_descent": True,
                "z_step_m": 0.020,
                "min_wrist_z_m": 0.055,
                "approach_up_m": 0.050,
            },
            "cup_fencing": {
                "enabled": True,
                "default_cup_radius_m": 0.050,
                "cup_margin_xy_m": 0.012,
                "cup_margin_z_m": 0.015,
                "wrist_camera_along_m": 0.045,
                "wrist_camera_up_m": 0.035,
                "wrist_camera_radius_m": 0.032,
                "max_alternate_picks": 2,
            },
            "wrist_servo": {"enabled": False},
        },
        "brain": {"plan_image_max_width": 800, "plan_jpeg_quality": 78},
    }
    fenced_action = PickDropAction(
        item_type="marshmallow",
        pick_point=[230, 480],
        pick_box=[222, 472, 238, 488],
        grasp_p1=[222, 480],
        grasp_p2=[238, 480],
        estimated_height_mm=14,
        cup_point=[175, 480],
        cup_box=[125, 420, 225, 540],
        cup_height_mm=78,
    )
    clear_action = PickDropAction(
        item_type="marshmallow",
        pick_point=[290, 340],
        pick_box=[282, 332, 298, 348],
        grasp_p1=[282, 340],
        grasp_p2=[298, 340],
        estimated_height_mm=14,
        cup_point=[175, 480],
        cup_box=[125, 420, 225, 540],
        cup_height_mm=78,
    )
    brain_mock = MagicMock()
    cams_mock = MagicMock()
    arm_mock = MagicMock()
    arm_mock.home_pose_deg = home
    gk_mock = MagicMock()
    gk_mock.generate_item_joke.return_value = "Quick pick!"

    orch = DrinkAssistantOrchestrator(cfg, cal, brain_mock, cams_mock, arm_mock, gk_mock)
    ok = orch._execute_plan(
        PlanResponse(feasible=True, spoken_reply="Done!", actions=[fenced_action, clear_action]),
        frame=np.zeros((1000, 1000, 3), dtype=np.uint8),
        request_text="put 1 marshmallow in the cup",
        target_marshmallow_drops=1,
    )
    assert ok is True
    assert brain_mock.plan_task.call_count == 0
    assert arm_mock.execute_waypoints.called

    # Verify coarse 20mm vertical stepping produces 4 steps for 75mm with <=0.18s per step
    coarse_wps = _build_vertical_z_steps(
        SO101Kinematics(kin_cfg),
        0.20,
        0.02,
        0.080,
        0.005,
        30.0,
        0.0,
        -90.0,
        DEFAULT_JOINT_LIMITS_DEG,
        step_m=0.020,
        total_duration_s=0.70,
    )
    assert coarse_wps is not None and len(coarse_wps) == 4
    assert all(wp.duration_s is not None and wp.duration_s <= 0.18 for wp in coarse_wps)

    # Tall mug in inner Green zone (r~0.184m, h=95mm): -90 clips wrist_flex & -20 hits shoulder, so steep -80deg rescues cleanly
    ws_tall_inner = {**cfg["workspace"], "cup_rim_z_m": 0.094, "cup_drop_z_m": 0.122, "transit_z_m": 0.130}
    plan_tall_inner = resolve_cup_safe_plan(
        SO101Kinematics(kin_cfg),
        (0.209, 0.080, 0.004),
        (0.144, -0.114, 0.094),
        "marshmallow",
        ws_tall_inner,
        home,
        cup_radius_m=0.057,
        cup_fence_xy=(0.144, -0.114),
    )
    assert plan_tall_inner.pick_pitch_deg == pytest.approx(-90.0)
    assert -85.0 <= plan_tall_inner.cup_pitch_deg <= -70.0
    assert plan_tall_inner.min_cup_clearance_m is not None
    assert plan_tall_inner.min_cup_clearance_m >= 0.0


def test_bowl_picking_parallax_steep_rescue_and_hollow_mouth_fence() -> None:
    """Tall bowl picks apply item_center_z parallax, vertical rim clearance, hollow-mouth fencing, and steep rescue without flat -20 fallback."""
    from src.brain.gemini_hydrogen import PickDropAction
    from src.skills.cup_fence import CupFenceViolation, resolve_bowl_fence_spec
    from src.skills.pick_planner import compute_action_targets

    kin_cfg = {
        **_sample_kin_cfg(),
        "shoulder_offset_x_m": 0.0345,
        "base_height_m": 0.1127,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    ik = SO101Kinematics(kin_cfg)
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    ws = {
        **_sample_workspace_cfg(),
        "item_pick_z_m": {"sugar_cube": 0.005, "marshmallow": 0.003, "rigid_object": 0.006},
        "cup_rim_z_m": 0.078,
        "cup_drop_z_m": 0.092,
        "transit_z_m": 0.115,
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "cup_fencing": {
            "enabled": True,
            "default_cup_radius_m": 0.050,
            "cup_margin_xy_m": 0.012,
            "cup_margin_z_m": 0.015,
            "drop_rim_clearance_m": 0.005,
            "cam_rim_clearance_m": 0.015,
            "upper_arm_radius_m": 0.022,
            "forearm_radius_m": 0.022,
            "gripper_closed_radius_m": 0.018,
            "gripper_open_radius_m": 0.034,
            "wrist_camera_along_m": 0.045,
            "wrist_camera_up_m": 0.035,
            "wrist_camera_radius_m": 0.032,
            "spline_samples_per_segment": 24,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
            "min_bowl_radius_m": 0.040,
            "max_bowl_radius_m": 0.120,
            "wall_thickness_m": 0.004,
            "bowl_margin_xy_m": 0.002,
            "bowl_margin_z_m": 0.004,
            "rim_clearance_m": 0.003,
            "cam_rim_clearance_m": 0.006,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "tip_below_center_m": 0.012,
            "min_bowl_pick_z_m": 0.006,
            "min_pitch_deg": -55.0,
            "gripper_closed_radius_m": 0.014,
            "gripper_open_radius_m": 0.018,
        },
    }
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cfg = {"kinematics": kin_cfg, "workspace": ws}

    # 1. Centered marshmallow inside an 85mm tall bowl (center at 60mm -> z_pick=48mm, transit >= 120mm)
    bowl_action = PickDropAction(
        item_type="marshmallow",
        pick_point=[70, 180],
        pick_box=[62, 172, 78, 188],
        grasp_p1=[70, 172],
        grasp_p2=[70, 188],
        estimated_height_mm=15,
        cup_point=[220, 140],
        cup_height_mm=78,
        bowl_box=[5, 115, 135, 245],
        bowl_rim_height_mm=85,
        item_center_z_mm=60,
    )
    t_bowl = compute_action_targets(cfg, cal, bowl_action)
    assert t_bowl.is_bowl_pick is True
    assert t_bowl.bowl_rim_z_m == pytest.approx(0.085, abs=1e-4)
    assert t_bowl.item_center_z_m == pytest.approx(0.060, abs=1e-4)
    assert t_bowl.pick_xyz[2] == pytest.approx(0.048, abs=1e-4)
    assert t_bowl.transit_z_m >= 0.085 + 0.035 - 1e-6
    assert t_bowl.bowl_fence_xy is not None
    assert t_bowl.bowl_radius_m is not None
    from src.skills.cup_fence import resolve_cup_fence_spec

    cup_spec_cmp = resolve_cup_fence_spec(t_bowl.cup_fence_xy, t_bowl.cup_xyz[2], ws, cup_radius_m=t_bowl.cup_radius_m)
    bowl_spec_cmp = resolve_bowl_fence_spec(t_bowl.bowl_fence_xy, t_bowl.bowl_rim_z_m, ws, bowl_radius_m=t_bowl.bowl_radius_m)
    assert cup_spec_cmp is not None and bowl_spec_cmp is not None
    assert (bowl_spec_cmp.fence_radius_m - t_bowl.bowl_radius_m) == pytest.approx(0.002, abs=1e-6)
    assert (cup_spec_cmp.fence_radius_m - t_bowl.cup_radius_m) > (bowl_spec_cmp.fence_radius_m - t_bowl.bowl_radius_m)
    assert bowl_spec_cmp.gripper_open_radius_m < cup_spec_cmp.gripper_open_radius_m

    plan_bowl = resolve_cup_safe_plan(
        ik,
        t_bowl.pick_xyz,
        t_bowl.cup_xyz,
        "marshmallow",
        {**ws, "cup_rim_z_m": t_bowl.cup_xyz[2], "cup_drop_z_m": t_bowl.cup_drop_z_m, "transit_z_m": t_bowl.transit_z_m},
        home,
        close_pct_override=t_bowl.close_pct,
        open_pct_override=t_bowl.open_pct,
        cup_radius_m=t_bowl.cup_radius_m,
        cup_fence_xy=t_bowl.cup_fence_xy,
        bowl_rim_z_m=t_bowl.bowl_rim_z_m,
        bowl_radius_m=t_bowl.bowl_radius_m,
        bowl_fence_xy=t_bowl.bowl_fence_xy,
    )
    assert -90.0 <= plan_bowl.pick_pitch_deg <= -80.0
    pre_wp = next(w for w in plan_bowl.waypoints if w.label == "PRE_GRASP")
    assert ik.solve_fk(pre_wp.joints_deg)[2] >= 0.085 + 0.025 - 1e-3

    # 2. Treat tucked right against the inner bowl wall is rejected by the hollow-mouth bowl fence
    wall_xyz = (t_bowl.bowl_fence_xy[0] + t_bowl.bowl_radius_m - 0.010, t_bowl.bowl_fence_xy[1], 0.040)
    with pytest.raises(CupFenceViolation, match="bowl wall"):
        resolve_cup_safe_plan(
            ik,
            wall_xyz,
            t_bowl.cup_xyz,
            "marshmallow",
            {**ws, "cup_rim_z_m": t_bowl.cup_xyz[2], "cup_drop_z_m": t_bowl.cup_drop_z_m, "transit_z_m": t_bowl.transit_z_m},
            home,
            close_pct_override=t_bowl.close_pct,
            open_pct_override=t_bowl.open_pct,
            cup_radius_m=t_bowl.cup_radius_m,
            cup_fence_xy=t_bowl.cup_fence_xy,
            bowl_rim_z_m=t_bowl.bowl_rim_z_m,
            bowl_radius_m=t_bowl.bowl_radius_m,
            bowl_fence_xy=t_bowl.bowl_fence_xy,
        )

    # 3. Slightly farther tall bowl uses steep rescue (-85..-55 deg), never flat -20 deg
    plan_steep = resolve_cup_safe_plan(
        ik,
        (0.245, 0.0, 0.055),
        (0.18, -0.16, 0.078),
        "marshmallow",
        {**ws, "cup_rim_z_m": 0.078, "cup_drop_z_m": 0.092, "transit_z_m": 0.130},
        home,
        bowl_rim_z_m=0.095,
        bowl_radius_m=0.070,
        bowl_fence_xy=(0.245, 0.0),
    )
    assert -85.0 <= plan_steep.pick_pitch_deg <= -55.0

    # 4. Far outer bowl (r=0.36m) refuses flat -20 deg with an explicit Bowl target error
    with pytest.raises(ValueError, match="Bowl target"):
        resolve_cup_safe_plan(
            ik,
            (0.36, 0.0, 0.045),
            (0.18, -0.16, 0.078),
            "marshmallow",
            {**ws, "cup_rim_z_m": 0.078, "cup_drop_z_m": 0.092, "transit_z_m": 0.130},
            home,
            bowl_rim_z_m=0.095,
            bowl_radius_m=0.070,
            bowl_fence_xy=(0.36, 0.0),
        )
    assert resolve_bowl_fence_spec(None, None, ws) is None


def test_mat_pick_avoids_obstacle_bowl_as_solid_fence_and_keeps_mat_reach() -> None:
    """Mat picks avoid a visible obstacle bowl as a solid cylinder while preserving mat pick depth & -20 deg reach."""
    from src.brain.gemini_hydrogen import PickDropAction, PlanResponse
    from src.skills.calibration import MatCalibration
    from src.skills.cup_fence import CupFenceViolation, resolve_bowl_fence_spec
    from src.skills.ik_controller import DEFAULT_JOINT_LIMITS_DEG, SO101Kinematics, resolve_cup_safe_plan
    from src.skills.pick_planner import compute_action_targets

    kin_cfg = {
        "base_height_m": 0.1127,
        "shoulder_offset_x_m": 0.0345,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    ik = SO101Kinematics(kin_cfg)
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    ws = {
        **_sample_workspace_cfg(),
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "cup_drop_clearance_m": 0.014,
        "cup_transit_clearance_m": 0.035,
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "cup_fencing": {
            "enabled": True,
            "default_cup_radius_m": 0.045,
            "min_cup_radius_m": 0.035,
            "max_cup_radius_m": 0.085,
            "cup_margin_xy_m": 0.012,
            "cup_margin_z_m": 0.015,
            "drop_rim_clearance_m": 0.005,
            "cam_rim_clearance_m": 0.015,
            "upper_arm_radius_m": 0.022,
            "forearm_radius_m": 0.022,
            "gripper_closed_radius_m": 0.018,
            "gripper_open_radius_m": 0.034,
            "wrist_camera_along_m": 0.045,
            "wrist_camera_up_m": 0.035,
            "wrist_camera_radius_m": 0.032,
            "spline_samples_per_segment": 24,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.060,
            "min_bowl_radius_m": 0.040,
            "max_bowl_radius_m": 0.120,
            "wall_thickness_m": 0.004,
            "bowl_margin_xy_m": 0.002,
            "bowl_margin_z_m": 0.004,
            "obstacle_margin_xy_m": 0.010,
            "obstacle_margin_z_m": 0.012,
            "rim_clearance_m": 0.003,
            "cam_rim_clearance_m": 0.006,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "tip_below_center_m": 0.012,
            "min_bowl_pick_z_m": 0.006,
            "min_pitch_deg": -55.0,
            "gripper_closed_radius_m": 0.014,
            "gripper_open_radius_m": 0.018,
        },
    }
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.50], [-0.001, 0.0, 0.50], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cfg = {"kinematics": kin_cfg, "workspace": ws}

    # PlanResponse carries obstacle_bowl_box=(x=0.22, y=0.00, rim=95mm) between mat marshmallow (x=0.27, y=0.21, r=0.34m) and cup (x=0.19, y=-0.13)
    plan_resp = PlanResponse(
        feasible=True,
        spoken_reply="All done!",
        obstacle_bowl_box=[220, 440, 340, 560],
        obstacle_bowl_rim_height_mm=95,
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[230, 290],
                pick_box=[222, 282, 238, 298],
                grasp_p1=[230, 282],
                grasp_p2=[230, 298],
                estimated_height_mm=15,
                cup_point=[310, 630],
                cup_height_mm=78,
            )
        ],
    )
    t_mat = compute_action_targets(
        cfg,
        cal,
        plan_resp.actions[0],
        obstacle_bowl_box=plan_resp.obstacle_bowl_box,
        obstacle_bowl_rim_height_mm=plan_resp.obstacle_bowl_rim_height_mm,
    )
    assert t_mat.is_bowl_pick is False
    assert t_mat.bowl_fence_xy is not None
    assert t_mat.bowl_rim_z_m is not None
    assert t_mat.pick_xyz[2] < 0.006  # Flat mat height (~2mm), NOT elevated bowl center depth
    assert t_mat.transit_z_m >= float(t_mat.bowl_rim_z_m) + 0.035 - 1e-6

    obs_spec = resolve_bowl_fence_spec(
        t_mat.bowl_fence_xy,
        t_mat.bowl_rim_z_m,
        ws,
        bowl_radius_m=t_mat.bowl_radius_m,
        as_obstacle=True,
    )
    assert obs_spec is not None
    assert (obs_spec.fence_radius_m - float(t_mat.bowl_radius_m)) == pytest.approx(0.010, abs=1e-6)
    assert obs_spec.gripper_open_radius_m > 0.025  # Uses mat open jaw radius, not narrow bowl jaw radius

    safe_plan = resolve_cup_safe_plan(
        ik,
        t_mat.pick_xyz,
        t_mat.cup_xyz,
        "marshmallow",
        {**ws, "cup_rim_z_m": t_mat.cup_xyz[2], "cup_drop_z_m": t_mat.cup_drop_z_m, "transit_z_m": t_mat.transit_z_m},
        home,
        close_pct_override=t_mat.close_pct,
        open_pct_override=t_mat.open_pct,
        wrist_roll_deg=t_mat.wrist_roll_deg,
        joint_limits_deg=DEFAULT_JOINT_LIMITS_DEG,
        cup_radius_m=t_mat.cup_radius_m,
        cup_fence_xy=t_mat.cup_fence_xy,
        bowl_rim_z_m=t_mat.bowl_rim_z_m,
        bowl_radius_m=t_mat.bowl_radius_m,
        bowl_fence_xy=t_mat.bowl_fence_xy,
        is_bowl_pick=t_mat.is_bowl_pick,
    )
    assert safe_plan.pick_pitch_deg == pytest.approx(-20.0, abs=1.0)  # Far mat pick still uses -20 deg

    # 2. A mat item tucked against/inside the obstacle bowl footprint is rejected as solid keep-out (item_too_close=True)
    with pytest.raises(CupFenceViolation) as exc_info:
        resolve_cup_safe_plan(
            ik,
            (float(t_mat.bowl_fence_xy[0]), float(t_mat.bowl_fence_xy[1]), 0.002),
            t_mat.cup_xyz,
            "marshmallow",
            {**ws, "cup_rim_z_m": t_mat.cup_xyz[2], "cup_drop_z_m": t_mat.cup_drop_z_m, "transit_z_m": t_mat.transit_z_m},
            home,
            cup_radius_m=t_mat.cup_radius_m,
            cup_fence_xy=t_mat.cup_fence_xy,
            bowl_rim_z_m=t_mat.bowl_rim_z_m,
            bowl_radius_m=t_mat.bowl_radius_m,
            bowl_fence_xy=t_mat.bowl_fence_xy,
            is_bowl_pick=False,
        )
    assert exc_info.value.item_too_close is True


def test_streamlined_cup_drop_and_pocket_check_durations() -> None:
    """Speedup #6: cup drops omit multi-step descent & tighten durations; POCKET_CHECK prefers direct arc & steep pitch."""
    from src.skills.ik_controller import (
        DEFAULT_JOINT_LIMITS_DEG,
        SO101Kinematics,
        resolve_cup_safe_plan,
        solve_bowl_pocket_check_waypoints,
    )

    kin_cfg = {
        "base_height_m": 0.1072,
        "shoulder_offset_x_m": 0.0264,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    ik = SO101Kinematics(kin_cfg)
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.4,
        "gripper": 19.9,
    }
    ws = {
        "pre_grasp_offset_m": 0.052,
        "item_pick_z_m": {"marshmallow": 0.001},
        "cup_rim_z_m": 0.098,
        "transit_z_m": 0.133,
        "cup_drop_z_m": 0.112,
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.020,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "gripper_profiles": {"open_pct": 75.0, "marshmallow": {"close_pct": 10.0}},
        "cup_fencing": {
            "enabled": True,
            "cup_margin_xy_m": 0.012,
            "cup_margin_z_m": 0.015,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "pocket_check_clear_margin_m": 0.030,
            "rim_transit_clearance_m": 0.035,
        },
    }

    for cup_xyz in ((0.180, -0.110, 0.098), (0.280, 0.000, 0.098)):
        res = resolve_cup_safe_plan(
            ik=ik,
            pick_xyz=(0.200, 0.000, 0.001),
            cup_xyz=cup_xyz,
            item_type="marshmallow",
            workspace_cfg=ws,
            home_pose_deg=home,
            joint_limits_deg=DEFAULT_JOINT_LIMITS_DEG,
            enforce_fence=False,
        )
        labels = [w.label for w in res.waypoints]
        assert not any(lbl.startswith("DESCEND_TO_CUP_STEP_") for lbl in labels)
        t_over = next(w for w in res.waypoints if w.label == "TRANSIT_OVER_CUP")
        d_cup = next(w for w in res.waypoints if w.label == "DESCEND_TO_CUP_DROP")
        r_cup = next(w for w in res.waypoints if w.label == "RELEASE_IN_CUP")
        ret_cup = next(w for w in res.waypoints if w.label == "RETRACT_ABOVE_CUP")
        assert t_over.duration_s <= 1.15
        assert d_cup.duration_s <= 0.40
        assert r_cup.duration_s <= 0.35
        assert ret_cup.duration_s <= 0.45

    bowl_xy = (0.14, 0.12)
    cup_xy = (0.17, -0.10)
    from_q = ik.solve_ik(bowl_xy[0], bowl_xy[1], 0.115, gripper_pct=15.0, pitch_deg=-85.0)
    chk_wps = solve_bowl_pocket_check_waypoints(
        ik,
        bowl_xy=bowl_xy,
        bowl_radius_m=0.065,
        cup_xy=cup_xy,
        cup_radius_m=0.050,
        z_check_m=0.115,
        gripper_pct=15.0,
        from_joints_deg=from_q,
        workspace_cfg=ws,
        bowl_rim_z_m=0.080,
        cup_rim_z_m=0.078,
        preferred_pitch_deg=-85.0,
    )
    assert chk_wps is not None
    assert len(chk_wps) == 1
    assert chk_wps[0].label == "POCKET_CHECK"
    assert chk_wps[0].duration_s is not None and chk_wps[0].duration_s <= 0.50
    pitch_deg = 90.0 - (
        chk_wps[0].joints_deg["shoulder_lift"]
        + chk_wps[0].joints_deg["elbow_flex"]
        + chk_wps[0].joints_deg["wrist_flex"]
    )
    assert pitch_deg == pytest.approx(-85.0, abs=1.0)


def test_refresh_calibration_from_frame_detects_and_solves_shifted_camera() -> None:
    """Uncovered overhead frames detect ArUco markers, recover from camera shifts, and guard 4-marker k1."""
    import cv2
    from src.skills.calibration import refresh_calibration_from_frame

    markers = {
        1: [0.040, 0.300],
        2: [0.040, -0.300],
        3: [0.355, 0.240],
        4: [0.355, -0.240],
        5: [0.170, 0.345],
        6: [0.170, -0.345],
    }
    aruco_cfg = {
        "dictionary": "DICT_4X4_50",
        "auto_recalibrate": True,
        "corner_markers": markers,
        "camera_position_m": [0.03, 0.0, 0.57],
    }
    h_stale = np.array([[0.0, -0.001, 0.520], [-0.001, 0.0, 0.640], [0.0, 0.0, 1.0]], dtype=np.float64)
    stale_cal = MatCalibration(
        homography=h_stale,
        camera_position_m=(0.03, 0.0, 0.57),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0,
    )

    def _render(visible_ids: tuple[int, ...], du: float, dv: float) -> np.ndarray:
        frame = np.full((720, 1280, 3), (32, 48, 28), dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for mid in visible_ids:
            wx, wy = markers[mid]
            cu = int(round(640.0 - wy * 1000.0 + du))
            cv_ = int(round(520.0 - wx * 1000.0 + dv))
            frame[cv_ - 42 : cv_ + 43, cu - 42 : cu + 43] = (245, 245, 245)
            marker_img = cv2.aruco.generateImageMarker(dictionary, mid, 61)
            marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
            frame[cv_ - 30 : cv_ + 31, cu - 30 : cu + 31] = marker_bgr
        return frame

    # 1) All 6 markers shifted by (+25, -15) px -> detects & solves within 2mm
    shifted_6 = _render((1, 2, 3, 4, 5, 6), du=25.0, dv=-15.0)
    cal_new, updated, note = refresh_calibration_from_frame(shifted_6, stale_cal, aruco_cfg)
    assert updated is True, note
    assert cal_new.reprojection_error_m < 0.001
    # World (0.20, 0.05) appears at shifted pixel u = 640 - 50 + 25 = 615, v = 520 - 200 - 15 = 305
    gx, gy, _ = cal_new.pixel_to_base_xyz(615.0, 305.0, z_target_m=0.0)
    assert (gx, gy) == pytest.approx((0.20, 0.05), abs=0.002)

    # 2) Only 4 markers visible with existing lens_k1 and <3mm drift -> keeps current k1
    cam_k = np.array([[949.76, 0.0, 640.0], [0.0, 949.76, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.15, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pts_px = np.array([[640.0 - wy * 1000.0, 520.0 - wx * 1000.0] for wx, wy in markers.values()], dtype=np.float64)
    pts_w = np.array(list(markers.values()), dtype=np.float64)
    und = cv2.undistortPoints(pts_px.reshape(-1, 1, 2), cam_k, dist, P=cam_k).reshape(-1, 2)
    h_k1, _ = cv2.findHomography(und, pts_w, method=0)
    assert h_k1 is not None
    cal_with_k1 = MatCalibration(
        homography=h_k1,
        camera_position_m=(0.03, 0.0, 0.57),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0002,
        lens_k1=-0.15,
        lens_focal_px=949.76,
    )
    unshifted_4 = _render((1, 2, 3, 4), du=0.0, dv=0.0)
    cal_kept, upd_kept, _ = refresh_calibration_from_frame(unshifted_4, cal_with_k1, aruco_cfg)
    assert upd_kept is False
    assert cal_kept.lens_k1 == pytest.approx(-0.15)

    # 3) Only 4 markers visible with >3mm shift -> adopts fresh 4-marker solve
    shifted_4 = _render((1, 2, 3, 4), du=25.0, dv=-15.0)
    cal_4, upd_4, _ = refresh_calibration_from_frame(shifted_4, cal_with_k1, aruco_cfg)
    assert upd_4 is True
    gx4, gy4, _ = cal_4.pixel_to_base_xyz(615.0, 305.0, z_target_m=0.0)
    assert (gx4, gy4) == pytest.approx((0.20, 0.05), abs=0.002)

    # 4) Blank frame (<4 markers) safely keeps current calibration
    blank = np.full((720, 1280, 3), (32, 48, 28), dtype=np.uint8)
    cal_blank, upd_blank, _ = refresh_calibration_from_frame(blank, stale_cal, aruco_cfg)
    assert upd_blank is False
    assert cal_blank is stale_cal


def test_compact_plan_schema_hoists_cup_bowl_and_omits_marshmallow_grasp_axes() -> None:
    """Speedup #2.1 & #2.2: shared cup/bowl fields hydrate onto actions and marshmallows omit grasp_p1/p2."""
    import cv2
    import numpy as np
    from pydantic import ValidationError

    from src.brain.gemini_hydrogen import PickDropAction, PlanResponse
    from src.config import load_hardware_config
    from src.skills.calibration import MatCalibration
    from src.skills.pick_planner import annotate_action_overlay, compute_action_targets

    plan = PlanResponse(
        feasible=True,
        spoken_reply="All done!",
        cup_point=[360, 210],
        cup_box=[315, 165, 405, 255],
        cup_height_mm=95,
        bowl_box=[80, 160, 180, 260],
        bowl_rim_height_mm=65,
        item_center_z_mm=22,
        actions=[
            # Loose mat pick explicitly marked in_bowl=False (omits grasp_p1/p2 & cup_*/bowl_*)
            PickDropAction(
                item_type="marshmallow",
                pick_point=[250, 150],
                pick_box=[242, 142, 258, 158],
                estimated_height_mm=15,
                in_bowl=False,
            ),
            # Bowl pick explicitly marked in_bowl=True (inherits bowl_box, bowl_rim_height_mm, item_center_z_mm)
            PickDropAction(
                item_type="marshmallow",
                pick_point=[130, 210],
                pick_box=[122, 202, 138, 218],
                estimated_height_mm=15,
                in_bowl=True,
            ),
            # Omitted in_bowl with pick_point inside plan.bowl_box infers bowl membership
            PickDropAction(
                item_type="marshmallow",
                pick_point=[140, 220],
                pick_box=[132, 212, 148, 228],
                estimated_height_mm=15,
            ),
            # Omitted in_bowl with pick_point outside plan.bowl_box stays a loose mat pick
            PickDropAction(
                item_type="marshmallow",
                pick_point=[300, 120],
                pick_box=[292, 112, 308, 128],
                estimated_height_mm=15,
            ),
        ],
    )

    assert plan.obstacle_bowl_box == [80, 160, 180, 260]
    assert plan.obstacle_bowl_rim_height_mm == 65

    mat_explicit, bowl_explicit, bowl_inferred, mat_inferred = plan.actions
    for act in plan.actions:
        assert act.cup_point == [360, 210]
        assert act.cup_box == [315, 165, 405, 255]
        assert act.cup_height_mm == 95

    assert mat_explicit.bowl_box is None and mat_explicit.bowl_rim_height_mm is None
    assert mat_inferred.bowl_box is None and mat_inferred.bowl_rim_height_mm is None
    for b_act in (bowl_explicit, bowl_inferred):
        assert b_act.in_bowl is True
        assert b_act.bowl_box == [80, 160, 180, 260]
        assert b_act.bowl_rim_height_mm == 65
        assert b_act.item_center_z_mm == 22

    # Legacy obstacle_bowl_box-only plan does NOT promote loose mat actions to bowl picks
    legacy_obs_plan = PlanResponse(
        feasible=True,
        spoken_reply="All done!",
        cup_point=[360, 210],
        obstacle_bowl_box=[80, 160, 180, 260],
        obstacle_bowl_rim_height_mm=65,
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[130, 210],
                pick_box=[122, 202, 138, 218],
                estimated_height_mm=15,
            ),
        ],
    )
    assert legacy_obs_plan.actions[0].bowl_box is None
    assert legacy_obs_plan.actions[0].in_bowl is None

    # feasible=True with missing cup_point everywhere raises ValidationError
    with pytest.raises(ValidationError):
        PlanResponse(
            feasible=True,
            spoken_reply="All done!",
            actions=[
                PickDropAction(
                    item_type="marshmallow",
                    pick_point=[250, 150],
                    pick_box=[242, 142, 258, 158],
                    estimated_height_mm=15,
                ),
            ],
        )

    # compute_action_targets and annotate_action_overlay handle grasp_p1=None, grasp_p2=None
    cfg = load_hardware_config("config/hardware.yaml")
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    targets = compute_action_targets(
        cfg,
        cal,
        mat_explicit,
        obstacle_bowl_box=plan.obstacle_bowl_box,
        obstacle_bowl_rim_height_mm=plan.obstacle_bowl_rim_height_mm,
    )
    assert targets.width_m > 0.01
    assert targets.wrist_roll_deg == pytest.approx(0.0)
    assert targets.is_bowl_pick is False
    assert targets.bowl_fence_xy is not None

    canvas = np.zeros((1000, 1000, 3), dtype=np.uint8)
    annotate_action_overlay(
        canvas,
        1,
        mat_explicit,
        targets.width_m * 1000.0,
        1000,
        1000,
        calibration=cal,
        targets=targets,
    )
    assert int(canvas.sum()) > 0


def test_gemini_brain_resolves_minimal_thinking_level_and_tracks_usage() -> None:
    """Speedup #2.4b: 'minimal' maps to ThinkingLevel.MINIMAL and usage_metadata is recorded."""
    from types import SimpleNamespace
    from google.genai import types

    from src.brain.gemini_hydrogen import GeminiHydrogenBrain, PickDropAction, PlanResponse

    assert GeminiHydrogenBrain._resolve_thinking_level("minimal") == types.ThinkingLevel.MINIMAL

    brain = GeminiHydrogenBrain(thinking_level="minimal", api_key="test-key")
    assert brain.thinking_level == types.ThinkingLevel.MINIMAL
    assert brain.last_usage_metadata is None

    fake_plan = PlanResponse(
        feasible=True,
        spoken_reply="All done!",
        cup_point=[360, 210],
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[250, 150],
                pick_box=[242, 142, 258, 158],
                estimated_height_mm=15,
            )
        ],
    )
    usage_obj = SimpleNamespace(thoughts_token_count=12, candidates_token_count=64)

    class _FakeModels:
        def __init__(self) -> None:
            self.last_config = None

        def generate_content(self, *, model, contents, config):  # noqa: ARG002
            self.last_config = config
            return SimpleNamespace(parsed=fake_plan, usage_metadata=usage_obj, text="{}")

    fake_models = _FakeModels()
    brain.client = SimpleNamespace(models=fake_models)  # type: ignore[assignment]
    res = brain.plan_task(b"jpg-bytes", "put a marshmallow in the cup")
    assert res is fake_plan
    assert brain.last_usage_metadata is usage_obj
    assert fake_models.last_config.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
