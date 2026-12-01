"""Offline tests for local OpenCV wrist-camera visual centering and pocket verification."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.brain.gemini_hydrogen import PickDropAction, PlanResponse
from src.main import DrinkAssistantOrchestrator
from src.skills.calibration import MatCalibration
from src.skills.wrist_vision import (
    check_pocket_occupied,
    detect_target_in_wrist_frame,
    grip_delta_to_base_xy,
)


def _sample_wrist_cfg(enabled: bool = True) -> dict:
    return {
        "wrist_servo": {
            "enabled": enabled,
            "pinch_uv": [320, 320],
            "roi_radius_px": [130, 115],
            "mm_per_px": 0.25,
            "u_axis_to_grip": [0.0, -1.0],
            "v_axis_to_grip": [-1.0, 0.0],
            "min_correction_m": 0.002,
            "max_correction_m": 0.022,
            "verify_pocket": True,
            "pocket_fill_threshold": 0.14,
            "max_regrab_attempts": 1,
        }
    }


def _synth_wrist_frame(blob_uv: tuple[int, int] | None = (320, 320), blob_bgr=(250, 250, 250)) -> np.ndarray:
    # Pinkish-red tabletop mat background + two dark TPU jaws at bottom left/right
    frame = np.full((480, 640, 3), (170, 145, 225), dtype=np.uint8)
    cv2.rectangle(frame, (170, 330), (245, 479), (15, 15, 15), -1)
    cv2.rectangle(frame, (395, 330), (470, 479), (15, 15, 15), -1)
    if blob_uv is not None:
        cv2.circle(frame, blob_uv, 24, blob_bgr, -1)
    return frame


def test_detect_target_and_grip_to_base_rotation() -> None:
    cfg = _sample_wrist_cfg()
    frame = _synth_wrist_frame(blob_uv=(360, 300))  # +40px right (+u -> -y_grip 10mm), -20px up (-v -> +x_grip 5mm)
    det, _ = detect_target_in_wrist_frame(frame, cfg)
    assert det.found is True
    assert det.centroid_uv is not None
    assert det.centroid_uv[0] == pytest.approx(360.0, abs=2.0)
    assert det.centroid_uv[1] == pytest.approx(300.0, abs=2.0)
    assert det.offset_grip_m[0] == pytest.approx(0.005, abs=0.001)
    assert det.offset_grip_m[1] == pytest.approx(-0.010, abs=0.001)

    # At pan=0, wrist_roll=0 -> grip XY equals base XY
    dx0, dy0 = grip_delta_to_base_xy(0.010, 0.0, pan_rad=0.0, wrist_roll_deg=0.0)
    assert (dx0, dy0) == pytest.approx((0.010, 0.0), abs=1e-6)

    # Rotate base pan by +90 deg -> gripper +x maps to base +y
    dx90, dy90 = grip_delta_to_base_xy(0.010, 0.0, pan_rad=math.pi * 0.5, wrist_roll_deg=0.0)
    assert (dx90, dy90) == pytest.approx((0.0, 0.010), abs=1e-6)

    # Rotate wrist_roll +90 deg CW at pan=0 -> gripper +x maps to base -y
    dx_cw, dy_cw = grip_delta_to_base_xy(0.010, 0.0, pan_rad=0.0, wrist_roll_deg=90.0)
    assert (dx_cw, dy_cw) == pytest.approx((0.0, -0.010), abs=1e-6)


def test_detect_target_ignores_darker_cast_shadow() -> None:
    cfg = _sample_wrist_cfg()
    frame = _synth_wrist_frame(blob_uv=(340, 290), blob_bgr=(245, 245, 245))
    # Add an even darker large cast shadow shifted up-left on the pinkish mat
    cv2.circle(frame, (305, 265), 32, (95, 78, 128), -1)
    cv2.circle(frame, (340, 290), 22, (245, 245, 245), -1)
    det, _ = detect_target_in_wrist_frame(frame, cfg)
    assert det.found is True
    assert det.centroid_uv is not None
    assert det.centroid_uv[0] == pytest.approx(340.0, abs=3.0)
    assert det.centroid_uv[1] == pytest.approx(290.0, abs=3.0)


def test_check_pocket_occupied_empty_vs_held() -> None:
    cfg = _sample_wrist_cfg()
    empty = _synth_wrist_frame(blob_uv=None)
    held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))

    res_empty, _ = check_pocket_occupied(empty, cfg, reference_open_bgr=empty)
    res_held, _ = check_pocket_occupied(held, cfg, reference_open_bgr=empty)
    assert res_empty.occupied is False
    assert res_held.occupied is True
    assert res_held.fill_ratio > res_empty.fill_ratio


def test_orchestrator_wrist_nudge_and_regrab_on_empty_pocket(tmp_path) -> None:
    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    kin = {
        "base_height_m": 0.125,
        "shoulder_offset_x_m": 0.0375,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.170,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.32,
        "min_z_m": -0.003,
    }
    ws = {
        "pre_grasp_offset_m": 0.065,
        "item_pick_z_m": {"sugar_cube": 0.012, "marshmallow": 0.005, "rigid_object": 0.012},
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "gripper_profiles": {
            "open_pct": 75.0,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
        },
        **cfg_ws,
    }
    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )

    off_center = _synth_wrist_frame(blob_uv=(360, 320))
    residual_trim = _synth_wrist_frame(blob_uv=(336, 320))
    empty = _synth_wrist_frame(blob_uv=None)
    centered = _synth_wrist_frame(blob_uv=(320, 320))

    cams = MagicMock()
    # Attempt 1: initial off_center nudge -> 2nd closed-loop trim pass -> empty pocket check -> retry PRE_GRASP centered
    cams.capture_wrist.side_effect = [off_center, residual_trim, empty, centered]

    arm = MagicMock()
    arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    arm.execute_waypoints.return_value = None

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=MagicMock(),
        cameras=cams,
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
        mode="cocoa",
    )
    plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[200, 0],
                pick_box=[190, 0, 210, 20],
                grasp_p1=[200, 0],
                grasp_p2=[200, 15],
                estimated_height_mm=15,
                cup_point=[160, 120],
            )
        ],
    )
    assert orch._execute_plan(plan, frame=None, request_text="marshmallow") is True
    # Pass 1 nudge + Pass 2 trim + empty pocket check + retry PRE_GRASP re-center
    assert cams.capture_wrist.call_count == 4
    # Pass 1 move_to_joints + Pass 2 trim move_to_joints + 1 retry return-to-PRE_GRASP move_to_joints
    assert arm.move_to_joints.call_count == 3
    assert arm.execute_waypoints.call_count == 4
    assert (tmp_path / "wrist_servo_debug.jpg").exists()
    assert (tmp_path / "wrist_servo_trim_debug.jpg").exists()
    assert (tmp_path / "wrist_pocket_debug.jpg").exists()


def test_orchestrator_pitched_pick_skips_nudge_and_checks_pocket_upright(tmp_path) -> None:
    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    cfg_ws["wrist_servo"]["max_regrab_attempts"] = 2
    kin = {
        "base_height_m": 0.1199,
        "shoulder_offset_x_m": 0.0405,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.170,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.003,
    }
    ws = {
        "pre_grasp_offset_m": 0.065,
        "item_pick_z_m": {"sugar_cube": 0.012, "marshmallow": 0.005, "rigid_object": 0.012},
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
        "gripper_profiles": {
            "open_pct": 75.0,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
        },
        **cfg_ws,
    }
    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )

    empty = _synth_wrist_frame(blob_uv=None)
    held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams = MagicMock()
    # Pocket check only runs upright after LIFT_CLEAR (no open PRE_GRASP wrist nudge calls!)
    cams.capture_wrist.side_effect = [empty, held]

    arm = MagicMock()
    arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    arm.execute_waypoints.return_value = None

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=MagicMock(),
        cameras=cams,
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="rigid_object",
                pick_point=[370, 0],
                pick_box=[360, 0, 380, 20],
                grasp_p1=[370, 0],
                grasp_p2=[370, 20],
                estimated_height_mm=15,
                cup_point=[160, 120],
            )
        ],
    )
    assert orch._execute_plan(plan, frame=None, request_text="block") is True
    assert cams.capture_wrist.call_count == 2  # empty on attempt 1 -> held on attempt 2 (no open nudge calls)
    assert arm.move_to_joints.call_count == 1  # return to axial PRE_GRASP once on empty pocket retry
    assert arm.execute_waypoints.call_count == 4  # to_pre + pick_lift + retry pick_lift + transit_home
    assert not (tmp_path / "wrist_servo_debug.jpg").exists()
    assert (tmp_path / "wrist_pocket_debug.jpg").exists()


def test_pitched_20_wrist_servo_profile_selection(tmp_path) -> None:
    from src.skills.wrist_vision import resolve_wrist_servo_cfg

    scfg = {
        "enabled": True,
        "pinch_uv": [320, 85],
        "mm_per_px": 0.2523,
        "pitched_20": {
            "enabled": True,
            "pinch_uv": [315, 160],
            "mm_per_px": 0.31,
        },
    }
    cfg_top = resolve_wrist_servo_cfg({"wrist_servo": scfg}, pitch_deg=-90.0)
    cfg_20 = resolve_wrist_servo_cfg({"wrist_servo": scfg}, pitch_deg=-20.0)
    assert cfg_top["pinch_uv"] == [320, 85]
    assert cfg_20["pinch_uv"] == [315, 160]
    assert cfg_20["mm_per_px"] == pytest.approx(0.31)

    # Disabled pitched_20 keeps base profile
    scfg_off = {**scfg, "pitched_20": {**scfg["pitched_20"], "enabled": False}}
    assert resolve_wrist_servo_cfg({"wrist_servo": scfg_off}, pitch_deg=-20.0)["pinch_uv"] == [320, 85]


def test_cocoa_bright_treat_ignores_green_red_zone_seam() -> None:
    """In Cocoa mode (prefer_bright=True), a white marshmallow straddling a Green/Red mat seam is locked onto without drifting onto the zone boundary."""
    from src.skills.wrist_vision import detect_target_in_wrist_frame

    h, w = 480, 640
    # Top half Medium Green, bottom half Coral Red (OpenCV BGR order)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:240, :] = (90, 190, 70)
    img[240:, :] = (70, 70, 220)

    # White marshmallow slightly offset from pinch_uv=(320, 240) right over the Green/Red seam
    cx, cy = 352, 238
    cv2.circle(img, (cx, cy), 18, (248, 248, 248), -1)

    cfg = {
        "wrist_servo": {
            "enabled": True,
            "pinch_uv": [320, 240],
            "roi_radius_px": [140, 140],
            "min_area_px": 120,
            "max_area_frac": 0.40,
            "u_axis_to_grip": [1.0, 0.0],
            "v_axis_to_grip": [0.0, 1.0],
        }
    }
    det, _ = detect_target_in_wrist_frame(img, cfg, pitch_deg=-90.0, prefer_bright=True)
    assert det.found is True
    assert det.centroid_uv is not None
    assert abs(det.centroid_uv[0] - cx) <= 8.0
    assert abs(det.centroid_uv[1] - cy) <= 8.0
