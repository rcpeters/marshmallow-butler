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
        mode="toy",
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


def test_pitched_20_dark_jaws_and_red_seam_do_not_skew_target() -> None:
    """At -20 deg (ignore_dark_jaws=True, low pinch_uv), 30% black jaw + bottom Red seam must not skew bg_lab or clip target."""
    from src.skills.wrist_vision import detect_target_in_wrist_frame

    h, w = 480, 640
    # Light-pink mat printed under indoor AWB + bottom Coral Red strip
    img = np.full((h, w, 3), (155, 148, 172), dtype=np.uint8)
    img[440:, :] = (95, 105, 165)
    # Dark black TPU left jaw & shadow occupying ~30% of the tracking ROI
    cv2.rectangle(img, (100, 290), (255, 479), (14, 14, 14), -1)
    # White cylinder shifted +Y into bottom-right quadrant of ROI where _suppress_jaw_corners used to clip
    cx, cy = 338, 405
    cv2.circle(img, (cx, cy), 20, (215, 222, 218), -1)

    cfg = {
        "wrist_servo": {
            "enabled": True,
            "ignore_dark_jaws": True,
            "pinch_uv": [274, 396],
            "roi_radius_px": [140, 110],
            "lab_contrast_min": 14.0,
            "u_axis_to_grip": [0.0, -1.0],
            "v_axis_to_grip": [-1.0, 0.0],
        }
    }
    for bright in (False, True):
        det, _ = detect_target_in_wrist_frame(img, cfg, pitch_deg=-90.0, prefer_bright=bright)
        assert det.found is True
        assert det.centroid_uv is not None
        assert abs(det.centroid_uv[0] - cx) <= 6.0
        assert abs(det.centroid_uv[1] - cy) <= 6.0

    # Shaded white cylinder (L~150, nearly same brightness as pale Pink L~159) + Coral Red bottom strip under prefer_bright
    lab_scene = np.full((h, w, 3), [159, 134, 126], dtype=np.uint8)
    lab_scene[440:, :] = [127, 144, 137]
    img_shaded = cv2.cvtColor(lab_scene, cv2.COLOR_LAB2BGR)
    cv2.rectangle(img_shaded, (100, 290), (255, 479), (14, 14, 14), -1)
    cyl_bgr = cv2.cvtColor(np.uint8([[[151, 121, 128]]]), cv2.COLOR_LAB2BGR)[0, 0].tolist()
    cv2.circle(img_shaded, (275, 396), 20, cyl_bgr, -1)
    cfg_shaded = {"wrist_servo": {**cfg["wrist_servo"], "pinch_uv": [315, 385], "lab_contrast_min": 11.5}}
    det_shaded, _ = detect_target_in_wrist_frame(img_shaded, cfg_shaded, pitch_deg=-90.0, prefer_bright=True)
    assert det_shaded.found is True
    assert det_shaded.centroid_uv is not None
    assert abs(det_shaded.centroid_uv[0] - 275.0) <= 6.0
    assert abs(det_shaded.centroid_uv[1] - 396.0) <= 6.0

    # Heavy left-side cast shadow covering ~45% of non-dark ROI must not make unshadowed right-half Pink appear as foreground
    lab_heavy_shadow = np.full((h, w, 3), [159, 134, 126], dtype=np.uint8)
    lab_heavy_shadow[270:, :305] = [132, 133, 127]  # large jaw shadow across left half of ROI
    lab_heavy_shadow[440:, :] = [127, 144, 137]
    img_heavy = cv2.cvtColor(lab_heavy_shadow, cv2.COLOR_LAB2BGR)
    cv2.rectangle(img_heavy, (100, 290), (225, 479), (14, 14, 14), -1)
    cv2.circle(img_heavy, (328, 397), 20, cyl_bgr, -1)
    det_heavy, _ = detect_target_in_wrist_frame(img_heavy, cfg_shaded, pitch_deg=-90.0, prefer_bright=True)
    assert det_heavy.found is True
    assert det_heavy.centroid_uv is not None
    assert abs(det_heavy.centroid_uv[0] - 328.0) <= 6.0
    assert abs(det_heavy.centroid_uv[1] - 397.0) <= 6.0


def test_cocoa_pocket_check_rejects_shiny_empty_tpu_jaws() -> None:
    """In Cocoa mode (prefer_bright=True), empty grey-lit TPU jaw edges over light grey mat must report EMPTY, while a white marshmallow reports HOLD."""
    from src.skills.wrist_vision import check_pocket_occupied

    cfg = _sample_wrist_cfg()
    cfg["wrist_servo"]["pocket_uv"] = [262, 315]
    cfg["wrist_servo"]["pocket_half_size_px"] = [28, 28]

    # Empty closed dark TPU jaws with a lighter grey specular bevel inside the pocket over ~L=174 mat
    empty = np.full((480, 640, 3), (170, 175, 170), dtype=np.uint8)
    cv2.rectangle(empty, (236, 288), (259, 343), (15, 15, 15), -1)
    cv2.rectangle(empty, (264, 288), (288, 343), (20, 20, 20), -1)
    cv2.rectangle(empty, (260, 290), (269, 340), (75, 75, 78), -1)  # shiny empty TPU edge

    res_empty, _ = check_pocket_occupied(empty, cfg, prefer_bright=True)
    assert res_empty.occupied is False

    # Held bright white marshmallow filling the pocket between jaws
    held = empty.copy()
    cv2.circle(held, (262, 315), 18, (248, 248, 248), -1)
    res_held, _ = check_pocket_occupied(held, cfg, prefer_bright=True)
    assert res_held.occupied is True
    assert res_held.fill_ratio > res_empty.fill_ratio

    # Held shaded marshmallow (Lab L~85 inside dark closed jaws against lighter L~150 mat above)
    shaded_held = empty.copy()
    shaded_held[:290, :] = (145, 145, 150)
    cv2.circle(shaded_held, (262, 315), 20, (82, 82, 84), -1)
    res_shaded, _ = check_pocket_occupied(shaded_held, cfg, prefer_bright=True)
    assert res_shaded.occupied is True
    assert res_shaded.fill_ratio >= 0.45

    # Held sideways bright marshmallow whose own upper dome fills bg_strip (dbg < 20!) between dark jaws
    sideways_held = empty.copy()
    sideways_held[240:290, 234:290] = (140, 140, 145)
    cv2.circle(sideways_held, (262, 315), 22, (132, 132, 136), -1)
    res_side, _ = check_pocket_occupied(sideways_held, cfg, prefer_bright=True)
    assert res_side.occupied is True
    assert res_side.fill_ratio >= 0.85


def test_orchestrator_retry_relocates_via_overhead_and_aborts_if_still_empty(tmp_path, monkeypatch) -> None:
    """On empty pocket, retry clears arm home, captures fresh overhead frame to locate moved marshmallow, and aborts instead of pretending to drop if retry still misses."""
    monkeypatch.setattr("src.main.save_debug_overlay", lambda *args, **kwargs: None)
    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    kin = {
        "base_height_m": 0.1127,
        "shoulder_offset_x_m": 0.0345,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.165,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.003,
    }
    ws = {
        "pre_grasp_offset_m": 0.052,
        "item_pick_z_m": {"sugar_cube": 0.005, "marshmallow": 0.003, "rigid_object": 0.006},
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.106,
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

    centered = _synth_wrist_frame(blob_uv=(320, 320))
    empty = _synth_wrist_frame(blob_uv=None)
    held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))

    # Scenario 1: Attempt 1 misses (empty), overhead relocates to (230, +20mm), Attempt 2 succeeds (held)
    cams = MagicMock()
    cams.capture_overhead.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpg"
    cams.capture_wrist.side_effect = [centered, empty, centered, held]

    relocated_plan = PlanResponse(
        feasible=True,
        spoken_reply="Found it!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[230, 20],
                pick_box=[220, 10, 240, 30],
                grasp_p1=[230, 10],
                grasp_p2=[230, 30],
                estimated_height_mm=16,
                cup_point=[180, 120],
            )
        ],
    )
    brain = MagicMock()
    brain.plan_task.return_value = relocated_plan

    arm = MagicMock()
    arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    arm.execute_waypoints.return_value = None

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    initial_plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[200, 0],
                pick_box=[190, 0, 210, 20],
                grasp_p1=[200, 0],
                grasp_p2=[200, 15],
                estimated_height_mm=16,
                cup_point=[180, 120],
            )
        ],
    )
    assert orch._execute_plan(initial_plan, frame=None, request_text="marshmallow") is True
    assert arm.move_home.call_count == 1
    assert cams.capture_overhead.call_count == 1
    assert brain.plan_task.call_count == 1

    # Scenario 2: Overhead relocates, Attempt 2 STILL empty -> aborts without running cup drop waypoints
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    cams2.encode_jpeg.return_value = b"jpg"
    cams2.capture_wrist.side_effect = [centered, empty, centered, empty]
    arm2 = MagicMock()
    arm2.home_pose_deg = dict(arm.home_pose_deg)
    arm2.execute_waypoints.return_value = None
    orch2 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=brain,
        cameras=cams2,
        arm=arm2,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    assert orch2._execute_plan(initial_plan, frame=None, request_text="marshmallow") is False
    executed_labels = [wp.label for call in arm2.execute_waypoints.call_args_list for wp in call.args[0]]
    assert "TRANSIT_OVER_CUP" not in executed_labels
    assert "RELEASE_IN_CUP" not in executed_labels


def test_wrist_disabled_skips_wrist_camera_and_retries_on_tactile_miss() -> None:
    from src.hardware.arm import GripResult

    cfg_ws = _sample_wrist_cfg(enabled=False)
    cfg_ws["wrist_servo"]["max_regrab_attempts"] = 1
    kin = {
        "base_height_m": 0.115,
        "shoulder_offset_x_m": 0.030,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.095,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.32,
        "min_z_m": 0.008,
    }
    ws = {
        "pre_grasp_offset_m": 0.065,
        "item_pick_z_m": {"sugar_cube": 0.012, "marshmallow": 0.015, "rigid_object": 0.012},
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "gripper_profiles": {
            "open_pct": 75.0,
            "contact_detection": {
                "enabled": True,
                "item_types": ["rigid_object", "sugar_cube"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
        },
        **cfg_ws,
    }
    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cams = MagicMock()
    cams.capture_overhead.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpg"

    initial_plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[200, 0],
                pick_box=[190, 0, 210, 20],
                grasp_p1=[200, 0],
                grasp_p2=[200, 15],
                estimated_height_mm=16,
                cup_point=[180, 120],
            )
        ],
    )
    brain = MagicMock()
    brain.plan_task.return_value = initial_plan

    arm = MagicMock()
    arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    # Attempt 1 pick_lift fails post-lift torque check -> overhead reacquire -> Attempt 2 succeeds -> transit_home
    arm.execute_waypoints.side_effect = [
        None,
        GripResult(contact_detected=False, final_pct=0.0, peak_load=90, peak_current_ma=50.0),
        None,
        GripResult(contact_detected=True, final_pct=14.0, peak_load=260, peak_current_ma=140.0),
        None,
    ]
    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    assert orch._execute_plan(initial_plan, frame=None, request_text="marshmallow") is True
    cams.capture_wrist.assert_not_called()
    assert brain.plan_task.call_count == 1
    assert arm.move_home.call_count == 1


def test_combined_grip_check_logic_or_default_vs_and_with_debug_logs(tmp_path, caplog) -> None:
    import logging
    from src.hardware.arm import GripResult

    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    ws = {"wrist_servo": cfg_ws["wrist_servo"]}
    cams = MagicMock()
    empty = _synth_wrist_frame(blob_uv=None)
    held_img = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams.capture_wrist.side_effect = [empty, empty, held_img, held_img]

    tactile_true = GripResult(
        contact_detected=True,
        final_pct=11.0,
        peak_load=260,
        peak_current_ma=140.0,
        final_deg=-34.5,
        final_load=255,
        lag_ticks=22,
        torque_limit=550,
    )
    tactile_false = GripResult(
        contact_detected=False,
        final_pct=0.0,
        peak_load=95,
        peak_current_ma=55.0,
        final_deg=-44.0,
        final_load=90,
        lag_ticks=2,
        torque_limit=550,
    )

    kin = {
        "base_height_m": 0.115,
        "shoulder_offset_x_m": 0.030,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.095,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.32,
        "min_z_m": 0.008,
    }
    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {}},
        calibration=MagicMock(),
        brain=MagicMock(),
        cameras=cams,
        arm=MagicMock(),
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )

    # 1) Default ('or'): empty wrist + tactile True -> held=True
    held_or, _ = orch._check_pick_held(
        tactile_true, None, use_wrist_pocket=True, use_tactile=True, debug_dir=tmp_path
    )
    assert held_or is True

    # 2) 'and': empty wrist + tactile True -> held=False and logs gripper angle & torque telemetry
    ws["wrist_servo"]["grip_check_logic"] = "and"
    with caplog.at_level(logging.WARNING):
        held_and_1, _ = orch._check_pick_held(
            tactile_true, None, use_wrist_pocket=True, use_tactile=True, debug_dir=tmp_path
        )
    assert held_and_1 is False
    assert "gripper=11.0%/-34.5deg" in caplog.text
    assert "load=255" in caplog.text
    assert "torque_lim=550" in caplog.text

    # 3) 'and': occupied wrist + tactile False -> held=False
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        held_and_2, _ = orch._check_pick_held(
            tactile_false, None, use_wrist_pocket=True, use_tactile=True, debug_dir=tmp_path
        )
    assert held_and_2 is False
    assert "gripper=0.0%/-44.0deg" in caplog.text
    assert "load=90" in caplog.text

    # 4) 'and': occupied wrist + tactile True -> held=True
    held_and_3, _ = orch._check_pick_held(
        tactile_true, None, use_wrist_pocket=True, use_tactile=True, debug_dir=tmp_path
    )
    assert held_and_3 is True


def test_detect_lens_cover_dark_flat_and_clear_frames() -> None:
    from src.hardware.cameras import detect_lens_cover

    rng = np.random.default_rng(7)
    # 1) Dark lens cap with mild sensor noise + faint edge light leak
    dark_cap = rng.integers(2, 12, size=(240, 320, 3), dtype=np.uint8)
    dark_cap[:10, :, :] = 180
    res_dark = detect_lens_cover(dark_cap, "overhead")
    assert res_dark.covered is True
    assert res_dark.reason == "dark_cap"

    # 2) Frosted / uniform lens cover (brighter but featureless)
    flat_cap = np.full((240, 320, 3), 125, dtype=np.uint8)
    flat_cap += rng.integers(0, 4, size=(240, 320, 3), dtype=np.uint8)
    res_flat = detect_lens_cover(flat_cap, "wrist")
    assert res_flat.covered is True
    assert res_flat.reason == "flat_cover"

    # 3) Clear dark workspace mat with white ArUco / text patches
    clear_mat = np.full((240, 320, 3), (25, 38, 22), dtype=np.uint8)
    clear_mat[60:110, 80:130] = (240, 240, 240)
    clear_mat[72:98, 92:118] = (15, 15, 15)
    res_clear = detect_lens_cover(clear_mat, "overhead")
    assert res_clear.covered is False
    assert res_clear.reason == "ok"


def test_check_startup_lens_covers_polls_speaks_and_skips(monkeypatch) -> None:
    from src.main import check_startup_lens_covers

    clear = np.full((240, 320, 3), (25, 38, 22), dtype=np.uint8)
    clear[60:110, 80:130] = (240, 240, 240)
    clear[72:98, 92:118] = (15, 15, 15)
    dark = np.full((240, 320, 3), 4, dtype=np.uint8)

    # 1) Covered overhead on first check -> speaks reminder -> uncovered on second check -> speaks clear
    cams = MagicMock()
    cams.capture_overhead.side_effect = [dark, clear]
    cams.capture_wrist.side_effect = [clear, clear]
    gk = MagicMock()
    cfg = {
        "workspace": {"wrist_servo": {"enabled": True}},
        "cameras": {"lens_cover_check": {"enabled": True, "poll_interval_s": 0.2}},
    }
    assert check_startup_lens_covers(cfg, cams, gatekeeper=gk, sleep_fn=lambda _s: None) is True
    assert cams.capture_overhead.call_count == 2
    assert cams.capture_wrist.call_count == 2
    assert gk.speak.call_count == 2
    assert "overhead camera lens cover is still on" in gk.speak.call_args_list[0].args[0]
    assert "clear" in gk.speak.call_args_list[1].args[0].lower()

    # 2) wrist_servo.enabled=False skips wrist camera check
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = clear
    cfg_no_wrist = {
        "workspace": {"wrist_servo": {"enabled": False}},
        "cameras": {"lens_cover_check": {"enabled": True}},
    }
    assert check_startup_lens_covers(cfg_no_wrist, cams2, sleep_fn=lambda _s: None) is True
    cams2.capture_wrist.assert_not_called()

    # 3) Ctrl+C during waiting skips cleanly and returns False
    cams3 = MagicMock()
    cams3.capture_overhead.return_value = dark
    def _raise_kbi(_s: float) -> None:
        raise KeyboardInterrupt

    assert check_startup_lens_covers(cfg_no_wrist, cams3, sleep_fn=_raise_kbi) is False


def test_orchestrator_bowl_pick_skips_wrist_nudge_and_keeps_pocket_check(tmp_path) -> None:
    """Bowl picks skip PRE_GRASP wrist XY centering nudges while still verifying pocket at LIFT_CLEAR."""
    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    kin = {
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
    ws = {
        "pre_grasp_offset_m": 0.052,
        "item_pick_z_m": {"sugar_cube": 0.005, "marshmallow": 0.003, "rigid_object": 0.006},
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "gripper_profiles": {
            "open_pct": 75.0,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
        },
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
            "tip_below_center_m": 0.006,
            "min_bowl_pick_z_m": 0.008,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "min_pitch_deg": -55.0,
        },
        **cfg_ws,
    }
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams = MagicMock()
    cams.capture_wrist.return_value = held
    arm = MagicMock()
    arm.home_pose_deg = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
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
        ],
    )
    assert orch._execute_plan(plan, frame=None, request_text="marshmallow from bowl") is True
    # Only 1 wrist capture (LIFT_CLEAR pocket check), zero PRE_GRASP wrist centering nudges
    assert cams.capture_wrist.call_count == 1
    assert not (tmp_path / "wrist_servo_debug.jpg").exists()
    assert (tmp_path / "wrist_pocket_debug.jpg").exists()


def test_bowl_side_measure_caches_and_remeasures_when_moved(tmp_path, monkeypatch) -> None:
    """First bowl pick slides wrist cam to measure, subsequent calls use cached context (1 pic), and moving re-measures."""
    from src.brain.gemini_hydrogen import BowlMeasureResponse

    monkeypatch.setattr("src.main.save_debug_overlay", lambda *args, **kwargs: None)
    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    kin = {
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
    ws = {
        "pre_grasp_offset_m": 0.052,
        "item_pick_z_m": {"sugar_cube": 0.005, "marshmallow": 0.003, "rigid_object": 0.006},
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "gripper_profiles": {
            "open_pct": 75.0,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
        },
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "side_measure_enabled": True,
            "remeasure_distance_m": 0.045,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
            "tip_below_center_m": 0.006,
            "min_bowl_pick_z_m": 0.008,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "min_pitch_deg": -55.0,
        },
        **cfg_ws,
    }
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams = MagicMock()
    cams.capture_overhead.return_value = frame
    cams.capture_wrist.return_value = held
    cams.encode_jpeg.return_value = b"jpg"

    bowl_a = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[70, 210],
                pick_box=[62, 202, 78, 218],
                grasp_p1=[70, 202],
                grasp_p2=[70, 218],
                estimated_height_mm=15,
                cup_point=[220, 140],
                cup_height_mm=78,
                bowl_box=[5, 145, 135, 275],
                bowl_rim_height_mm=80,
                item_center_z_mm=55,
            )
        ],
    )
    bowl_moved = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[140, 210],
                pick_box=[132, 202, 148, 218],
                grasp_p1=[140, 202],
                grasp_p2=[140, 218],
                estimated_height_mm=15,
                cup_point=[260, 140],
                cup_height_mm=78,
                bowl_box=[75, 145, 205, 275],
                bowl_rim_height_mm=80,
                item_center_z_mm=55,
            )
        ],
    )
    brain = MagicMock()
    brain.plan_task.side_effect = [bowl_a, bowl_a, bowl_moved]
    brain.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=92,
        bowl_diameter_mm=130,
        item_center_z_mm=70,
        fill_level="full",
        reason="side view shows 92mm tall bowl",
    )
    gk = MagicMock()
    gk.generate_item_joke.return_value = "A marshmallow joke!"
    arm = MagicMock()
    arm.home_pose_deg = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    arm.execute_waypoints.return_value = None

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk,
        verify_drops=False,
        mode="toy",
    )

    # 1) First request: measures bowl via side view & speaks announcement
    assert orch.handle_request("marshmallow from bowl") is True
    assert brain.measure_bowl.call_count == 1
    assert any("measuring the bowl" in str(c.args[0]).lower() for c in gk.speak.call_args_list)
    assert (tmp_path / "bowl_measure_debug.jpg").exists()

    # 2) Second request at same bowl spot: 1 overhead pic with cached bowl_context, NO re-measure
    assert orch.handle_request("another marshmallow from bowl") is True
    assert brain.measure_bowl.call_count == 1
    second_call_kwargs = brain.plan_task.call_args_list[1].kwargs
    assert "92 mm" in second_call_kwargs.get("bowl_context", "")
    assert "130 mm" in second_call_kwargs.get("bowl_context", "")

    # 3) Third request after bowl moved > 4.5cm: triggers fresh side-view measurement
    assert orch.handle_request("marshmallow from moved bowl") is True
    assert brain.measure_bowl.call_count == 2


def test_bowl_probe_steps_down_until_contact_and_aborts_on_rock_bottom(tmp_path) -> None:
    """Bowl air-pinch retracts +12mm / descends -18mm (net -6mm) until contact, or aborts on arm torque guard."""
    from src.hardware.arm import ArmGuardResult, GripResult
    from src.main import MeasuredBowl

    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    kin = {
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
    ws = {
        "pre_grasp_offset_m": 0.052,
        "item_pick_z_m": {"sugar_cube": 0.005, "marshmallow": 0.003, "rigid_object": 0.006},
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "gripper_profiles": {
            "open_pct": 75.0,
            "contact_detection": {
                "enabled": True,
                "item_types": ["rigid_object", "sugar_cube"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
        },
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.008,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "side_measure_enabled": False,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
            "tip_below_center_m": 0.006,
            "min_bowl_pick_z_m": 0.008,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "min_pitch_deg": -55.0,
            "probe_enabled": True,
            "probe_retract_m": 0.012,
            "probe_descend_m": 0.018,
            "probe_max_steps": 6,
            "probe_update_cached_top": True,
        },
        **cfg_ws,
    }
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[70, 210],
                pick_box=[62, 202, 78, 218],
                grasp_p1=[70, 202],
                grasp_p2=[70, 218],
                estimated_height_mm=15,
                cup_point=[220, 140],
                cup_height_mm=78,
                bowl_box=[5, 145, 135, 275],
                bowl_rim_height_mm=85,
                item_center_z_mm=60,
            )
        ],
    )
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }

    # Scenario 1: Step 0 misses (tactile=False + wrist=empty at LIFT_CLEAR); Step 1 (-6mm) grabs soft treat with
    # tactile=False, keeps jaws closed to LIFT_CLEAR where wrist pocket check confirms marshmallow -> updates top & drops in cup!
    empty_pocket = _synth_wrist_frame(blob_uv=None)
    held_pocket = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams1 = MagicMock()
    cams1.capture_wrist.side_effect = [empty_pocket, held_pocket]
    arm1 = MagicMock()
    arm1.home_pose_deg = dict(home)
    arm1.read_arm_loads.return_value = {"shoulder_pan": 0, "shoulder_lift": 200, "elbow_flex": -150, "wrist_flex": 20}
    arm1.move_to_joints_guarded.return_value = ArmGuardResult(
        triggered=False,
        reason="ok",
        final_loads={"shoulder_pan": 0, "shoulder_lift": 195, "elbow_flex": 30, "wrist_flex": 35},
    )
    arm1.close_gripper_until_contact.side_effect = [
        GripResult(contact_detected=False, final_pct=0.0, peak_load=145, peak_current_ma=26.0),
        GripResult(contact_detected=False, final_pct=0.0, peak_load=190, peak_current_ma=32.0),  # Weak marshmallow torque!
    ]

    orch1 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=MagicMock(),
        cameras=cams1,
        arm=arm1,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    orch1._measured_bowl = MeasuredBowl(
        center_xy=(0.210, -0.070), rim_height_mm=85, diameter_mm=130, radius_m=0.065, item_center_z_mm=60
    )
    assert orch1._execute_plan(plan, frame=None, request_text="marshmallow from bowl") is True
    assert arm1.close_gripper_until_contact.call_count == 2
    assert cams1.capture_wrist.call_count == 2
    assert arm1.move_to_joints.call_count == 1  # One PRE_GRASP re-open above rim before step 1 descent
    # Cached pile top updated from 60mm down to ~54mm (42mm catch + 12mm bite depth)
    assert orch1._measured_bowl.item_center_z_mm is not None
    assert orch1._measured_bowl.item_center_z_mm < 60
    executed_labels1 = [wp.label for call in arm1.execute_waypoints.call_args_list for wp in call.args[0]]
    assert "RELEASE_IN_CUP" in executed_labels1

    # Scenario 2: Step 0 empty at LIFT_CLEAR -> re-enters & trips arm torque guard on step 1 -> lifts out, homes, speaks rock bottom
    cams2 = MagicMock()
    cams2.capture_wrist.return_value = empty_pocket
    gk2 = MagicMock()
    arm2 = MagicMock()
    arm2.home_pose_deg = dict(home)
    arm2.read_arm_loads.return_value = {"shoulder_pan": 0, "shoulder_lift": 200, "elbow_flex": -150, "wrist_flex": 20}
    # Initial descend steps succeed, then probe step 1 guarded descent trips rock bottom
    guard_calls = {"n": 0}

    def _guard_side_effect(*_args, **kwargs):
        guard_calls["n"] += 1
        # Probe descent uses duration_s=0.45 while initial descend steps are shorter/different; trip once close_gripper already missed
        if arm2.close_gripper_until_contact.call_count >= 1:
            return ArmGuardResult(
                triggered=True,
                reason="load_delta",
                joint="shoulder_lift",
                load=20,
                baseline_load=200,
                load_delta=180,
                lag_ticks=12,
            )
        return ArmGuardResult(triggered=False, reason="ok")

    arm2.move_to_joints_guarded.side_effect = _guard_side_effect
    arm2.close_gripper_until_contact.return_value = GripResult(
        contact_detected=False, final_pct=0.0, peak_load=80, peak_current_ma=40.0
    )

    orch2 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=MagicMock(),
        cameras=cams2,
        arm=arm2,
        gatekeeper=gk2,
        verify_drops=False,
        mode="toy",
    )
    assert orch2._execute_plan(plan, frame=None, request_text="marshmallow from bowl") is False
    assert arm2.move_home.call_count == 1
    assert any("hit rock bottom" in str(c.args[0]).lower() for c in gk2.speak.call_args_list)
    executed_labels2 = [wp.label for call in arm2.execute_waypoints.call_args_list for wp in call.args[0]]
    assert "TRANSIT_OVER_CUP" not in executed_labels2
    assert "RELEASE_IN_CUP" not in executed_labels2


def test_per_pick_lens_cover_check_fails_fast_on_captured_frames(tmp_path) -> None:
    """Already-captured overhead/wrist frames fail fast before calling Gemini or descending."""
    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    kin = {
        "base_height_m": 0.115,
        "shoulder_offset_x_m": 0.030,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.095,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.32,
        "min_z_m": 0.008,
    }
    ws = {
        "pre_grasp_offset_m": 0.065,
        "item_pick_z_m": {"sugar_cube": 0.012, "marshmallow": 0.015, "rigid_object": 0.012},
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
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    clear_overhead = np.full((240, 320, 3), (25, 38, 22), dtype=np.uint8)
    clear_overhead[60:110, 80:130] = (240, 240, 240)
    clear_overhead[72:98, 92:118] = (15, 15, 15)
    dark_cover = np.full((240, 320, 3), 4, dtype=np.uint8)

    base_cfg = {
        "kinematics": kin,
        "workspace": ws,
        "brain": {"max_retries": 0},
        "cameras": {"lens_cover_check": {"enabled": True}},
    }

    # 1) Covered overhead frame during handle_request -> fails fast before calling Gemini
    cams1 = MagicMock()
    cams1.capture_overhead.return_value = dark_cover
    brain1 = MagicMock()
    gk1 = MagicMock()
    arm1 = MagicMock()
    arm1.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    orch1 = DrinkAssistantOrchestrator(
        cfg=base_cfg,
        calibration=cal,
        brain=brain1,
        cameras=cams1,
        arm=arm1,
        gatekeeper=gk1,
        verify_drops=False,
        mode="toy",
    )
    assert orch1.handle_request("marshmallow", pre_speak="Right away!") is False
    brain1.plan_task.assert_not_called()
    arm1.execute_waypoints.assert_not_called()
    assert any("overhead camera lens cover is still on" in str(c.args[0]).lower() for c in gk1.speak.call_args_list)

    # 2) Clear overhead, covered wrist at PRE_GRASP -> homes arm and fails fast before grip/descent
    sample_plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[200, 0],
                pick_box=[190, 0, 210, 20],
                grasp_p1=[200, 0],
                grasp_p2=[200, 15],
                estimated_height_mm=16,
                cup_point=[180, 120],
            )
        ],
    )
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = clear_overhead
    cams2.encode_jpeg.return_value = b"jpg"
    cams2.capture_wrist.return_value = dark_cover
    brain2 = MagicMock()
    brain2.plan_task.return_value = sample_plan
    gk2 = MagicMock()
    gk2.generate_item_joke.return_value = "Here we go!"
    arm2 = MagicMock()
    arm2.home_pose_deg = dict(arm1.home_pose_deg)
    orch2 = DrinkAssistantOrchestrator(
        cfg=base_cfg,
        calibration=cal,
        brain=brain2,
        cameras=cams2,
        arm=arm2,
        gatekeeper=gk2,
        verify_drops=False,
        mode="toy",
    )
    assert orch2.handle_request("marshmallow") is False
    brain2.plan_task.assert_called_once()
    arm2.move_home.assert_called_once_with()
    arm2.close_gripper_until_contact.assert_not_called()
    assert any("wrist camera lens cover is still on" in str(c.args[0]).lower() for c in gk2.speak.call_args_list)

    # 3) Covered overhead verify_frame after drop -> fails fast before verify_drop
    centered_wrist = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams3 = MagicMock()
    cams3.capture_overhead.side_effect = [clear_overhead, dark_cover]
    cams3.encode_jpeg.return_value = b"jpg"
    cams3.capture_wrist.return_value = centered_wrist
    brain3 = MagicMock()
    brain3.plan_task.return_value = sample_plan
    gk3 = MagicMock()
    gk3.generate_item_joke.return_value = "Here we go!"
    arm3 = MagicMock()
    arm3.home_pose_deg = dict(arm1.home_pose_deg)
    arm3.execute_waypoints.return_value = None
    orch3 = DrinkAssistantOrchestrator(
        cfg=base_cfg,
        calibration=cal,
        brain=brain3,
        cameras=cams3,
        arm=arm3,
        gatekeeper=gk3,
        verify_drops=True,
        mode="toy",
    )
    assert orch3.handle_request("marshmallow") is False
    brain3.verify_drop.assert_not_called()
    assert any("overhead camera lens cover is still on" in str(c.args[0]).lower() for c in gk3.speak.call_args_list)

    # 4) lens_cover_check.enabled=False disables per-pick abort even on dark frames
    disabled_cfg = {
        "kinematics": kin,
        "workspace": ws,
        "brain": {"max_retries": 0},
        "cameras": {"lens_cover_check": {"enabled": False}},
    }
    cams4 = MagicMock()
    cams4.capture_overhead.return_value = dark_cover
    cams4.encode_jpeg.return_value = b"jpg"
    brain4 = MagicMock()
    brain4.plan_task.return_value = PlanResponse(feasible=False, spoken_reply="No item.", actions=[])
    orch4 = DrinkAssistantOrchestrator(
        cfg=disabled_cfg,
        calibration=cal,
        brain=brain4,
        cameras=cams4,
        arm=MagicMock(home_pose_deg=dict(arm1.home_pose_deg)),
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    assert orch4.handle_request("marshmallow") is False
    brain4.plan_task.assert_called_once()
