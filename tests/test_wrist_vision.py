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
                item_type="marshmallow",
                pick_point=[370, 0],
                pick_box=[360, 0, 380, 20],
                grasp_p1=[370, 0],
                grasp_p2=[370, 20],
                estimated_height_mm=15,
                cup_point=[160, 120],
            )
        ],
    )
    assert orch._execute_plan(plan, frame=None, request_text="marshmallow") is True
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


def test_cocoa_pocket_check_adapts_threshold_only_in_low_light() -> None:
    """In dim frames (mean L < 60), shaded white treats pass; bright frames keep L>=62 guard."""
    from src.skills.wrist_vision import check_pocket_occupied

    cfg = _sample_wrist_cfg()
    cfg["wrist_servo"]["pocket_uv"] = [262, 315]
    cfg["wrist_servo"]["pocket_half_size_px"] = [28, 28]

    # 1) Bright-light guard: dark L~52 patch (sRGB 50) between jaws over bright mat stays EMPTY (min_fill_l stays 62)
    bright_frame = np.full((480, 640, 3), (170, 175, 170), dtype=np.uint8)
    cv2.rectangle(bright_frame, (236, 288), (259, 343), (15, 15, 15), -1)
    cv2.rectangle(bright_frame, (264, 288), (288, 343), (20, 20, 20), -1)
    cv2.rectangle(bright_frame, (254, 290), (270, 340), (50, 50, 52), -1)
    res_bright, _ = check_pocket_occupied(bright_frame, cfg, prefer_bright=True)
    assert res_bright.occupied is False

    # 2) Night/dim frame (sRGB 20 mat -> mean Lab L ~ 16 < 60): empty jaws still EMPTY
    dim_empty = np.full((480, 640, 3), (20, 22, 20), dtype=np.uint8)
    cv2.rectangle(dim_empty, (236, 288), (259, 343), (8, 8, 8), -1)
    cv2.rectangle(dim_empty, (264, 288), (288, 343), (10, 10, 10), -1)
    res_dim_empty, _ = check_pocket_occupied(dim_empty, cfg, prefer_bright=True)
    assert res_dim_empty.occupied is False

    # 3) Same dim frame with shaded marshmallow (sRGB 48 -> Lab L ~ 51 < 62) reports HOLD
    dim_held = dim_empty.copy()
    cv2.circle(dim_held, (262, 315), 20, (48, 48, 50), -1)
    res_dim_held, _ = check_pocket_occupied(dim_held, cfg, prefer_bright=True)
    assert res_dim_held.occupied is True
    assert res_dim_held.fill_ratio >= 0.45


def test_cocoa_pocket_check_rejects_daylight_empty_mat_gap_between_jaws() -> None:
    """In bright daylight, an empty jaw gap showing grey/reddish mat reports EMPTY even with a white mug beside the jaw."""
    from src.skills.wrist_vision import check_pocket_occupied

    cfg = _sample_wrist_cfg()
    cfg["wrist_servo"]["pocket_uv"] = [309, 356]
    cfg["wrist_servo"]["pocket_half_size_px"] = [26, 36]

    # Daylight dark-grey mat (BGR (67,79,62), Lab L~74) with an empty open gap revealing grey+reddish mat
    empty = np.full((480, 640, 3), (67, 79, 62), dtype=np.uint8)
    empty[355:440, 260:370] = (84, 69, 95)  # reddish-grey inner mat arc (L~83, chroma~16)
    cv2.rectangle(empty, (268, 318), (294, 396), (12, 12, 12), -1)  # fixed left TPU jaw
    cv2.rectangle(empty, (324, 318), (350, 396), (16, 16, 16), -1)  # right closed TPU jaw leaving ~30px empty gap
    # Simulate a bright white mug / marshmallow bowl occupying the left flank strip
    empty[:, :260] = (245, 245, 245)

    res_empty, _ = check_pocket_occupied(empty, cfg, prefer_bright=True)
    assert res_empty.occupied is False
    assert res_empty.fill_ratio < 0.20

    # Held white/shaded marshmallow filling the same jaw gap passes cleanly
    held = empty.copy()
    cv2.rectangle(held, (296, 326), (322, 392), (125, 125, 128), -1)
    res_held, _ = check_pocket_occupied(held, cfg, prefer_bright=True)
    assert res_held.occupied is True
    assert res_held.fill_ratio >= 0.60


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
    cams.capture_wrist.side_effect = [empty, empty, held_img, held_img, empty, held_img, empty, empty]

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

    # 5) 'wrist_only': ignores tactile contact in both directions and matches hardware.yaml
    ws["wrist_servo"]["grip_check_logic"] = "wrist_only"
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        held_wrist_1, _ = orch._check_pick_held(
            tactile_true, None, use_wrist_pocket=True, use_tactile=True, debug_dir=tmp_path
        )
    assert held_wrist_1 is False
    assert "mode=wrist_only" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO):
        held_wrist_2, _ = orch._check_pick_held(
            tactile_false, None, use_wrist_pocket=True, use_tactile=True, debug_dir=tmp_path
        )
    assert held_wrist_2 is True
    assert "mode=wrist_only" in caplog.text

    # 6) Non-marshmallow item types fall back to 'or' even when marshmallow base logic is 'wrist_only'
    caplog.clear()
    with caplog.at_level(logging.INFO):
        held_rigid, _ = orch._check_pick_held(
            tactile_true,
            None,
            use_wrist_pocket=True,
            use_tactile=True,
            debug_dir=tmp_path,
            item_type="rigid_object",
        )
    assert held_rigid is True
    assert "mode=or" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        held_sugar, _ = orch._check_pick_held(
            tactile_false,
            None,
            use_wrist_pocket=True,
            use_tactile=True,
            debug_dir=tmp_path,
            item_type="sugar_cube",
        )
    assert held_sugar is False
    assert "mode=or" in caplog.text

    # 7) Non-marshmallow 'none' skips post-lift abort (e.g. duck pinched below 2.2% with contact=False)
    ws["wrist_servo"]["non_marshmallow_grip_check_logic"] = "none"
    held_none, fill_none = orch._check_pick_held(
        tactile_false,
        None,
        use_wrist_pocket=False,
        use_tactile=True,
        debug_dir=tmp_path,
        item_type="rigid_object",
    )
    assert held_none is True and fill_none is None

    from src.config import load_hardware_config

    hw_cfg = load_hardware_config("config/hardware.yaml")
    hw_wrist = hw_cfg["workspace"]["wrist_servo"]
    assert hw_wrist["grip_check_logic"] == "wrist_only"
    assert hw_wrist["non_marshmallow_grip_check_logic"] == "none"
    assert hw_cfg["workspace"]["gripper_profiles"]["contact_detection"]["recheck_after_lift"] is False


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

    # 4) Dim night-time wrist scene: dark shadowed mat with a small bright marshmallow (~4% of ROI,
    #    above the 95th percentile so dynamic_range stays <= 35) must not falsely trigger dark_cap / too_dark
    from src.hardware.cameras import is_frame_blank_or_washed_out

    low_light_scene = rng.integers(7, 13, size=(240, 320, 3), dtype=np.uint8)
    low_light_scene[100:138, 140:178] = 60
    res_low_light = detect_lens_cover(low_light_scene, "wrist")
    assert res_low_light.mean_luma <= 20.0
    assert res_low_light.dynamic_range <= 35.0
    assert res_low_light.laplacian_var <= 15.0
    assert res_low_light.std_luma > 6.5
    assert res_low_light.covered is False
    assert res_low_light.reason == "ok"
    assert is_frame_blank_or_washed_out(low_light_scene) == (False, "ok")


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


def test_orchestrator_bowl_pick_runs_wrist_nudge_on_90_deg_and_keeps_pocket_check(tmp_path) -> None:
    """Top-down (-90 deg) bowl picks run fence-guarded PRE_GRASP wrist centering nudges and POCKET_CHECK."""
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
            "tip_below_center_m": 0.012,
            "min_bowl_pick_z_m": 0.006,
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
    off_center = _synth_wrist_frame(blob_uv=(328, 160), blob_bgr=(252, 252, 252))
    centered = _synth_wrist_frame(blob_uv=(320, 160), blob_bgr=(252, 252, 252))
    held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams = MagicMock()
    cams.capture_wrist.side_effect = [off_center, centered, held]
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
                bowl_rim_height_mm=50,
                item_center_z_mm=22,
            )
        ],
    )
    assert orch._execute_plan(plan, frame=None, request_text="marshmallow from bowl") is True
    # 2 PRE_GRASP wrist centering captures (1 nudge + confirm) + 1 POCKET_CHECK capture
    assert cams.capture_wrist.call_count == 3
    assert arm.move_to_joints.call_count == 1
    assert (tmp_path / "wrist_servo_debug.jpg").exists()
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
            "tip_below_center_m": 0.012,
            "min_bowl_pick_z_m": 0.006,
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

    # 1) First request: measures bowl via side view silently & saves debug image
    assert orch.handle_request("marshmallow from bowl") is True
    assert brain.measure_bowl.call_count == 1
    assert not any("measuring the" in str(c.args[0]).lower() for c in gk.speak.call_args_list)
    assert (tmp_path / "bowl_measure_debug.jpg").exists()

    # 2) Second request at same bowl spot: 1 overhead pic with cached bowl_context, NO re-measure
    assert orch.handle_request("another marshmallow from bowl") is True
    assert brain.measure_bowl.call_count == 1
    second_call_kwargs = brain.plan_task.call_args_list[1].kwargs
    assert "92 mm" in second_call_kwargs.get("bowl_context", "")
    assert "130 mm" in second_call_kwargs.get("bowl_context", "")
    assert "70 mm" not in second_call_kwargs.get("bowl_context", "")

    # 3) Third request after bowl moved > 4.5cm: triggers fresh side-view measurement
    assert orch.handle_request("marshmallow from moved bowl") is True
    assert brain.measure_bowl.call_count == 2


def test_bowl_pick_unguarded_descent_and_empty_lift_moves_to_next_pick(tmp_path) -> None:
    """Bowl picks use unguarded descent (never move_to_joints_guarded) and move directly to the next pick if LIFT_CLEAR confirms empty jaws."""
    from src.hardware.arm import GripResult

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
            "tip_below_center_m": 0.012,
            "min_bowl_pick_z_m": 0.006,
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
    a1 = PickDropAction(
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
    a2 = PickDropAction(
        item_type="marshmallow",
        pick_point=[55, 215],
        pick_box=[47, 207, 63, 223],
        grasp_p1=[55, 207],
        grasp_p2=[55, 223],
        estimated_height_mm=15,
        cup_point=[220, 140],
        cup_height_mm=78,
        bowl_box=[5, 145, 135, 275],
        bowl_rim_height_mm=85,
        item_center_z_mm=60,
    )
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }

    empty_pocket = _synth_wrist_frame(blob_uv=None)
    held_pocket = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    empty_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=80, peak_current_ma=25.0)
    soft_held_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=160, peak_current_ma=32.0)

    # Scenario 1: Multi-pick bowl plan [a1, a2]; a1 LIFT_CLEAR confirms empty jaws -> skips cup drop and moves straight to a2 -> drops 1!
    cams1 = MagicMock()
    cams1.capture_wrist.side_effect = [empty_pocket, held_pocket]
    arm1 = MagicMock()
    arm1.home_pose_deg = dict(home)
    arm1.execute_waypoints.side_effect = [
        None,            # a1 to_pre
        empty_grip,      # a1 pick_lift
        None,            # a1 POCKET_CHECK (moves clear of bowl & cup)
        None,            # a2 to_pre
        soft_held_grip,  # a2 pick_lift
        None,            # a2 POCKET_CHECK (wrist pocket confirms held!)
        None,            # a2 transit_home (RELEASE_IN_CUP -> RETURN_HOME)
    ]
    gk1 = MagicMock()
    gk1.generate_item_joke.return_value = "Sweet!"
    orch1 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=MagicMock(),
        cameras=cams1,
        arm=arm1,
        gatekeeper=gk1,
        verify_drops=False,
        mode="toy",
    )
    assert orch1._execute_plan(PlanResponse(feasible=True, spoken_reply="Done!", actions=[a1, a2]), frame=None, request_text="2 marshmallows from bowl") is True
    arm1.move_to_joints_guarded.assert_not_called()
    assert arm1.move_home.call_count == 0  # Stays above bowl at LIFT_CLEAR and moves directly to a2; returns home once after a2!
    assert orch1.last_request_marshmallow_drops == 1
    assert cams1.capture_wrist.call_count == 2
    executed_labels1 = [wp.label for call in arm1.execute_waypoints.call_args_list for wp in call.args[0]]
    assert executed_labels1.count("POCKET_CHECK") == 2
    assert executed_labels1.count("RETURN_HOME") == 1
    assert executed_labels1[-1] == "RETURN_HOME"
    assert not any("couldn't get a clean grip" in str(c.args[0]).lower() for c in gk1.speak.call_args_list)
    # Same miss recovery & depth policy as mat picks: a2 uses planned Z without bowl-only -5mm trim
    from src.skills.ik_controller import SO101Kinematics

    ik_check = SO101Kinematics(kin)
    grasp_wps = [
        wp
        for call in arm1.execute_waypoints.call_args_list
        for wp in call.args[0]
        if wp.label == "GRASP_MARSHMALLOW"
    ]
    assert len(grasp_wps) == 2
    z_a1 = ik_check.solve_fk(grasp_wps[0].joints_deg)[2]
    z_a2 = ik_check.solve_fk(grasp_wps[1].joints_deg)[2]
    assert z_a1 == pytest.approx(z_a2, abs=0.0015)

    # Scenario 2: Single bowl pick empty at LIFT_CLEAR with max_regrab_attempts=1 -> re-acquires next pick from overhead (never guards/probes same spot)
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
    cams2.encode_jpeg.return_value = b"jpg"
    cams2.capture_wrist.side_effect = [empty_pocket, held_pocket]
    arm2 = MagicMock()
    arm2.home_pose_deg = dict(home)
    arm2.execute_waypoints.side_effect = [
        None,            # initial to_pre
        empty_grip,      # initial pick_lift
        None,            # initial POCKET_CHECK
        None,            # next pick to_pre
        soft_held_grip,  # next pick pick_lift
        None,            # next pick POCKET_CHECK
        None,            # transit_home
    ]
    brain2 = MagicMock()
    brain2.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Got one!", actions=[a2])
    orch2 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=brain2,
        cameras=cams2,
        arm=arm2,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    assert orch2._execute_plan(PlanResponse(feasible=True, spoken_reply="Done!", actions=[a1]), frame=None, request_text="marshmallow from bowl") is True
    arm2.move_to_joints_guarded.assert_not_called()
    brain2.plan_task.assert_called_once()
    assert orch2.last_request_marshmallow_drops == 1

    # Scenario 3: All bowl picks empty -> no rock-bottom speech, returns home cleanly & returns False
    cams3 = MagicMock()
    cams3.capture_wrist.return_value = empty_pocket
    arm3 = MagicMock()
    arm3.home_pose_deg = dict(home)
    arm3.execute_waypoints.return_value = empty_grip
    ws_no_retry = {**ws, "wrist_servo": {**cfg_ws["wrist_servo"], "max_regrab_attempts": 0}}
    gk3 = MagicMock()
    orch3 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws_no_retry, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=MagicMock(),
        cameras=cams3,
        arm=arm3,
        gatekeeper=gk3,
        verify_drops=False,
        mode="toy",
    )
    assert orch3._execute_plan(PlanResponse(feasible=True, spoken_reply="Done!", actions=[a1, a2]), frame=None, request_text="marshmallows from bowl") is False
    arm3.move_to_joints_guarded.assert_not_called()
    assert arm3.move_home.call_count == 1
    assert not any("rock bottom" in str(c.args[0]).lower() for c in gk3.speak.call_args_list)
    assert any("couldn't get a clean grip" in str(c.args[0]).lower() for c in gk3.speak.call_args_list)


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


def test_bowl_pocket_check_pose_prefers_between_and_falls_back_to_opposite_side() -> None:
    """Bowl POCKET_CHECK moves off bowl & cup: between them when space allows, else opposite side of bowl."""
    from src.skills.ik_controller import SO101Kinematics, solve_bowl_pocket_check_waypoints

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
    ik = SO101Kinematics(kin)
    ws = {
        "bowl_picking": {
            "fence_enabled": True,
            "pocket_check_clear_margin_m": 0.030,
            "rim_transit_clearance_m": 0.035,
        },
        "cup_fencing": {
            "enabled": True,
            "cup_margin_xy_m": 0.012,
            "cup_margin_z_m": 0.015,
        },
    }

    # 1) Plenty of space between bowl (0.14, 0.12) and cup (0.17, -0.10) -> POCKET_CHECK sits between them
    bowl1 = (0.14, 0.12)
    cup1 = (0.17, -0.10)
    from_q1 = ik.solve_ik(bowl1[0], bowl1[1], 0.115, gripper_pct=15.0, pitch_deg=-85.0)
    wps1 = solve_bowl_pocket_check_waypoints(
        ik,
        bowl_xy=bowl1,
        bowl_radius_m=0.065,
        cup_xy=cup1,
        cup_radius_m=0.050,
        z_check_m=0.115,
        gripper_pct=15.0,
        from_joints_deg=from_q1,
        workspace_cfg=ws,
        bowl_rim_z_m=0.080,
        cup_rim_z_m=0.078,
    )
    assert wps1 is not None
    chk1 = next(w for w in wps1 if w.label == "POCKET_CHECK")
    assert chk1.joints_deg["gripper"] == pytest.approx(15.0, abs=1e-6)
    x1, y1, _ = ik.solve_fk(chk1.joints_deg)
    assert math.hypot(x1 - bowl1[0], y1 - bowl1[1]) >= 0.065 + 0.030 - 1e-4
    assert math.hypot(x1 - cup1[0], y1 - cup1[1]) >= 0.050 + 0.030 - 1e-4
    # Projection onto bowl -> cup segment is strictly between bowl and cup (0 < dot < dist^2)
    vec_bc1 = (cup1[0] - bowl1[0], cup1[1] - bowl1[1])
    dot1 = (x1 - bowl1[0]) * vec_bc1[0] + (y1 - bowl1[1]) * vec_bc1[1]
    assert 0.0 < dot1 < (vec_bc1[0] ** 2 + vec_bc1[1] ** 2)

    # 2) Not enough space between bowl (0.19, 0.05) and cup (0.19, -0.09) -> moves to opposite side of bowl
    bowl2 = (0.19, 0.05)
    cup2 = (0.19, -0.09)
    from_q2 = ik.solve_ik(bowl2[0], bowl2[1], 0.115, gripper_pct=12.0, pitch_deg=-85.0)
    wps2 = solve_bowl_pocket_check_waypoints(
        ik,
        bowl_xy=bowl2,
        bowl_radius_m=0.065,
        cup_xy=cup2,
        cup_radius_m=0.050,
        z_check_m=0.115,
        gripper_pct=12.0,
        from_joints_deg=from_q2,
        workspace_cfg=ws,
        bowl_rim_z_m=0.080,
        cup_rim_z_m=0.078,
    )
    assert wps2 is not None
    chk2 = next(w for w in wps2 if w.label == "POCKET_CHECK")
    assert chk2.joints_deg["gripper"] == pytest.approx(12.0, abs=1e-6)
    x2, y2, _ = ik.solve_fk(chk2.joints_deg)
    assert math.hypot(x2 - bowl2[0], y2 - bowl2[1]) >= 0.065 + 0.020 - 1e-4
    assert math.hypot(x2 - cup2[0], y2 - cup2[1]) >= 0.050 + 0.020 - 1e-4
    # On the opposite (+y) side of bowl away from cup (-y)
    vec_bc2 = (cup2[0] - bowl2[0], cup2[1] - bowl2[1])
    dot2 = (x2 - bowl2[0]) * vec_bc2[0] + (y2 - bowl2[1]) * vec_bc2[1]
    assert dot2 < 0.0


def test_cup_side_measure_caches_detects_swap_and_combines_with_bowl(tmp_path) -> None:
    """New, moved, or visually swapped cups trigger a 1-time CUP_INSPECT photo, combining with BOWL_INSPECT in one trip."""
    from src.brain.gemini_hydrogen import (
        BowlMeasureResponse,
        CupMeasureResponse,
        PickDropAction,
        PlanResponse,
    )
    from src.hardware.arm import GripResult
    from src.main import DrinkAssistantOrchestrator
    from src.skills.calibration import MatCalibration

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
        "item_point_z_m": {"marshmallow": 0.012},
        "use_estimated_cup_height": True,
        "cup_side_measure_enabled": True,
        "cup_remeasure_distance_m": 0.045,
        "cup_visual_change_threshold": 0.35,
        "cup_inspect_min_height_m": 0.145,
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "cup_drop_clearance_m": 0.014,
        "cup_transit_clearance_m": 0.035,
        "gripper_profiles": {
            "open_pct": 75.0,
            "max_jaw_width_m": 0.1416,
            "min_jaw_width_m": 0.0007,
            "open_clearance_m": 0.024,
            "squeeze_margin_m": 0.016,
            "use_width_estimate": True,
            "enforce_max_width": True,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 0.0, "squeeze_margin_m": 0.016},
            "rigid_object": {"close_pct": 18.0},
            "contact_detection": {
                "enabled": True,
                "item_types": ["marshmallow"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 240, "load_delta": 45},
            },
        },
        "toy_mode": {
            "open_pct": 90.0,
            "use_estimated_height": True,
            "use_wrist_roll": True,
            "wrist_zero_pinch_axis": "y",
            "wrist_roll_window_deg": [-40.0, 140.0],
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
        "cup_fencing": {
            "enabled": True,
            "default_cup_radius_m": 0.050,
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
            "side_measure_enabled": True,
            "remeasure_distance_m": 0.045,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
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
            "open_jaw_width_m": 0.030,
            "gripper_closed_radius_m": 0.014,
            "gripper_open_radius_m": 0.018,
        },
        "wrist_servo": {
            "enabled": False,
            "verify_pocket": False,
            "debug_dir": str(tmp_path),
            "pinch_uv": [320, 160],
            "pocket_uv": [320, 320],
            "pocket_half_size_px": [28, 28],
            "roi_radius_px": [110, 95],
            "mm_per_px": 0.28,
            "u_axis_to_grip": [0.0, -1.0],
            "v_axis_to_grip": [-1.0, 0.0],
        },
    }
    cal = MatCalibration(
        homography=np.diag([0.001, -0.001, 1.0]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )

    def _make_mat_frame(cup_box_yx: list[int], mug_bgr: tuple[int, int, int], *, marshmallow_inside: bool = False) -> np.ndarray:
        img = np.full((1000, 1000, 3), 40, dtype=np.uint8)
        y0, x0, y1, x1 = cup_box_yx
        cv2.rectangle(img, (x0, y0), (x1, y1), mug_bgr, -1)
        # Inner dark mug opening
        cv2.circle(img, ((x0 + x1) // 2, (y0 + y1) // 2), 20, (20, 20, 20), -1)
        if marshmallow_inside:
            cv2.circle(img, ((x0 + x1) // 2, (y0 + y1) // 2), 10, (250, 250, 250), -1)
        return img

    cup_box_a = [60, 100, 150, 190]   # cup at x~0.145, y~-0.105
    cup_box_b = [200, 100, 290, 190]  # moved cup > 4.5cm away (x~0.145, y~-0.245)

    frame_blue = _make_mat_frame(cup_box_a, (190, 90, 20), marshmallow_inside=False)
    frame_blue_filled = _make_mat_frame(cup_box_a, (190, 90, 20), marshmallow_inside=True)
    frame_red_swap = _make_mat_frame(cup_box_a, (20, 35, 220), marshmallow_inside=False)
    frame_moved = _make_mat_frame(cup_box_b, (20, 35, 220), marshmallow_inside=False)

    act_a = PickDropAction(
        item_type="marshmallow",
        pick_point=[10, 220],
        pick_box=[2, 212, 18, 228],
        grasp_p1=[10, 212],
        grasp_p2=[10, 228],
        estimated_height_mm=15,
        cup_point=[105, 145],
        cup_box=cup_box_a,
        cup_height_mm=78,
    )
    act_b = act_a.model_copy(update={"cup_point": [245, 145], "cup_box": cup_box_b})

    cams = MagicMock()
    cams.capture_overhead.side_effect = [frame_blue, frame_blue_filled, frame_red_swap, frame_moved]
    cams.encode_jpeg.return_value = b"jpg"
    cams.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)

    brain = MagicMock()
    brain.plan_task.side_effect = [
        PlanResponse(feasible=True, spoken_reply="Done!", actions=[act_a]),
        PlanResponse(feasible=True, spoken_reply="Done!", actions=[act_a]),
        PlanResponse(feasible=True, spoken_reply="Done!", actions=[act_a]),
        PlanResponse(feasible=True, spoken_reply="Done!", actions=[act_b]),
    ]
    brain.measure_cup.side_effect = [
        CupMeasureResponse(cup_height_mm=115, cup_diameter_mm=70, reason="tall blue mug"),
        CupMeasureResponse(cup_height_mm=85, cup_diameter_mm=110, reason="wider red mug"),
        CupMeasureResponse(cup_height_mm=85, cup_diameter_mm=110, reason="moved red mug"),
    ]
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    arm = MagicMock(home_pose_deg=home)
    arm.execute_waypoints.return_value = held_grip
    gk = MagicMock()
    gk.generate_item_joke.return_value = "Toasty!"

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

    # 1) First pick -> measures new cup once silently & saves cup_measure_debug.jpg
    assert orch.handle_request("put a marshmallow in the cup") is True
    assert brain.measure_cup.call_count == 1
    assert orch._measured_cup is not None and orch._measured_cup.height_mm == 115
    assert orch._measured_cup.radius_m > 0.040  # Preserves handle-safe parallax radius (~41.9mm) from cup_box, not shrunk by 70mm rim (35mm)
    assert (tmp_path / "cup_measure_debug.jpg").exists()
    assert not any("measuring the" in str(c.args[0]).lower() for c in gk.speak.call_args_list)
    cup_inspect_wps = [
        wp for call in arm.execute_waypoints.call_args_list for wp in call.args[0] if wp.label == "CUP_INSPECT"
    ]
    assert len(cup_inspect_wps) == 1

    # 2) Same cup with marshmallow inside cup opening -> inner ring ignored -> cache hit (no re-measure), passes cup_context
    assert orch.handle_request("another marshmallow") is True
    assert brain.measure_cup.call_count == 1
    second_kwargs = brain.plan_task.call_args_list[1].kwargs
    assert "115 mm" in second_kwargs.get("cup_context", "")

    # 3) Swapped red mug in same cup_box -> outer-ring histogram detects swap -> re-measures!
    assert orch.handle_request("another marshmallow") is True
    assert brain.measure_cup.call_count == 2
    assert orch._measured_cup.height_mm == 85
    assert orch._measured_cup.radius_m == pytest.approx(0.055, abs=0.002)  # Expanded to 110mm diameter/2!

    # 4) Moved cup > 4.5cm -> re-measures!
    assert orch.handle_request("another marshmallow") is True
    assert brain.measure_cup.call_count == 3

    # 5) Fresh orchestrator with BOTH new cup AND new bowl -> single trip, silent measurement!
    cal2 = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    # In cal2: x = 0.35 - 0.001*v, y = 0.25 - 0.001*u -> bowl at (0.14, 0.12): v=210, u=130; cup at (0.14, -0.11): v=210, u=360
    cup_box_2 = [165, 315, 255, 405]
    bowl_box_2 = [160, 80, 260, 180]
    bowl_act2 = PickDropAction(
        item_type="marshmallow",
        pick_point=[210, 130],
        pick_box=[202, 122, 218, 138],
        grasp_p1=[210, 122],
        grasp_p2=[210, 138],
        estimated_height_mm=15,
        cup_point=[210, 360],
        cup_box=cup_box_2,
        cup_height_mm=78,
        bowl_box=bowl_box_2,
        bowl_rim_height_mm=80,
        item_center_z_mm=20,
    )
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = _make_mat_frame(cup_box_2, (190, 90, 20))
    cams2.encode_jpeg.return_value = b"jpg"
    cams2.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)
    brain2 = MagicMock()
    brain2.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Done!", actions=[bowl_act2])
    brain2.measure_cup.return_value = CupMeasureResponse(cup_height_mm=102, cup_diameter_mm=82, reason="mug")
    brain2.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=54, bowl_diameter_mm=150, item_center_z_mm=18, fill_level="low", reason="bowl"
    )
    arm2 = MagicMock(home_pose_deg=home)
    arm2.execute_waypoints.return_value = held_grip
    gk2 = MagicMock()
    gk2.generate_item_joke.return_value = "Sweet!"
    orch2 = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal2,
        brain=brain2,
        cameras=cams2,
        arm=arm2,
        gatekeeper=gk2,
        verify_drops=False,
        mode="toy",
    )
    assert orch2.handle_request("marshmallow from bowl") is True
    assert brain2.measure_cup.call_count == 1
    assert brain2.measure_bowl.call_count == 1
    assert arm2.move_home.call_count == 0  # Single trip CUP_INSPECT -> BOWL_INSPECT straight into Action 1 (no home fold)!
    assert not any("measuring the" in str(c.args[0]).lower() for c in gk2.speak.call_args_list)
    executed_labels_2 = [wp.label for call in arm2.execute_waypoints.call_args_list for wp in call.args[0]]
    assert "CUP_INSPECT" in executed_labels_2 and "BOWL_INSPECT" in executed_labels_2
    assert executed_labels_2[-1] == "RETURN_HOME"


def test_capture_spec_retries_blank_and_overexposed_frames_and_returns_good_frame(monkeypatch) -> None:
    import cv2

    from src.hardware.cameras import CameraSpec, DualCameraRig, is_frame_blank_or_washed_out

    dark = np.full((120, 160, 3), 5, dtype=np.uint8)
    white = np.full((120, 160, 3), 252, dtype=np.uint8)
    flat = np.full((120, 160, 3), 120, dtype=np.uint8)
    good = np.full((120, 160, 3), (25, 38, 22), dtype=np.uint8)
    good[25:85, 35:125] = (235, 235, 235)

    assert is_frame_blank_or_washed_out(dark) == (True, "too_dark")
    assert is_frame_blank_or_washed_out(white) == (True, "overexposed")
    assert is_frame_blank_or_washed_out(flat) == (True, "flat_blank")
    assert is_frame_blank_or_washed_out(good) == (False, "ok")

    spec = CameraSpec(name="overhead", device="/dev/video0", width=160, height=120, fps=30, warmup_frames=2)

    class _FakeCap:
        def __init__(self, frames: list[np.ndarray]) -> None:
            self._frames = list(frames)
            self._idx = 0

        def isOpened(self) -> bool:
            return True

        def set(self, *_args: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            idx = min(self._idx, len(self._frames) - 1)
            self._idx += 1
            return True, self._frames[idx].copy()

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *_a, **_kw: _FakeCap([dark, white, good]))
    captured = DualCameraRig._capture_spec(spec)
    assert not is_frame_blank_or_washed_out(captured)[0]

    # When every frame stays dark (e.g. physical lens cap on), _capture_spec still returns it after timeout
    t_now = [0.0]

    def _fake_monotonic() -> float:
        t_now[0] += 0.6
        return t_now[0]

    monkeypatch.setattr("src.hardware.cameras.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("src.hardware.cameras.time.sleep", lambda _s: None)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_a, **_kw: _FakeCap([dark]))
    cap_dark = DualCameraRig._capture_spec(spec)
    assert is_frame_blank_or_washed_out(cap_dark) == (True, "too_dark")


def test_handle_request_saves_debug_overlay_on_infeasible_plan(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from src.brain.gemini_hydrogen import PlanResponse
    from src.main import DrinkAssistantOrchestrator
    from src.skills.calibration import MatCalibration

    saved: list[np.ndarray] = []
    monkeypatch.setattr("src.main.save_debug_overlay", lambda img, path="data/last_plan_debug.png": saved.append(img.copy()))

    raw_frame = np.full((240, 320, 3), (30, 40, 28), dtype=np.uint8)
    raw_frame[60:140, 100:220] = (230, 230, 230)

    cams = MagicMock()
    cams.capture_overhead.return_value = raw_frame
    cams.encode_jpeg.return_value = b"jpg"
    brain = MagicMock()
    brain.plan_task.return_value = PlanResponse(
        feasible=False, spoken_reply="No cup visible.", actions=[]
    )
    gk = MagicMock()
    arm = MagicMock(home_pose_deg={j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")})

    cal = MatCalibration(
        homography=np.eye(3, dtype=float),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=320,
        image_height=240,
        reprojection_error_m=0.0,
    )
    kin = {
        "base_height_m": 0.11,
        "shoulder_offset_x_m": 0.03,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.165,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    ws = {
        "item_pick_z_m": {"marshmallow": 0.001},
        "gripper_profiles": {"open_pct": 75.0, "marshmallow": {"close_pct": 0.0}},
        "wrist_servo": {"enabled": False},
    }
    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}, "cameras": {"lens_cover_check": {"enabled": False}}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk,
        verify_drops=False,
        mode="toy",
    )

    assert orch.handle_request("put a marshmallow in the cup") is False
    assert len(saved) == 1
    assert saved[0].shape == raw_frame.shape


def test_measure_cup_and_bowl_overlaps_gemini_calls_with_arm_motion(tmp_path) -> None:
    import threading
    from unittest.mock import MagicMock

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction, PlanResponse
    from src.hardware.arm import GripResult
    from src.main import DrinkAssistantOrchestrator
    from src.skills.calibration import MatCalibration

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
        "item_point_z_m": {"marshmallow": 0.012},
        "use_estimated_cup_height": True,
        "cup_side_measure_enabled": True,
        "cup_remeasure_distance_m": 0.045,
        "cup_visual_change_threshold": 0.35,
        "cup_inspect_min_height_m": 0.145,
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "cup_drop_clearance_m": 0.014,
        "cup_transit_clearance_m": 0.035,
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 10.0},
            "contact_detection": {"enabled": False},
        },
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.020,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "wrist_servo": {"enabled": False, "debug_dir": str(tmp_path)},
        "cup_fencing": {
            "enabled": True,
            "default_cup_radius_m": 0.050,
            "cup_margin_xy_m": 0.012,
            "cup_margin_z_m": 0.015,
            "drop_rim_clearance_m": 0.005,
            "cam_rim_clearance_m": 0.015,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "side_measure_enabled": True,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
            "wall_thickness_m": 0.004,
            "bowl_margin_xy_m": 0.002,
            "bowl_margin_z_m": 0.004,
            "rim_clearance_m": 0.003,
            "cam_rim_clearance_m": 0.006,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "min_pitch_deg": -55.0,
        },
    }
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    cup_box = [165, 315, 255, 405]
    bowl_box = [160, 80, 260, 180]
    bowl_act = PickDropAction(
        item_type="marshmallow",
        pick_point=[210, 130],
        pick_box=[202, 122, 218, 138],
        grasp_p1=[210, 122],
        grasp_p2=[210, 138],
        estimated_height_mm=15,
        cup_point=[210, 360],
        cup_box=cup_box,
        cup_height_mm=78,
        bowl_box=bowl_box,
        bowl_rim_height_mm=80,
        item_center_z_mm=20,
    )

    overhead = np.full((1000, 1000, 3), 40, dtype=np.uint8)
    cv2.rectangle(overhead, (315, 165), (405, 255), (190, 90, 20), -1)
    wrist_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    wrist_img[80:200, 100:260] = (230, 230, 230)

    cams = MagicMock()
    cams.capture_overhead.return_value = overhead
    cams.capture_wrist.return_value = wrist_img
    cams.encode_jpeg.return_value = b"jpg"

    events: list[str] = []
    ev_lock = threading.Lock()
    cup_started = threading.Event()
    bowl_started = threading.Event()
    both_concurrent = threading.Event()

    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    arm = MagicMock(home_pose_deg=home)

    def _exec_wps(wps, **_kw):
        labels = [w.label for w in wps]
        if "BOWL_INSPECT" in labels:
            assert cup_started.wait(timeout=2.0), "measure_cup did not start before BOWL_INSPECT motion"
            with ev_lock:
                events.append("bowl_inspect_motion")
        elif "CUP_INSPECT" in labels:
            with ev_lock:
                events.append("cup_inspect_motion")
        return GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)

    def _move_home():
        with ev_lock:
            events.append("move_home")

    def _measure_cup(*_a, **_kw):
        cup_started.set()
        with ev_lock:
            events.append("measure_cup_start")
        if bowl_started.wait(timeout=2.0):
            both_concurrent.set()
        with ev_lock:
            events.append("measure_cup_end")
        return CupMeasureResponse(cup_height_mm=104, cup_diameter_mm=84, reason="overlap test mug")

    def _measure_bowl(*_a, **_kw):
        bowl_started.set()
        with ev_lock:
            events.append("measure_bowl_start")
        assert cup_started.wait(timeout=2.0)
        both_concurrent.set()
        with ev_lock:
            events.append("measure_bowl_end")
        return BowlMeasureResponse(
            bowl_rim_height_mm=56, bowl_diameter_mm=148, item_center_z_mm=19, fill_level="low", reason="overlap test bowl"
        )

    arm.execute_waypoints.side_effect = _exec_wps
    arm.move_home.side_effect = _move_home
    brain = MagicMock()
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Done!", actions=[bowl_act])
    brain.measure_cup.side_effect = _measure_cup
    brain.measure_bowl.side_effect = _measure_bowl

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}, "cameras": {"lens_cover_check": {"enabled": False}}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    assert orch.handle_request("put marshmallow in cup") is True
    assert both_concurrent.is_set()
    assert events.index("measure_cup_start") < events.index("bowl_inspect_motion")
    assert orch._measured_cup is not None and orch._measured_cup.height_mm == 104
    assert orch._measured_bowl is not None and orch._measured_bowl.rim_height_mm == 56


def test_dual_camera_rig_persistent_handles_reuse_flush_reopen_and_close(monkeypatch) -> None:
    import cv2

    from src.hardware.cameras import DualCameraRig

    good1 = np.full((120, 160, 3), (25, 38, 22), dtype=np.uint8)
    good1[25:85, 35:125] = (230, 230, 230)
    good2 = good1.copy()
    good2[25:40, 35:50] = (180, 180, 180)
    good3 = good1.copy()
    good3[25:40, 35:50] = (120, 120, 120)

    t_now = [100.0]

    def _fake_monotonic() -> float:
        return t_now[0]

    monkeypatch.setattr("src.hardware.cameras.time.monotonic", _fake_monotonic)

    created_caps: list[object] = []

    class _FakeCap:
        def __init__(self, frames: list[np.ndarray], *, fail_warm_grab: bool = False) -> None:
            self._frames = list(frames)
            self._idx = 0
            self.opened = True
            self.release_calls = 0
            self.grab_calls = 0
            self.retrieve_calls = 0
            self._fail_warm_grab = fail_warm_grab

        def isOpened(self) -> bool:
            return self.opened

        def set(self, *_args: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            idx = min(self._idx, len(self._frames) - 1)
            self._idx += 1
            t_now[0] += 0.035
            return True, self._frames[idx].copy()

        def grab(self) -> bool:
            self.grab_calls += 1
            if self._fail_warm_grab:
                return False
            # 1st grab drains a fast buffered frame (0.001s), 2nd grab blocks waiting for fresh exposure (0.040s)
            t_now[0] += 0.001 if self.grab_calls == 1 else 0.040
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            self.retrieve_calls += 1
            idx = min(self._idx, len(self._frames) - 1)
            self._idx += 1
            return True, self._frames[idx].copy()

        def release(self) -> None:
            self.opened = False
            self.release_calls += 1

    # Cap #1 fails on warm grab during 3rd capture -> triggers automatic reopen (Cap #2)
    cap_specs = [
        lambda: _FakeCap([good1, good1, good2], fail_warm_grab=False),
        lambda: _FakeCap([good3, good3], fail_warm_grab=False),
    ]

    def _open_cap(*_a, **_kw):
        cap = cap_specs.pop(0)()
        created_caps.append(cap)
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", _open_cap)

    cams_cfg = {
        "persistent": True,
        "overhead": {"device": "/dev/video0", "width": 160, "height": 120, "fps": 30, "warmup_frames": 2, "flush_frames": 4},
        "wrist": {"device": "/dev/video2", "width": 160, "height": 120, "fps": 30, "warmup_frames": 2, "flush_frames": 4},
    }
    with DualCameraRig(cams_cfg) as rig:
        f1 = rig.capture_overhead()
        f2 = rig.capture_overhead()
        assert len(created_caps) == 1  # Reused open handle on 2nd capture!
        assert created_caps[0].grab_calls == 2
        assert created_caps[0].retrieve_calls == 1
        assert not np.array_equal(f1, f2)

        # Simulate stale/disconnected handle on 3rd capture -> closes and reopens cleanly
        created_caps[0]._fail_warm_grab = True
        f3 = rig.capture_overhead()
        assert len(created_caps) == 2
        assert created_caps[0].release_calls == 1
        assert np.array_equal(f3, good3)

    assert created_caps[1].release_calls == 1


def test_marshmallow_skips_post_lift_torque_recheck_when_verify_pocket_enabled(monkeypatch) -> None:
    """Speedup #5: marshmallows with visual pocket verify skip redundant LIFT_CLEAR torque recheck."""
    from src.hardware.arm import GripResult, SafeSO101Arm
    from src.main import DrinkAssistantOrchestrator
    from src.skills.ik_controller import Waypoint

    contact_cfg = {
        "enabled": True,
        "item_types": ["rigid_object", "sugar_cube"],
        "load_threshold": 350,
        "load_delta": 90,
        "torque_limit": 650,
        "toy_soft_profile": {"enabled": True, "load_threshold": 298, "load_delta": 30, "torque_limit": 550},
    }
    orch = DrinkAssistantOrchestrator(
        cfg={
            "kinematics": {
                "base_height_m": 0.115,
                "shoulder_offset_x_m": 0.030,
                "upper_arm_m": 0.116,
                "forearm_m": 0.135,
                "wrist_to_tip_m": 0.095,
                "workspace_radius_min_m": 0.12,
                "workspace_radius_max_m": 0.32,
                "min_z_m": 0.008,
            },
            "workspace": {"wrist_servo": {"enabled": True, "verify_pocket": True}},
            "brain": {},
        },
        calibration=MagicMock(),
        brain=MagicMock(),
        cameras=MagicMock(),
        arm=MagicMock(),
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )

    m_pocket_on = orch._resolve_exec_contact_cfg(contact_cfg, "marshmallow", use_wrist_pocket=True)
    assert m_pocket_on is not None and m_pocket_on["recheck_after_lift"] is False

    m_pocket_off = orch._resolve_exec_contact_cfg(contact_cfg, "marshmallow", use_wrist_pocket=False)
    assert m_pocket_off is not None and "recheck_after_lift" not in m_pocket_off

    rigid_pocket_on = orch._resolve_exec_contact_cfg(contact_cfg, "rigid_object", use_wrist_pocket=True)
    assert rigid_pocket_on is not None and "recheck_after_lift" not in rigid_pocket_on

    explicit_cfg = {**contact_cfg, "recheck_after_lift": True}
    m_explicit = orch._resolve_exec_contact_cfg(explicit_cfg, "marshmallow", use_wrist_pocket=True)
    assert m_explicit is not None and m_explicit["recheck_after_lift"] is True

    # End-to-end SafeSO101Arm.execute_waypoints honors recheck_after_lift=False vs True
    arm = SafeSO101Arm(
        {
            "port": "/dev/null",
            "id": "dry",
            "control_hz": 30,
            "move_duration_s": 0.1,
            "home_pose_deg": {
                "shoulder_pan": 0.0,
                "shoulder_lift": -90.0,
                "elbow_flex": 180.0,
                "wrist_flex": -90.0,
                "wrist_roll": 0.0,
                "gripper": 20.0,
            },
            "joint_limits_deg": {
                "shoulder_pan": [-110.0, 110.0],
                "shoulder_lift": [-95.0, 95.0],
                "elbow_flex": [-100.0, 181.0],
                "wrist_flex": [-100.0, 110.0],
                "wrist_roll": [-150.0, 150.0],
                "gripper": [0.0, 100.0],
            },
        },
        dry_run=True,
    )
    pose = dict(arm.home_pose_deg)
    wps = [
        Waypoint("GRASP_MARSHMALLOW", pose, duration_s=0.1),
        Waypoint("LIFT_CLEAR", pose, duration_s=0.1),
    ]
    held = GripResult(contact_detected=True, final_pct=12.0, peak_load=305, peak_current_ma=60.0)
    monkeypatch.setattr(arm, "close_gripper_until_contact", lambda **_kw: held)
    recheck_calls = {"n": 0}

    def _spy_hold(**_kw):
        recheck_calls["n"] += 1
        return held

    monkeypatch.setattr(arm, "verify_gripper_hold", _spy_hold)
    arm.execute_waypoints(wps, contact_cfg=m_pocket_on)
    assert recheck_calls["n"] == 0
    arm.execute_waypoints(wps, contact_cfg=m_explicit)
    assert recheck_calls["n"] == 1


def test_measure_announcement_speaks_concurrently_with_inspect_motion(tmp_path) -> None:
    """Default cup/bowl inspection runs silently, while explicit announce=True speaks concurrently with CUP_INSPECT."""
    import threading
    from unittest.mock import MagicMock

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction, PlanResponse
    from src.hardware.arm import GripResult
    from src.main import DrinkAssistantOrchestrator
    from src.skills.calibration import MatCalibration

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
        "item_pick_z_m": {"marshmallow": 0.003},
        "item_point_z_m": {"marshmallow": 0.012},
        "use_estimated_cup_height": True,
        "cup_side_measure_enabled": True,
        "cup_inspect_min_height_m": 0.145,
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 10.0},
            "contact_detection": {"enabled": False},
        },
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.010,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
        },
        "wrist_servo": {"enabled": False, "debug_dir": str(tmp_path)},
        "cup_fencing": {
            "enabled": True,
            "default_cup_radius_m": 0.050,
            "cup_margin_xy_m": 0.012,
            "cup_margin_z_m": 0.015,
            "drop_rim_clearance_m": 0.005,
            "cam_rim_clearance_m": 0.015,
        },
        "bowl_picking": {
            "fence_enabled": True,
            "side_measure_enabled": True,
            "default_bowl_rim_z_m": 0.080,
            "default_bowl_radius_m": 0.065,
            "wall_thickness_m": 0.004,
            "bowl_margin_xy_m": 0.002,
            "bowl_margin_z_m": 0.004,
            "rim_clearance_m": 0.003,
            "cam_rim_clearance_m": 0.006,
            "rim_hover_clearance_m": 0.025,
            "rim_transit_clearance_m": 0.035,
            "min_pitch_deg": -55.0,
        },
    }
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    bowl_act = PickDropAction(
        item_type="marshmallow",
        pick_point=[210, 130],
        pick_box=[202, 122, 218, 138],
        grasp_p1=[210, 122],
        grasp_p2=[210, 138],
        estimated_height_mm=15,
        cup_point=[210, 360],
        cup_box=[165, 315, 255, 405],
        cup_height_mm=78,
        bowl_box=[160, 80, 260, 180],
        bowl_rim_height_mm=80,
        item_center_z_mm=20,
    )

    overhead = np.full((1000, 1000, 3), 40, dtype=np.uint8)
    cv2.rectangle(overhead, (315, 165), (405, 255), (190, 90, 20), -1)
    wrist_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    wrist_img[80:200, 100:260] = (230, 230, 230)

    cams = MagicMock()
    cams.capture_overhead.return_value = overhead
    cams.capture_wrist.return_value = wrist_img
    cams.encode_jpeg.return_value = b"jpg"

    spoken: list[str] = []
    speak_started = threading.Event()
    cup_inspect_started = threading.Event()
    speak_finished = threading.Event()
    gk = MagicMock()

    def _speak(msg: str) -> None:
        spoken.append(msg)
        if "measuring the cup and bowl" in msg.lower():
            speak_started.set()
            assert cup_inspect_started.wait(timeout=2.0), "CUP_INSPECT did not start while TTS spoke"
            speak_finished.set()

    gk.speak.side_effect = _speak
    gk.generate_item_joke.return_value = "Toasty!"

    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.0,
        "gripper": 20.0,
    }
    arm = MagicMock(home_pose_deg=home)

    def _exec_wps(wps, **_kw):
        if any(w.label == "CUP_INSPECT" for w in wps):
            cup_inspect_started.set()
        return GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)

    arm.execute_waypoints.side_effect = _exec_wps
    brain = MagicMock()
    plan_resp = PlanResponse(feasible=True, spoken_reply="Done!", actions=[bowl_act])
    brain.plan_task.return_value = plan_resp
    brain.measure_cup.return_value = CupMeasureResponse(cup_height_mm=102, cup_diameter_mm=82, reason="mug")
    brain.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=56, bowl_diameter_mm=148, item_center_z_mm=19, fill_level="low", reason="bowl"
    )

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": kin, "workspace": ws, "brain": {"max_retries": 0}, "cameras": {"lens_cover_check": {"enabled": False}}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk,
        verify_drops=False,
        mode="toy",
    )
    assert orch.handle_request("put marshmallow in cup") is True
    assert brain.measure_cup.call_count == 1
    assert brain.measure_bowl.call_count == 1
    assert not any("measuring the" in msg.lower() for msg in spoken)

    # Explicit announce=True still speaks concurrently with CUP_INSPECT if requested
    orch._measured_cup = None
    orch._measured_bowl = None
    cup_inspect_started.clear()
    assert orch._maybe_measure_cup_and_bowl(plan_resp, overhead, announce=True) is True
    assert speak_started.is_set()
    assert cup_inspect_started.is_set()
    assert speak_finished.is_set()


def test_bowl_inspect_skips_home_fold_and_recovers_home_when_plan_blocked(tmp_path) -> None:
    """Speedup #6: hold at BOWL_INSPECT straight into Action 1, but move_home() if Action 1 is blocked or return_home=True."""
    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction, PlanResponse
    from src.hardware.arm import GripResult
    from src.main import DrinkAssistantOrchestrator, load_hardware_config
    from src.skills.calibration import MatCalibration

    cfg = load_hardware_config("config/hardware.yaml")
    cfg["workspace"]["wrist_servo"]["enabled"] = False
    cfg["workspace"]["wrist_servo"]["debug_dir"] = str(tmp_path)
    cfg["cameras"]["lens_cover_check"]["enabled"] = False
    cfg["brain"]["max_retries"] = 0

    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    # In cal: x = 0.35 - 0.001*v, y = 0.25 - 0.001*u -> bowl at (0.14, 0.12), cup at (0.14, -0.11)
    cup_box = [165, 315, 255, 405]
    bowl_box = [160, 80, 260, 180]
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    bowl_act = PickDropAction(
        item_type="marshmallow",
        pick_point=[210, 130],
        pick_box=[202, 122, 218, 138],
        grasp_p1=[210, 122],
        grasp_p2=[210, 138],
        estimated_height_mm=15,
        cup_point=[210, 360],
        cup_box=cup_box,
        cup_height_mm=78,
        bowl_box=bowl_box,
        bowl_rim_height_mm=60,
        item_center_z_mm=20,
    )
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 96.0,
        "wrist_flex": 63.0,
        "wrist_roll": 0.0,
        "gripper": 0.0,
    }
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)

    def _make_orch(action: PickDropAction):
        cams = MagicMock()
        cams.capture_overhead.return_value = frame
        cams.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)
        cams.encode_jpeg.return_value = b"jpg"
        brain = MagicMock()
        brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Done!", actions=[action])
        brain.measure_cup.return_value = CupMeasureResponse(cup_height_mm=98, cup_diameter_mm=84, reason="mug")
        brain.measure_bowl.return_value = BowlMeasureResponse(
            bowl_rim_height_mm=60, bowl_diameter_mm=145, item_center_z_mm=20, fill_level="low", reason="bowl"
        )
        arm = MagicMock(dry_run=False, home_pose_deg=home)
        arm.execute_waypoints.return_value = held_grip
        orch = DrinkAssistantOrchestrator(
            cfg=cfg,
            calibration=cal,
            brain=brain,
            cameras=cams,
            arm=arm,
            gatekeeper=None,
            verify_drops=False,
            mode="toy",
        )
        return orch, arm

    # 1) Normal cold-cache request: CUP_INSPECT -> BOWL_INSPECT -> Action 1 PRE_GRASP with ZERO move_home() calls
    orch1, arm1 = _make_orch(bowl_act)
    assert orch1.handle_request("put a marshmallow in the cup") is True
    assert arm1.move_home.call_count == 0
    batches = [[wp.label for wp in call.args[0]] for call in arm1.execute_waypoints.call_args_list]
    assert batches[0] == ["CUP_INSPECT"]
    assert batches[1][-1] == "BOWL_INSPECT"
    assert batches[2][0] == "PRE_GRASP"
    assert batches[-1][-1] == "RETURN_HOME"

    # 2) Blocked/out-of-reach pick after BOWL_INSPECT: handle_request fails safely AND calls move_home() once!
    unreachable_act = bowl_act.model_copy(
        update={
            "pick_point": [5, 5],
            "pick_box": [1, 1, 9, 9],
            "grasp_p1": [5, 1],
            "grasp_p2": [5, 9],
            "bowl_box": None,
            "bowl_rim_height_mm": None,
            "item_center_z_mm": None,
        }
    )
    orch2, arm2 = _make_orch(unreachable_act)
    assert orch2.handle_request("put a marshmallow in the cup") is False
    assert arm2.move_home.call_count == 1

    # 3) Default return_home=True path (premeasure_scene): calls move_home() once after inspection
    orch3, arm3 = _make_orch(bowl_act)
    assert orch3.premeasure_scene(announce=False) is True
    assert arm3.move_home.call_count == 1
    assert arm3.relax_at_home.call_count == 1


def test_measure_cup_pipelines_behind_action1_pick_and_updates_drop_and_action2(tmp_path) -> None:
    """Speedup #1: Action 1 pick executes while measure_cup runs, then drop + Action 2 use measured 118mm cup."""
    import threading

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction, PlanResponse
    from src.hardware.arm import GripResult
    from src.main import DrinkAssistantOrchestrator, MeasuredBowl, load_hardware_config
    from src.skills.calibration import MatCalibration

    cfg = load_hardware_config("config/hardware.yaml")
    cfg["workspace"]["wrist_servo"]["enabled"] = False
    cfg["workspace"]["wrist_servo"]["debug_dir"] = str(tmp_path)
    cfg["cameras"]["lens_cover_check"]["enabled"] = False
    cfg["brain"]["max_retries"] = 0

    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    # In cal: x = 0.35 - 0.001*v, y = 0.25 - 0.001*u -> bowl at (0.14, 0.12), cup at (0.14, -0.11)
    cup_box = [165, 315, 255, 405]
    bowl_box = [160, 80, 260, 180]
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    bowl_act_1 = PickDropAction(
        item_type="marshmallow",
        pick_point=[210, 130],
        pick_box=[202, 122, 218, 138],
        grasp_p1=[210, 122],
        grasp_p2=[210, 138],
        estimated_height_mm=15,
        cup_point=[210, 360],
        cup_box=cup_box,
        cup_height_mm=78,
        bowl_box=bowl_box,
        bowl_rim_height_mm=60,
        item_center_z_mm=20,
    )
    bowl_act_2 = bowl_act_1.model_copy(
        update={
            "pick_point": [205, 135],
            "pick_box": [197, 127, 213, 143],
            "grasp_p1": [205, 127],
            "grasp_p2": [205, 143],
        }
    )
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 96.0,
        "wrist_flex": 63.0,
        "wrist_roll": 0.0,
        "gripper": 0.0,
    }
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)

    cams = MagicMock()
    cams.capture_overhead.return_value = frame
    cams.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpg"

    events: list[str] = []
    ev_lock = threading.Lock()
    grasp_1_done = threading.Event()
    transit_drops: list[dict[str, float]] = []

    brain = MagicMock()
    brain.plan_task.return_value = PlanResponse(
        feasible=True, spoken_reply="Done!", actions=[bowl_act_1, bowl_act_2]
    )

    def _slow_measure_cup(*_args, **_kwargs):
        assert grasp_1_done.wait(timeout=3.0), "Action 1 GRASP did not run before measure_cup unblocked"
        with ev_lock:
            events.append("measure_cup_end")
        return CupMeasureResponse(cup_height_mm=118, cup_diameter_mm=92, reason="tall mug")

    brain.measure_cup.side_effect = _slow_measure_cup
    brain.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=60, bowl_diameter_mm=145, item_center_z_mm=20, fill_level="low", reason="bowl"
    )

    arm = MagicMock(dry_run=False, home_pose_deg=home)

    def _exec_wps(wps, **_kw):
        labels = [w.label for w in wps]
        if "CUP_INSPECT" in labels:
            with ev_lock:
                events.append("cup_inspect")
        if "GRASP_MARSHMALLOW" in labels:
            with ev_lock:
                events.append("grasp")
            grasp_1_done.set()
        if "TRANSIT_OVER_CUP" in labels:
            with ev_lock:
                events.append("transit")
            for wp in wps:
                if wp.label == "DESCEND_TO_CUP_DROP":
                    transit_drops.append(dict(wp.joints_deg))
        return held_grip

    arm.execute_waypoints.side_effect = _exec_wps

    orch = DrinkAssistantOrchestrator(
        cfg=cfg,
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
        mode="toy",
    )
    orch._measured_bowl = MeasuredBowl(
        center_xy=(0.14, 0.12),
        rim_height_mm=60,
        diameter_mm=145,
        radius_m=0.0725,
        item_center_z_mm=20,
    )

    assert orch.handle_request("put 2 marshmallows in the cup") is True
    assert arm.move_home.call_count == 0
    assert brain.measure_cup.call_count == 1
    assert brain.measure_bowl.call_count == 0
    assert events.index("cup_inspect") < events.index("grasp")
    assert events.index("grasp") < events.index("measure_cup_end")
    assert events.index("measure_cup_end") < events.index("transit")
    assert orch._pending_cup_measure is None
    assert orch._measured_cup is not None and orch._measured_cup.height_mm == 118
    assert len(transit_drops) == 2
    for idx, drop_q in enumerate(transit_drops, start=1):
        drop_z = orch.kinematics.solve_fk(drop_q)[2]
        assert drop_z >= 0.128, f"Expected drop #{idx} z >= 0.128m for 118mm cup, got {drop_z:.4f}m"


def test_pocket_check_runs_only_for_marshmallows_with_bright_mode(tmp_path) -> None:
    """Pocket check uses bright mode for marshmallows and is skipped for non-marshmallow objects."""
    from src.config import load_hardware_config
    from src.hardware.arm import GripResult

    cfg_ws = _sample_wrist_cfg(enabled=True)
    cfg_ws["wrist_servo"]["debug_dir"] = str(tmp_path)
    cfg_ws["wrist_servo"]["verify_pocket_item_types"] = ["marshmallow"]
    cfg_ws["wrist_servo"]["grip_check_logic"] = "wrist_only"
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
            "contact_detection": {
                "enabled": True,
                "item_types": ["rigid_object", "sugar_cube"],
                "load_threshold": 350,
                "load_delta": 90,
                "torque_limit": 650,
            },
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
    cams = MagicMock()
    arm = MagicMock()
    arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    arm.execute_waypoints.return_value = GripResult(
        contact_detected=True, final_pct=20.0, peak_load=360, peak_current_ma=80.0
    )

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

    assert orch._should_verify_pocket("marshmallow") is True
    assert orch._should_verify_pocket("rigid_object") is False
    assert orch._should_verify_pocket("sugar_cube") is False

    # Non-marshmallow pitched pick completes without any wrist pocket camera capture
    rigid_plan = PlanResponse(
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
    assert orch._execute_plan(rigid_plan, frame=None, request_text="put the block in the cup") is True
    assert cams.capture_wrist.call_count == 0

    # Non-marshmallow top-down (-90deg) pick also skips wrist XY centering nudge and wrist captures
    rigid_topdown_plan = PlanResponse(
        feasible=True,
        spoken_reply="Done!",
        actions=[
            PickDropAction(
                item_type="rigid_object",
                pick_point=[200, 0],
                pick_box=[190, 0, 210, 20],
                grasp_p1=[200, 0],
                grasp_p2=[200, 15],
                estimated_height_mm=15,
                cup_point=[160, 120],
            )
        ],
    )
    assert orch._execute_plan(rigid_topdown_plan, frame=None, request_text="put the block in the cup") is True
    assert cams.capture_wrist.call_count == 0
    assert arm.move_to_joints.call_count == 0

    # Marshmallow check uses prefer_bright=True: top mat sliver (78) + closed dark TPU (25) fails 0.45 threshold
    shaded_empty = np.full((480, 640, 3), 25, dtype=np.uint8)
    shaded_empty[278:300, :] = (78, 78, 78)
    shaded_empty[240:270, 280:360] = (120, 120, 120)
    white_held = _synth_wrist_frame(blob_uv=(320, 320), blob_bgr=(252, 252, 252))
    cams.capture_wrist.side_effect = [shaded_empty, white_held]

    held_empty, _ = orch._check_pick_held(
        arm.execute_waypoints.return_value,
        None,
        use_wrist_pocket=True,
        use_tactile=False,
        debug_dir=tmp_path,
        item_type="marshmallow",
    )
    assert held_empty is False

    held_full, _ = orch._check_pick_held(
        arm.execute_waypoints.return_value,
        None,
        use_wrist_pocket=True,
        use_tactile=False,
        debug_dir=tmp_path,
        item_type="marshmallow",
    )
    assert held_full is True

    hw_wrist = load_hardware_config("config/hardware.yaml")["workspace"]["wrist_servo"]
    assert hw_wrist["verify_pocket_item_types"] == ["marshmallow"]
    assert hw_wrist["nudge_item_types"] == ["marshmallow"]
    assert hw_wrist["pocket_uv"] == [309, 356]
    assert hw_wrist["pocket_half_size_px"] == [26, 36]
    assert hw_wrist["grip_check_logic"] == "wrist_only"


def test_overhead_lens_check_pass_triggers_aruco_recalibration(tmp_path) -> None:
    """Passing overhead lens-cover check triggers ArUco marker detection and homography refresh."""
    import cv2
    from src.main import _LensCoverBlockedError, check_startup_lens_covers

    markers = {
        1: [0.040, 0.300],
        2: [0.040, -0.300],
        3: [0.355, 0.240],
        4: [0.355, -0.240],
        5: [0.170, 0.345],
        6: [0.170, -0.345],
    }
    frame = np.full((720, 1280, 3), (32, 48, 28), dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid, (wx, wy) in markers.items():
        cu = int(round(640.0 - wy * 1000.0 + 20.0))
        cv_ = int(round(520.0 - wx * 1000.0 - 10.0))
        frame[cv_ - 42 : cv_ + 43, cu - 42 : cu + 43] = (245, 245, 245)
        marker_img = cv2.aruco.generateImageMarker(dictionary, mid, 61)
        frame[cv_ - 30 : cv_ + 31, cu - 30 : cu + 31] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
    dark = np.full((720, 1280, 3), 4, dtype=np.uint8)

    # 1) check_startup_lens_covers invokes on_overhead_clear once uncovered overhead passes
    seen: list[Any] = []
    cams_start = MagicMock()
    cams_start.capture_overhead.return_value = frame
    cfg_start = {
        "workspace": {"wrist_servo": {"enabled": False}},
        "cameras": {"lens_cover_check": {"enabled": True}},
    }
    assert check_startup_lens_covers(cfg_start, cams_start, sleep_fn=lambda _s: None, on_overhead_clear=seen.append) is True
    assert len(seen) == 1

    cams_kbi = MagicMock()
    cams_kbi.capture_overhead.return_value = dark
    seen_kbi: list[Any] = []

    def _raise_kbi(_s: float) -> None:
        raise KeyboardInterrupt

    assert (
        check_startup_lens_covers(cfg_start, cams_kbi, sleep_fn=_raise_kbi, on_overhead_clear=seen_kbi.append) is False
    )
    assert seen_kbi == []

    # 2) Orchestrator _assert_frame_uncovered refreshes self.calibration on clear overhead frames
    h_stale = np.array([[0.0, -0.001, 0.520], [-0.001, 0.0, 0.640], [0.0, 0.0, 1.0]], dtype=np.float64)
    stale_cal = MatCalibration(
        homography=h_stale,
        camera_position_m=(0.03, 0.0, 0.57),
        image_width=1280,
        image_height=720,
        reprojection_error_m=0.0,
    )
    cfg_orch = {
        "kinematics": {
            "base_height_m": 0.115,
            "shoulder_offset_x_m": 0.030,
            "upper_arm_m": 0.116,
            "forearm_m": 0.135,
            "wrist_to_tip_m": 0.095,
            "workspace_radius_min_m": 0.12,
            "workspace_radius_max_m": 0.32,
            "min_z_m": 0.008,
        },
        "workspace": {
            "pre_grasp_offset_m": 0.065,
            "item_pick_z_m": {"marshmallow": 0.015},
            "cup_rim_z_m": 0.088,
            "transit_z_m": 0.110,
            "cup_drop_z_m": 0.102,
            "gripper_profiles": {"open_pct": 75.0, "marshmallow": {"close_pct": 0.0}},
            **_sample_wrist_cfg(enabled=False),
        },
        "cameras": {"lens_cover_check": {"enabled": True}},
        "aruco": {
            "dictionary": "DICT_4X4_50",
            "auto_recalibrate": True,
            "corner_markers": markers,
            "camera_position_m": [0.03, 0.0, 0.57],
        },
    }
    arm = MagicMock()
    arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
    orch = DrinkAssistantOrchestrator(
        cfg=cfg_orch,
        calibration=stale_cal,
        brain=None,
        cameras=MagicMock(),
        arm=arm,
        gatekeeper=None,
        verify_drops=False,
    )
    with pytest.raises(_LensCoverBlockedError):
        orch._assert_frame_uncovered(dark, "overhead")
    assert orch.calibration is stale_cal

    orch._assert_frame_uncovered(frame, "overhead")
    assert orch.calibration is not stale_cal
    # World (0.20, 0.05) appears at shifted pixel (610, 310)
    gx, gy, _ = orch.calibration.pixel_to_base_xyz(610.0, 310.0, z_target_m=0.0)
    assert (gx, gy) == pytest.approx((0.20, 0.05), abs=0.002)


def test_apply_v4l2_controls_from_hardware_config(monkeypatch) -> None:
    """Wrist camera parses 30fps + low-light V4L2 controls and applies them with per-control fallback."""
    import subprocess
    from types import SimpleNamespace

    from src.config import load_hardware_config
    from src.hardware.cameras import CameraSpec, DualCameraRig, _apply_v4l2_controls

    cfg = load_hardware_config("config/hardware.yaml")
    wrist_spec = DualCameraRig._spec_from_dict("wrist", cfg["cameras"]["wrist"])
    assert wrist_spec.fps == 30
    assert ("exposure_dynamic_framerate", 1) in wrist_spec.v4l2_controls

    calls: list[list[str]] = []

    def _fake_which(name: str) -> str | None:
        return "/usr/bin/v4l2-ctl" if name == "v4l2-ctl" else None

    monkeypatch.setattr("src.hardware.cameras.shutil.which", _fake_which)

    # 1) Combined call succeeds cleanly on a single subprocess invocation
    def _fake_run_ok(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run_ok)
    _apply_v4l2_controls(wrist_spec)
    assert len(calls) == 1
    assert calls[0][:3] == ["/usr/bin/v4l2-ctl", "-d", str(wrist_spec.device)]
    assert calls[0][3].startswith("--set-ctrl=")
    assert "exposure_dynamic_framerate=1" in calls[0][3]

    # 2) Combined call failing falls back to applying each control individually
    calls.clear()

    def _fake_run_fallback(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(list(cmd))
        return SimpleNamespace(returncode=1 if len(calls) == 1 else 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run_fallback)
    spec = CameraSpec(
        name="wrist",
        device="/dev/video2",
        width=640,
        height=480,
        fps=30,
        v4l2_controls=(("auto_exposure", 3), ("exposure_dynamic_framerate", 1)),
    )
    _apply_v4l2_controls(spec)
    assert calls == [
        ["/usr/bin/v4l2-ctl", "-d", "/dev/video2", "--set-ctrl=auto_exposure=3,exposure_dynamic_framerate=1"],
        ["/usr/bin/v4l2-ctl", "-d", "/dev/video2", "--set-ctrl=auto_exposure=3"],
        ["/usr/bin/v4l2-ctl", "-d", "/dev/video2", "--set-ctrl=exposure_dynamic_framerate=1"],
    ]


def test_save_pocket_debug_image_keeps_rolling_history(tmp_path) -> None:
    """save_pocket_debug_image writes wrist_pocket_debug.jpg and retains only the newest max_history archive files."""
    from src.config import load_hardware_config
    from src.skills.wrist_vision import save_pocket_debug_image

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    saved_paths = []
    for idx in range(5):
        out = save_pocket_debug_image(
            tmp_path,
            img,
            occupied=(idx % 2 == 0),
            fill_ratio=0.1 * (idx + 1),
            max_history=3,
        )
        assert out is not None
        saved_paths.append(out)

    assert (tmp_path / "wrist_pocket_debug.jpg").is_file()
    hist_dir = tmp_path / "pocket_history"
    remaining = sorted(hist_dir.glob("*.jpg"))
    assert len(remaining) == 3
    assert [p.name for p in remaining] == [p.name for p in saved_paths[-3:]]
    assert "_HOLD_fill" in remaining[0].name or "_EMPTY_fill" in remaining[0].name

    # max_history=0 skips archiving while still updating the latest wrist_pocket_debug.jpg
    disabled_out = save_pocket_debug_image(tmp_path, img, occupied=True, fill_ratio=0.9, max_history=0)
    assert disabled_out is None
    assert len(list(hist_dir.glob("*.jpg"))) == 3

    hw_wrist = load_hardware_config("config/hardware.yaml")["workspace"]["wrist_servo"]
    assert hw_wrist["pocket_history_max"] == 100
