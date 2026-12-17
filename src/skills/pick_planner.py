"""Target resolution, visual debug overlays, and per-mode tactile grip selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from src.brain.gemini_hydrogen import PickDropAction, norm_box_to_pixels, norm_yx_to_pixel
from src.skills.calibration import (
    MatCalibration,
    estimate_box_dimensions_m,
    estimate_grasp_span_and_angle_rad,
    resolve_toy_pick_heights,
)
from src.skills.ik_controller import (
    ARM_JOINTS,
    SO101Kinematics,
    compute_close_pct_for_width,
    compute_open_pct_for_width,
    compute_wrist_roll_deg,
    parse_joint_limits,
    resolve_cup_safe_plan,
)
from src.skills.wrist_vision import grip_delta_to_base_xy


@dataclass(frozen=True)
class CupVisualSignature:
    """Compact LAB color + normalized box-size signature for detecting cup swaps in the same spot."""

    lab_hist: np.ndarray
    box_w_norm: float
    box_h_norm: float


def extract_cup_visual_signature(
    frame_bgr: Any,
    cup_box_yx: list[int] | None,
    width_px: int,
    height_px: int,
) -> CupVisualSignature | None:
    """Compute an outer-ring LAB histogram (ignoring the cup opening/contents) and normalized box size."""
    if frame_bgr is None or not hasattr(frame_bgr, "shape") or len(frame_bgr.shape) < 3:
        return None
    if cup_box_yx is None or len(cup_box_yx) != 4:
        return None
    h_img, w_img = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if h_img < 20 or w_img < 20:
        return None
    ref_w = w_img if width_px <= 0 else min(w_img, int(width_px))
    ref_h = h_img if height_px <= 0 else min(h_img, int(height_px))
    ymin, xmin, ymax, xmax = cup_box_yx
    u0 = max(0, int(math.floor((xmin / 1000.0) * ref_w)))
    v0 = max(0, int(math.floor((ymin / 1000.0) * ref_h)))
    u1 = min(w_img, int(math.ceil((xmax / 1000.0) * ref_w)))
    v1 = min(h_img, int(math.ceil((ymax / 1000.0) * ref_h)))
    crop_w, crop_h = u1 - u0, v1 - v0
    if crop_w < 12 or crop_h < 12:
        return None

    crop_bgr = frame_bgr[v0:v1, u0:u1]
    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    mask = np.full((crop_h, crop_w), 255, dtype=np.uint8)
    ax_x = max(2, int(round(0.28 * crop_w)))
    ax_y = max(2, int(round(0.28 * crop_h)))
    cv2.ellipse(mask, (crop_w // 2, crop_h // 2), (ax_x, ax_y), 0, 0, 360, 0, -1)
    if int(np.count_nonzero(mask)) < 16:
        mask[:, :] = 255

    chans = []
    for ch in range(3):
        hist = cv2.calcHist([crop_lab], [ch], mask, [16], [0, 256]).astype(np.float32).reshape(-1)
        chans.append(hist)
    full_hist = np.concatenate(chans, axis=0)
    total = float(full_hist.sum())
    if total <= 1e-6:
        return None
    full_hist /= total
    return CupVisualSignature(
        lab_hist=full_hist,
        box_w_norm=max(1e-3, float(xmax - xmin) / 1000.0),
        box_h_norm=max(1e-3, float(ymax - ymin) / 1000.0),
    )


def cup_visual_changed(
    prev: CupVisualSignature | None,
    cur: CupVisualSignature | None,
    *,
    hist_thresh: float = 0.35,
    size_ratio_thresh: float = 0.22,
) -> bool:
    """Return True when the cup's outer appearance or size changed significantly (likely a swapped mug)."""
    if prev is None or cur is None:
        return False
    hist_dist = float(cv2.compareHist(prev.lab_hist, cur.lab_hist, cv2.HISTCMP_BHATTACHARYYA))
    w_diff = abs(prev.box_w_norm - cur.box_w_norm) / max(prev.box_w_norm, cur.box_w_norm, 1e-6)
    h_diff = abs(prev.box_h_norm - cur.box_h_norm) / max(prev.box_h_norm, cur.box_h_norm, 1e-6)
    return (hist_dist > hist_thresh) or (w_diff > size_ratio_thresh) or (h_diff > size_ratio_thresh)


@dataclass(frozen=True)
class ResolvedActionTargets:
    """Resolved 3D pick/cup coordinates, jaw sizing, roll, and pitch angles for one action."""

    pick_xyz: tuple[float, float, float]
    cup_xyz: tuple[float, float, float]
    gnd_pick_xy: tuple[float, float]
    gnd_cup_xy: tuple[float, float]
    pick_px: tuple[float, float]
    cup_px: tuple[float, float]
    width_m: float
    length_m: float
    open_pct: float
    close_pct: float
    wrist_roll_deg: float
    open_jaw_limit_m: float
    too_wide: bool
    pick_pitch_deg: float = -90.0
    cup_pitch_deg: float = -90.0
    cup_drop_z_m: float = 0.092
    transit_z_m: float = 0.110
    cup_radius_m: float = 0.050
    cup_fence_xy: tuple[float, float] = (0.0, 0.0)
    cup_fence_radius_m: float = 0.075
    cup_fence_height_m: float = 0.103
    is_bowl_pick: bool = False
    bowl_rim_z_m: float | None = None
    bowl_radius_m: float | None = None
    bowl_fence_xy: tuple[float, float] | None = None
    bowl_fence_radius_m: float | None = None
    item_center_z_m: float | None = None


def compute_radial_sag_comp_m(x_m: float, y_m: float, kin_cfg: dict[str, Any]) -> float:
    """Return signed Z compensation (meters) around `sag_ref_r_m` for servo/base flex across reach."""
    ref_r = float(kin_cfg.get("sag_ref_r_m", 0.20))
    dr = math.hypot(x_m, y_m) - ref_r
    if dr >= 0.0:
        slope = float(kin_cfg.get("radial_sag_m_per_m", 0.0))
        return slope * dr if slope > 0.0 else 0.0
    inner_slope = float(kin_cfg.get("radial_sag_inner_m_per_m", 0.0))
    return inner_slope * dr if inner_slope > 0.0 else 0.0


def apply_radial_reach_comp_xy(x_m: float, y_m: float, kin_cfg: dict[str, Any]) -> tuple[float, float]:
    """Extend radial XY slightly beyond `sag_ref_r_m` to offset outer-reach link/TPU flex."""
    slope = float(kin_cfg.get("radial_reach_comp_m_per_m", 0.0))
    ref_r = float(kin_cfg.get("sag_ref_r_m", 0.20))
    r = math.hypot(x_m, y_m)
    if slope <= 0.0 or r <= ref_r or r <= 1e-6:
        return x_m, y_m
    dr = slope * (r - ref_r)
    scale = (r + dr) / r
    return x_m * scale, y_m * scale


def apply_item_radial_offset_xy(
    x_m: float,
    y_m: float,
    item_type: str,
    workspace_cfg: dict[str, Any],
    *,
    max_radius_m: float | None = None,
) -> tuple[float, float]:
    """Shift pick XY along the radial vector (+R away from base) by per-item config offset."""
    offsets = workspace_cfg.get("item_pick_radial_offset_m")
    if not isinstance(offsets, dict):
        return x_m, y_m
    dr = float(offsets.get(item_type, offsets.get("default", 0.0)))
    r = math.hypot(x_m, y_m)
    if abs(dr) <= 1e-9 or r <= 1e-6:
        return x_m, y_m
    r_target = r + dr
    if dr > 0.0 and max_radius_m is not None:
        r_target = min(r_target, float(max_radius_m) - 1e-4)
        if r_target <= r:
            return x_m, y_m
    if r_target <= 1e-4:
        return x_m, y_m
    scale = r_target / r
    return x_m * scale, y_m * scale


def compute_pitched_pocket_offset_xy(
    x_m: float,
    y_m: float,
    pitch_deg: float,
    width_m: float,
    pitched_cfg: dict[str, Any],
    max_radius_m: float | None = None,
) -> tuple[float, float]:
    """Advance jaw-tip XY along +R for pitched picks so the recessed TPU pocket centers on the item."""
    if pitch_deg <= -89.9:
        return x_m, y_m
    inset_m = float(pitched_cfg.get("grip_pocket_inset_m", 0.0))
    r = math.hypot(x_m, y_m)
    if inset_m <= 0.0 or r <= 1e-6:
        return x_m, y_m
    max_inset_m = float(pitched_cfg.get("max_grip_pocket_inset_m", max(inset_m, 0.018)))
    jaw_ahead_m = min(max_inset_m, max(inset_m, 0.5 * max(0.0, float(width_m)) + 0.002))
    dr = jaw_ahead_m * max(0.0, math.cos(math.radians(float(pitch_deg))))
    r_target = r + dr
    if max_radius_m is not None:
        r_target = min(r_target, float(max_radius_m) - 1e-4)
    if r_target <= r:
        return x_m, y_m
    scale = r_target / r
    return x_m * scale, y_m * scale


def compute_fixed_jaw_clearance_xy(
    x_m: float,
    y_m: float,
    pitch_deg: float,
    width_m: float,
    pitched_cfg: dict[str, Any],
    *,
    wrist_roll_deg: float = 0.0,
) -> tuple[float, float]:
    """Shift pick target toward +Y_grip (CCW/left, rotated by wrist_roll_deg) so the fixed jaw clears the item before closing."""
    del pitch_deg
    base_clear = float(pitched_cfg.get("fixed_jaw_clearance_m", 0.0))
    if base_clear <= 0.0 or math.hypot(x_m, y_m) <= 1e-6:
        return x_m, y_m
    max_clear = float(pitched_cfg.get("max_fixed_jaw_clearance_m", max(base_clear, 0.016)))
    clear_m = min(max_clear, max(base_clear, 0.5 * max(0.0, float(width_m)) + 0.003))
    dx_m, dy_m = grip_delta_to_base_xy(0.0, clear_m, math.atan2(y_m, x_m), wrist_roll_deg)
    return x_m + dx_m, y_m + dy_m


def resolve_cup_heights(
    cup_height_mm: int | None,
    workspace_cfg: dict[str, Any],
) -> tuple[float, float, float]:
    """Resolve (cup_rim_z_m, cup_drop_z_m, transit_z_m) from Gemini estimate or config fallback."""
    default_rim_z = float(workspace_cfg["cup_rim_z_m"])
    default_drop_z = float(workspace_cfg["cup_drop_z_m"])
    default_transit_z = float(workspace_cfg["transit_z_m"])

    if not bool(workspace_cfg.get("use_estimated_cup_height", True)) or cup_height_mm is None:
        return default_rim_z, default_drop_z, default_transit_z

    rim_z = max(0.030, min(0.160, float(cup_height_mm) / 1000.0))
    drop_clearance = float(
        workspace_cfg.get("cup_drop_clearance_m", max(0.010, default_drop_z - default_rim_z))
    )
    transit_clearance = float(workspace_cfg.get("cup_transit_clearance_m", 0.022))
    drop_z = rim_z + max(0.010, drop_clearance)
    transit_z = max(default_transit_z, rim_z + max(0.022, transit_clearance))
    return rim_z, drop_z, transit_z


def compute_action_targets(
    cfg: dict[str, Any],
    calibration: MatCalibration,
    action: PickDropAction,
    mode: str = "toy",
    *,
    obstacle_bowl_box: list[int] | None = None,
    obstacle_bowl_rim_height_mm: int | None = None,
    measured_cup_radius_m: float | None = None,
) -> ResolvedActionTargets:
    """Convert one Gemini PickDropAction into calibrated 3D pose, grip width, and wrist roll."""
    del mode
    ws = cfg["workspace"]
    kin_cfg = cfg["kinematics"]
    profiles = ws["gripper_profiles"]
    toy_cfg = ws.get("toy_mode", {})

    if action.cup_point is None:
        raise ValueError("PickDropAction.cup_point is required.")
    u_pick, v_pick = norm_yx_to_pixel(action.pick_point, calibration.image_width, calibration.image_height)
    u_cup, v_cup = norm_yx_to_pixel(action.cup_point, calibration.image_width, calibration.image_height)

    bcfg = ws.get("bowl_picking") or {}
    is_bowl_pick = (action.bowl_box is not None) or (action.bowl_rim_height_mm is not None)
    bowl_rim_z_m: float | None = None
    bowl_radius_m: float | None = None
    bowl_fence_xy: tuple[float, float] | None = None
    bowl_fence_radius_m: float | None = None
    item_center_z_m: float | None = None

    if is_bowl_pick:
        default_bowl_rim = float(bcfg.get("default_bowl_rim_z_m", 0.080))
        bowl_rim_raw = (
            max(0.020, min(0.160, float(action.bowl_rim_height_mm) / 1000.0))
            if action.bowl_rim_height_mm is not None
            else default_bowl_rim
        )
        if action.item_center_z_mm is not None:
            item_center_z_m = max(0.008, min(0.150, float(action.item_center_z_mm) / 1000.0))
        else:
            item_center_z_m = max(0.012, bowl_rim_raw * 0.55)
        z_visual = item_center_z_m
        tip_below_center_m = float(bcfg.get("tip_below_center_m", 0.012))
        min_bowl_floor = float(bcfg.get("min_bowl_pick_z_m", 0.006))
        z_pick = max(min_bowl_floor, item_center_z_m - tip_below_center_m)
    elif toy_cfg.get("use_estimated_height", True):
        z_visual, z_pick = resolve_toy_pick_heights(
            action.estimated_height_mm,
            toy_cfg=toy_cfg,
            min_z_m=float(kin_cfg["min_z_m"]),
        )
    else:
        z_pick = float(ws["item_pick_z_m"][action.item_type])
        z_visual = float(ws.get("item_point_z_m", {}).get(action.item_type, z_pick))

    gx_p, gy_p, _ = calibration.pixel_to_base_xyz(u_pick, v_pick, z_target_m=0.0)
    gx_c, gy_c, _ = calibration.pixel_to_base_xyz(u_cup, v_cup, z_target_m=0.0)
    px, py, _ = calibration.pixel_to_base_xyz(u_pick, v_pick, z_target_m=z_visual)
    px_cmd, py_cmd = apply_radial_reach_comp_xy(px, py, kin_cfg)
    px_cmd, py_cmd = apply_item_radial_offset_xy(
        px_cmd,
        py_cmd,
        action.item_type,
        ws,
        max_radius_m=float(kin_cfg["workspace_radius_max_m"]) if "workspace_radius_max_m" in kin_cfg else None,
    )
    z_pick = z_pick + compute_radial_sag_comp_m(px, py, kin_cfg)
    cup_rim_z, cup_drop_z, transit_z = resolve_cup_heights(action.cup_height_mm, ws)
    cx, cy, _ = calibration.pixel_to_base_xyz(u_cup, v_cup, z_target_m=cup_rim_z)
    cx_cmd, cy_cmd = apply_radial_reach_comp_xy(cx, cy, kin_cfg)
    cup_sag = compute_radial_sag_comp_m(cx, cy, kin_cfg)
    cup_rim_z += cup_sag
    cup_drop_z += cup_sag
    transit_z += cup_sag
    cup_xyz = (cx_cmd, cy_cmd, cup_rim_z)

    fcfg = ws.get("cup_fencing") or {}
    fence_bowl_box = action.bowl_box if is_bowl_pick else obstacle_bowl_box
    fence_bowl_rim_mm = action.bowl_rim_height_mm if is_bowl_pick else obstacle_bowl_rim_height_mm
    if is_bowl_pick or fence_bowl_box is not None:
        rim_raw = (
            bowl_rim_raw
            if is_bowl_pick
            else (
                max(0.020, min(0.160, float(fence_bowl_rim_mm) / 1000.0))
                if fence_bowl_rim_mm is not None
                else float(bcfg.get("default_bowl_rim_z_m", 0.080))
            )
        )
        r_b_def = float(bcfg.get("default_bowl_radius_m", 0.065))
        if fence_bowl_box is not None:
            bu0, bv0, bu1, bv1 = norm_box_to_pixels(
                fence_bowl_box, calibration.image_width, calibration.image_height
            )
            bx, by, _ = calibration.pixel_to_base_xyz(
                0.5 * (bu0 + bu1), 0.5 * (bv0 + bv1), z_target_m=0.5 * rim_raw
            )
            bw_m, bl_m = estimate_box_dimensions_m(
                calibration, fence_bowl_box, z_visual_m=0.5 * rim_raw
            )
            bowl_r_raw = 0.5 * max(bw_m, bl_m)
        else:
            bx, by = px, py
            bowl_r_raw = r_b_def
        bowl_radius_m = max(
            float(bcfg.get("min_bowl_radius_m", 0.040)),
            min(float(bcfg.get("max_bowl_radius_m", 0.120)), bowl_r_raw),
        )
        bowl_fence_xy = (bx, by)
        bowl_margin_xy = (
            float(bcfg.get("bowl_margin_xy_m", 0.002))
            if is_bowl_pick
            else float(bcfg.get("obstacle_margin_xy_m", 0.010))
        )
        bowl_fence_radius_m = bowl_radius_m + bowl_margin_xy
        bowl_rim_z_m = rim_raw + compute_radial_sag_comp_m(bx, by, kin_cfg)
        transit_z = max(transit_z, bowl_rim_z_m + float(bcfg.get("rim_transit_clearance_m", 0.035)))
    r_def = float(fcfg.get("default_cup_radius_m", 0.050))
    if action.cup_box is not None:
        cw_m, cl_m = estimate_box_dimensions_m(calibration, action.cup_box, z_visual_m=0.5 * cup_rim_z)
        cup_radius_raw = 0.5 * max(cw_m, cl_m)
    else:
        cup_radius_raw = r_def
    if measured_cup_radius_m is not None:
        cup_radius_raw = max(cup_radius_raw, float(measured_cup_radius_m))
    cup_radius_m = max(
        float(fcfg.get("min_cup_radius_m", 0.035)),
        min(float(fcfg.get("max_cup_radius_m", 0.085)), cup_radius_raw),
    )
    cup_fence_xy = (cx, cy)
    cup_fence_radius_m = cup_radius_m + float(fcfg.get("cup_margin_xy_m", 0.025))
    cup_fence_height_m = cup_rim_z + float(fcfg.get("cup_margin_z_m", 0.025))

    if action.grasp_p1 is not None and action.grasp_p2 is not None:
        pinch_w_m, pinch_angle_rad = estimate_grasp_span_and_angle_rad(
            calibration, action.grasp_p1, action.grasp_p2, z_visual_m=z_visual
        )
    else:
        pinch_w_m, pinch_angle_rad = 0.0, None
    box_w_m, box_l_m = estimate_box_dimensions_m(calibration, action.pick_box, z_visual_m=z_visual)
    width_m = pinch_w_m if pinch_w_m > 0.002 else box_w_m
    length_m = max(width_m, box_l_m)

    max_open_pct = float(toy_cfg.get("open_pct", profiles["open_pct"]))
    max_jaw_m = float(profiles.get("max_jaw_width_m", 0.055))
    min_jaw_m = float(profiles.get("min_jaw_width_m", 0.0))
    open_jaw_limit_m = min_jaw_m + (max_open_pct / 100.0) * (max_jaw_m - min_jaw_m)
    too_wide = bool(profiles.get("enforce_max_width", True) and width_m > open_jaw_limit_m)

    if profiles.get("use_width_estimate", False):
        clearance_m = float(profiles.get("open_clearance_m", 0.018))
        open_pct = compute_open_pct_for_width(
            width_m, profiles, clearance_m=clearance_m, max_open_pct=max_open_pct
        )
        close_pct = compute_close_pct_for_width(
            width_m, {**profiles, "open_pct": open_pct}, action.item_type
        )
    else:
        open_pct = max_open_pct
        close_pct = float(profiles[action.item_type]["close_pct"])

    if is_bowl_pick and bcfg.get("open_jaw_width_m") is not None and max_jaw_m > min_jaw_m:
        bowl_gap_m = float(bcfg["open_jaw_width_m"])
        bowl_open_cap = max(
            12.0,
            min(max_open_pct, round(((bowl_gap_m - min_jaw_m) / (max_jaw_m - min_jaw_m)) * 100.0, 1)),
        )
        if open_pct > bowl_open_cap:
            open_pct = bowl_open_cap
            close_pct = min(close_pct, max(0.0, open_pct - 5.0))

    wrist_roll_deg = (
        compute_wrist_roll_deg(pinch_angle_rad, (px_cmd, py_cmd), kin_cfg, toy_cfg)
        if (toy_cfg.get("use_wrist_roll", True) and pinch_angle_rad is not None)
        else 0.0
    )

    pick_pitch_deg = -90.0
    cup_pitch_deg = -90.0
    pitched_cfg = ws.get("pitched_reach") or {}
    if bool(pitched_cfg.get("enabled", False)):
        try:
            home_default = {j: 0.0 for j in ARM_JOINTS}
            effective_ws = {
                **ws,
                "cup_rim_z_m": cup_rim_z,
                "cup_drop_z_m": cup_drop_z,
                "transit_z_m": transit_z,
            }
            ik = SO101Kinematics(kin_cfg)
            joint_limits = parse_joint_limits(cfg.get("arm"))
            home_pose = (cfg.get("arm") or {}).get("home_pose_deg") or home_default

            def _solve(
                pick_xyz: tuple[float, float, float],
                *,
                open_override: float = open_pct,
                close_override: float = close_pct,
            ) -> Any:
                return resolve_cup_safe_plan(
                    ik=ik,
                    pick_xyz=pick_xyz,
                    cup_xyz=cup_xyz,
                    item_type=action.item_type,
                    workspace_cfg=effective_ws,
                    home_pose_deg=home_pose,
                    close_pct_override=close_override,
                    open_pct_override=open_override,
                    wrist_roll_deg=wrist_roll_deg,
                    joint_limits_deg=joint_limits,
                    bowl_rim_z_m=bowl_rim_z_m,
                    bowl_radius_m=bowl_radius_m,
                    bowl_fence_xy=bowl_fence_xy,
                    enforce_fence=False,
                )

            plan_res = _solve((px_cmd, py_cmd, z_pick))
            pick_pitch_deg = plan_res.pick_pitch_deg
            cup_pitch_deg = plan_res.cup_pitch_deg
            wrist_roll_deg = plan_res.wrist_roll_deg

            if pick_pitch_deg > -89.9 and not is_bowl_pick:
                z_pick_ext = z_pick + max(0.0, float(pitched_cfg.get("pick_z_offset_m", 0.0)))
                cand_open = open_pct
                cand_close = close_pct
                if profiles.get("use_width_estimate", False) and pitched_cfg.get("open_clearance_m") is not None:
                    cand_open = compute_open_pct_for_width(
                        width_m,
                        profiles,
                        clearance_m=float(pitched_cfg["open_clearance_m"]),
                        max_open_pct=max_open_pct,
                    )
                    cand_close = compute_close_pct_for_width(
                        width_m, {**profiles, "open_pct": cand_open}, action.item_type
                    )
                px_ext, py_ext = compute_pitched_pocket_offset_xy(
                    px_cmd,
                    py_cmd,
                    pick_pitch_deg,
                    width_m,
                    pitched_cfg,
                    max_radius_m=float(kin_cfg["workspace_radius_max_m"]),
                )
                px_ext, py_ext = compute_fixed_jaw_clearance_xy(
                    px_ext,
                    py_ext,
                    pick_pitch_deg,
                    width_m,
                    pitched_cfg,
                    wrist_roll_deg=wrist_roll_deg,
                )
                if (
                    math.hypot(px_ext - px_cmd, py_ext - py_cmd) > 1e-6
                    or abs(z_pick_ext - z_pick) > 1e-6
                    or abs(cand_open - open_pct) > 1e-6
                ):
                    try:
                        ext_res = _solve(
                            (px_ext, py_ext, z_pick_ext),
                            open_override=cand_open,
                            close_override=cand_close,
                        )
                        if ext_res.pick_pitch_deg > -89.9:
                            px_cmd, py_cmd, z_pick = px_ext, py_ext, z_pick_ext
                            open_pct, close_pct = cand_open, cand_close
                            pick_pitch_deg = ext_res.pick_pitch_deg
                            cup_pitch_deg = ext_res.cup_pitch_deg
                            wrist_roll_deg = ext_res.wrist_roll_deg
                    except ValueError:
                        pass
            elif not is_bowl_pick:
                px_ext, py_ext = compute_fixed_jaw_clearance_xy(
                    px_cmd,
                    py_cmd,
                    pick_pitch_deg,
                    width_m,
                    pitched_cfg,
                    wrist_roll_deg=wrist_roll_deg,
                )
                if math.hypot(px_ext - px_cmd, py_ext - py_cmd) > 1e-6:
                    try:
                        ext_res = _solve((px_ext, py_ext, z_pick))
                        if ext_res.pick_pitch_deg <= -89.9:
                            px_cmd, py_cmd = px_ext, py_ext
                            pick_pitch_deg = ext_res.pick_pitch_deg
                            cup_pitch_deg = ext_res.cup_pitch_deg
                            wrist_roll_deg = ext_res.wrist_roll_deg
                    except ValueError:
                        pass
        except ValueError:
            pass

    return ResolvedActionTargets(
        pick_xyz=(px_cmd, py_cmd, z_pick),
        cup_xyz=cup_xyz,
        gnd_pick_xy=(gx_p, gy_p),
        gnd_cup_xy=(gx_c, gy_c),
        pick_px=(u_pick, v_pick),
        cup_px=(u_cup, v_cup),
        width_m=width_m,
        length_m=length_m,
        open_pct=open_pct,
        close_pct=close_pct,
        wrist_roll_deg=wrist_roll_deg,
        open_jaw_limit_m=open_jaw_limit_m,
        too_wide=too_wide,
        pick_pitch_deg=pick_pitch_deg,
        cup_pitch_deg=cup_pitch_deg,
        cup_drop_z_m=cup_drop_z,
        transit_z_m=transit_z,
        cup_radius_m=cup_radius_m,
        cup_fence_xy=cup_fence_xy,
        cup_fence_radius_m=cup_fence_radius_m,
        cup_fence_height_m=cup_fence_height_m,
        is_bowl_pick=is_bowl_pick,
        bowl_rim_z_m=bowl_rim_z_m,
        bowl_radius_m=bowl_radius_m,
        bowl_fence_xy=bowl_fence_xy,
        bowl_fence_radius_m=bowl_fence_radius_m,
        item_center_z_m=item_center_z_m,
    )


def annotate_action_overlay(
    annotated: Any,
    idx: int,
    action: PickDropAction,
    width_mm: float | None,
    width_px: int,
    height_px: int,
    *,
    calibration: MatCalibration | None = None,
    targets: ResolvedActionTargets | None = None,
    fence_status: str | None = None,
) -> None:
    """Draw pick_box, grasp axis, pick_point, cup_point, and optional cup fence onto debug frame."""
    import numpy as np

    u0, v0, u1, v1 = norm_box_to_pixels(action.pick_box, width_px, height_px)
    u_pick, v_pick = norm_yx_to_pixel(action.pick_point, width_px, height_px)

    cv2.rectangle(annotated, (int(u0), int(v0)), (int(u1), int(v1)), (0, 255, 0), 2)
    if action.grasp_p1 is not None and action.grasp_p2 is not None:
        u_g1, v_g1 = norm_yx_to_pixel(action.grasp_p1, width_px, height_px)
        u_g2, v_g2 = norm_yx_to_pixel(action.grasp_p2, width_px, height_px)
        cv2.line(annotated, (int(u_g1), int(v_g1)), (int(u_g2), int(v_g2)), (255, 255, 0), 2)
    cv2.circle(annotated, (int(u_pick), int(v_pick)), 5, (0, 255, 0), -1)
    size_tag = f" ({width_mm:.0f}mm)" if width_mm is not None else ""
    cv2.putText(
        annotated,
        f"{idx}:{action.item_type}{size_tag}",
        (int(u0), max(18, int(v0) - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
    )
    if action.bowl_box is not None:
        bu0, bv0, bu1, bv1 = norm_box_to_pixels(action.bowl_box, width_px, height_px)
        cv2.rectangle(annotated, (int(bu0), int(bv0)), (int(bu1), int(bv1)), (220, 60, 220), 1)
        b_tag = f"bowl(rim={action.bowl_rim_height_mm}mm)" if action.bowl_rim_height_mm is not None else "bowl"
        cv2.putText(
            annotated,
            b_tag,
            (int(bu0), max(18, int(bv0) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 60, 220),
            2,
        )
    if (
        calibration is not None
        and targets is not None
        and targets.bowl_fence_xy is not None
        and targets.bowl_fence_radius_m is not None
        and targets.bowl_rim_z_m is not None
        and hasattr(calibration, "base_xyz_to_pixel")
    ):
        try:
            bx_f, by_f = targets.bowl_fence_xy
            zb_f = min(targets.bowl_rim_z_m, calibration.camera_position_m[2] - 0.05)
            b_pts: list[list[int]] = []
            for k in range(36):
                ang = 2.0 * math.pi * k / 36.0
                try:
                    fu, fv = calibration.base_xyz_to_pixel(
                        bx_f + targets.bowl_fence_radius_m * math.cos(ang),
                        by_f + targets.bowl_fence_radius_m * math.sin(ang),
                        z_target_m=zb_f,
                    )
                    b_pts.append([int(round(fu)), int(round(fv))])
                except ValueError:
                    pass
            if len(b_pts) >= 8:
                cv2.polylines(annotated, [np.array(b_pts, dtype=np.int32)], True, (220, 60, 220), 2)
        except (TypeError, ValueError, AttributeError):
            pass

    if action.cup_box is not None:
        cu0, cv0, cu1, cv1 = norm_box_to_pixels(action.cup_box, width_px, height_px)
        cv2.rectangle(annotated, (int(cu0), int(cv0)), (int(cu1), int(cv1)), (255, 165, 0), 1)
    if (
        calibration is not None
        and targets is not None
        and targets.cup_fence_radius_m > 0.0
        and hasattr(calibration, "base_xyz_to_pixel")
    ):
        try:
            cx_f, cy_f = targets.cup_fence_xy
            z_f = min(targets.cup_xyz[2], calibration.camera_position_m[2] - 0.05)
            pts_uv: list[list[int]] = []
            for k in range(36):
                ang = 2.0 * math.pi * k / 36.0
                try:
                    fu, fv = calibration.base_xyz_to_pixel(
                        cx_f + targets.cup_fence_radius_m * math.cos(ang),
                        cy_f + targets.cup_fence_radius_m * math.sin(ang),
                        z_target_m=z_f,
                    )
                    pts_uv.append([int(round(fu)), int(round(fv))])
                except ValueError:
                    pass
            if len(pts_uv) >= 8:
                ring_color = (0, 0, 255) if fence_status == "BLOCKED" else (0, 80, 255)
                cv2.polylines(annotated, [np.array(pts_uv, dtype=np.int32)], True, ring_color, 2)
        except (TypeError, ValueError, AttributeError):
            pass

    if action.cup_point is not None:
        u_cup, v_cup = norm_yx_to_pixel(action.cup_point, width_px, height_px)
        cv2.circle(annotated, (int(u_cup), int(v_cup)), 12, (255, 165, 0), 2)
        cup_tag = f"{idx}:cup" + (f" [{fence_status}]" if fence_status else "")
        cv2.putText(
            annotated,
            cup_tag,
            (int(u_cup) + 12, int(v_cup)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255) if fence_status == "BLOCKED" else (255, 165, 0),
            2,
        )


def mark_rejected_pick_overlay(
    image: Any,
    action: PickDropAction,
    width_px: int,
    height_px: int,
    label: str = "SKIP",
) -> None:
    """Cross out a rejected pick_box with a bold red X so replanning and debug views skip it."""
    u0, v0, u1, v1 = norm_box_to_pixels(action.pick_box, width_px, height_px)
    x0, y0 = max(0, int(round(u0)) - 4), max(0, int(round(v0)) - 4)
    x1, y1 = min(width_px - 1, int(round(u1)) + 4), min(height_px - 1, int(round(v1)) + 4)
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 255), 2)
    cv2.line(image, (x0, y0), (x1, y1), (0, 0, 255), 3)
    cv2.line(image, (x0, y1), (x1, y0), (0, 0, 255), 3)
    cv2.putText(
        image,
        label,
        (x0, max(16, y0 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2,
    )


def resolve_action_contact_cfg(
    contact_cfg: dict[str, Any] | None,
    item_type: str,
    mode: str = "toy",
) -> dict[str, Any] | None:
    """Resolve STS3215 tactile contact parameters for one item_type (mode kept for signature compatibility)."""
    del mode
    if not contact_cfg or not contact_cfg.get("enabled", False):
        return None
    if item_type == "marshmallow":
        soft_cfg = contact_cfg.get("toy_soft_profile") or {}
        if soft_cfg.get("enabled", False):
            return {**contact_cfg, **soft_cfg, "enabled": True}
    apply_types = contact_cfg.get("item_types")
    if not apply_types or item_type in apply_types:
        return {**contact_cfg, "enabled": True}
    return None


def save_debug_overlay(annotated: Any, path: str | Path = "data/last_plan_debug.png") -> None:
    """Save an annotated planning image, creating parent directories if needed."""
    debug_path = Path(path)
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_path), annotated)
