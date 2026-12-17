"""Local OpenCV wrist-camera visual fine-centering and pre-lift grip verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class WristTargetDetection:
    """Result of local OpenCV target localization between open gripper jaws."""

    found: bool
    centroid_uv: tuple[float, float] | None
    offset_grip_m: tuple[float, float]
    area_px: float
    reason: str


@dataclass(frozen=True)
class WristGripCheck:
    """Result of local OpenCV closed-jaw pocket occupancy check."""

    occupied: bool
    fill_ratio: float
    mean_diff: float
    reason: str


def _cfg_dict(cfg_or_ws: dict[str, Any]) -> dict[str, Any]:
    if "wrist_servo" in cfg_or_ws:
        return dict(cfg_or_ws.get("wrist_servo") or {})
    ws = cfg_or_ws.get("workspace")
    if isinstance(ws, dict) and "wrist_servo" in ws:
        return dict(ws.get("wrist_servo") or {})
    return dict(cfg_or_ws)


def resolve_wrist_servo_cfg(cfg_or_ws: dict[str, Any], pitch_deg: float = -90.0) -> dict[str, Any]:
    """Return active wrist_servo config, merging `pitched_20` overrides when pitched near -20 deg."""
    scfg = _cfg_dict(cfg_or_ws)
    if pitch_deg > -89.9:
        p20 = scfg.get("pitched_20")
        if isinstance(p20, dict) and bool(p20.get("enabled", True)):
            return {**scfg, **p20}
    return scfg


def _suppress_jaw_corners(mask: np.ndarray, pinch_u_rel: float, h: int, w: int) -> None:
    """Zero out bottom-left and bottom-right dark TPU jaw regions inside an ROI."""
    jaw_y0 = int(h * 0.58)
    left_x1 = max(0, int(pinch_u_rel - w * 0.25))
    right_x0 = min(w, int(pinch_u_rel + w * 0.25))
    mask[jaw_y0:, :left_x1] = 0
    mask[jaw_y0:, right_x0:] = 0


def pixel_offset_to_grip_m(
    du_px: float,
    dv_px: float,
    servo_cfg: dict[str, Any],
) -> tuple[float, float]:
    """Convert wrist-image pixel offset `(u - pinch_u, v - pinch_v)` to gripper `(dx, dy)` meters."""
    mm_per_px = float(servo_cfg.get("mm_per_px", 0.25))
    u_vec = servo_cfg.get("u_axis_to_grip", [0.0, -1.0])
    v_vec = servo_cfg.get("v_axis_to_grip", [-1.0, 0.0])
    dx_mm = (du_px * float(u_vec[0]) + dv_px * float(v_vec[0])) * mm_per_px
    dy_mm = (du_px * float(u_vec[1]) + dv_px * float(v_vec[1])) * mm_per_px
    return dx_mm / 1000.0, dy_mm / 1000.0


def grip_delta_to_base_xy(
    dx_grip_m: float,
    dy_grip_m: float,
    pan_rad: float,
    wrist_roll_deg: float,
    kin_cfg: dict[str, Any] | None = None,
    toy_cfg: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """Rotate a local gripper-frame XY correction into SO-101 base-frame `(dx, dy)` meters.

    `wrist_roll_deg` uses `SO101Kinematics` raw CW convention (`+roll_deg` rotates CW when
    viewed from above), so physical CCW rotation relative to the forearm is `-wrist_roll_deg`.
    """
    _ = (kin_cfg, toy_cfg)
    world_angle = pan_rad - math.radians(wrist_roll_deg)
    ca, sa = math.cos(world_angle), math.sin(world_angle)
    dx_base = dx_grip_m * ca - dy_grip_m * sa
    dy_base = dx_grip_m * sa + dy_grip_m * ca
    return float(dx_base), float(dy_base)


def detect_target_in_wrist_frame(
    frame_bgr: np.ndarray,
    cfg_or_ws: dict[str, Any],
    pitch_deg: float = -90.0,
    prefer_bright: bool = False,
) -> tuple[WristTargetDetection, np.ndarray]:
    """Locate the target blob near the open jaw pinch center using local Lab color contrast."""
    scfg = resolve_wrist_servo_cfg(cfg_or_ws, pitch_deg=pitch_deg)
    h_img, w_img = frame_bgr.shape[:2]
    pinch_u, pinch_v = [float(x) for x in scfg.get("pinch_uv", [w_img * 0.53, h_img * 0.66])]
    rx, ry = [int(x) for x in scfg.get("roi_radius_px", [130, 115])]

    x0 = max(0, int(round(pinch_u - rx)))
    x1 = min(w_img, int(round(pinch_u + rx)))
    y0 = max(0, int(round(pinch_v - ry)))
    y1 = min(h_img, int(round(pinch_v + ry)))

    vis = frame_bgr.copy()
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 200, 0), 1)
    cv2.drawMarker(vis, (int(round(pinch_u)), int(round(pinch_v))), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
        return WristTargetDetection(False, None, (0.0, 0.0), 0.0, "empty_roi"), vis

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    ignore_dark = bool(scfg.get("ignore_dark_jaws", False))
    jaw_dark_l = float(scfg.get("jaw_dark_l_max", 55.0))
    use_bright = prefer_bright or bool(scfg.get("prefer_bright_target", False))
    # Exclude dark TPU jaws/shadows from background median when bright/non-dark background dominates
    if ignore_dark or use_bright:
        non_dark = lab[lab[..., 0] >= jaw_dark_l]
        if len(non_dark) >= int(0.35 * lab.shape[0] * lab.shape[1]):
            if use_bright:
                # In bright-target mode, anchor bg_lab on the unshadowed mat band (~65th percentile L)
                # so cast jaw shadows occupying 35-50% of the ROI never pull bg_l down and turn sunlit mat into a false blob
                l65 = float(np.percentile(non_dark[:, 0], 65.0))
                unshadowed = non_dark[np.abs(non_dark[:, 0] - l65) <= 10.0]
                bg_lab = np.median(unshadowed, axis=0) if len(unshadowed) >= 30 else np.median(non_dark, axis=0)
            else:
                bg_lab = np.median(non_dark, axis=0)
        else:
            bg_lab = np.median(lab.reshape(-1, 3), axis=0)
    else:
        bg_lab = np.median(lab.reshape(-1, 3), axis=0)
    diff = lab - bg_lab
    chroma_dist = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
    dist = np.sqrt(diff[..., 0] ** 2 + 1.4 * (diff[..., 1] ** 2 + diff[..., 2] ** 2))
    # Reject cast shadows on the mat (noticeably darker L with minimal chroma change)
    shadow_l_max = float(scfg.get("shadow_dark_l_min", 55.0))
    is_shadow = (diff[..., 0] < -8.0) & (chroma_dist < 14.0) & (lab[..., 0] > shadow_l_max)
    dist = np.where(is_shadow, 0.0, dist)
    if ignore_dark:
        dist = np.where(lab[..., 0] < jaw_dark_l, 0.0, dist)
    if use_bright:
        # Suppress dark cast shadows, zone/margin borders, and highly saturated mat stripes while keeping bright treats.
        # and highly saturated areas while still keeping mild jaw-shaded white marshmallows (L >= bg_l - 8).
        chroma_neutral = np.sqrt((lab[..., 1] - 128.0) ** 2 + (lab[..., 2] - 128.0) ** 2)
        bg_l = float(bg_lab[0])
        is_colored_mat = (lab[..., 0] < bg_l - 8.0) | (chroma_neutral > float(scfg.get("bright_max_chroma", 24.0)))
        dist = np.where(is_colored_mat, 0.0, dist)

    # Suppress dark TPU jaw tips unless the object itself is dark in the central channel
    min_thresh = float(scfg.get("lab_contrast_min", 18.0))
    norm_u8 = np.clip(dist * 3.0, 0, 255).astype(np.uint8)
    otsu_val, mask = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    effective = max(min_thresh * 3.0, float(otsu_val))
    mask = np.where(norm_u8 >= effective, 255, 0).astype(np.uint8)

    rh, rw = mask.shape
    if not ignore_dark:
        _suppress_jaw_corners(mask, pinch_u - x0, rh, rw)

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(scfg.get("min_blob_area_px", 160.0))
    max_area = float(scfg.get("max_blob_area_px", (rw * rh) * 0.45))

    best: tuple[float, float, float, float, Any] | None = None
    pu_rel, pv_rel = pinch_u - x0, pinch_v - y0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        _, _, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 4.5:  # Reject thin mat borders/rulers rather than compact tabletop objects
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        cu = m["m10"] / m["m00"]
        cv_ = m["m01"] / m["m00"]
        # Favor compact foreground blobs close to the expected pinch center
        d = math.hypot(cu - pu_rel, cv_ - pv_rel)
        score = d - 0.02 * math.sqrt(area)
        if best is None or score < best[0]:
            best = (score, cu, cv_, area, cnt)

    if best is None:
        return WristTargetDetection(False, None, (0.0, 0.0), 0.0, "no_target_blob"), vis

    _, cu_rel, cv_rel, area, cnt = best
    cu_abs = float(x0 + cu_rel)
    cv_abs = float(y0 + cv_rel)
    dx_grip_m, dy_grip_m = pixel_offset_to_grip_m(cu_abs - pinch_u, cv_abs - pinch_v, scfg)

    shifted = cnt + np.array([[[x0, y0]]], dtype=np.int32)
    cv2.drawContours(vis, [shifted], -1, (0, 255, 0), 2)
    cv2.circle(vis, (int(round(cu_abs)), int(round(cv_abs))), 5, (0, 0, 255), -1)
    cv2.arrowedLine(
        vis,
        (int(round(pinch_u)), int(round(pinch_v))),
        (int(round(cu_abs)), int(round(cv_abs))),
        (0, 255, 0),
        2,
    )
    return (
        WristTargetDetection(
            found=True,
            centroid_uv=(cu_abs, cv_abs),
            offset_grip_m=(dx_grip_m, dy_grip_m),
            area_px=area,
            reason="ok",
        ),
        vis,
    )


def check_pocket_occupied(
    closed_bgr: np.ndarray,
    cfg_or_ws: dict[str, Any],
    reference_open_bgr: np.ndarray | None = None,
    pitch_deg: float = -90.0,
    prefer_bright: bool = False,
) -> tuple[WristGripCheck, np.ndarray]:
    """Check locally whether an object fills the central jaw-tip pocket after grasping."""
    scfg = resolve_wrist_servo_cfg(cfg_or_ws, pitch_deg=pitch_deg)
    h_img, w_img = closed_bgr.shape[:2]
    pinch_u, pinch_v = [float(x) for x in scfg.get("pocket_uv", scfg.get("pinch_uv", [w_img * 0.53, h_img * 0.66]))]
    pw, ph = [int(x) for x in scfg.get("pocket_half_size_px", [36, 42])]

    x0 = max(0, int(round(pinch_u - pw)))
    x1 = min(w_img, int(round(pinch_u + pw)))
    y0 = max(0, int(round(pinch_v - ph)))
    y1 = min(h_img, int(round(pinch_v + ph)))

    vis = closed_bgr.copy()
    pocket = closed_bgr[y0:y1, x0:x1]
    if pocket.size == 0:
        return WristGripCheck(True, 1.0, 0.0, "empty_roi_skip"), vis

    # Compare central pocket against outer tabletop background strip (and optional open-jaw baseline)
    pocket_lab = cv2.cvtColor(pocket, cv2.COLOR_BGR2LAB).astype(np.float32)
    full_lab = cv2.cvtColor(closed_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_strip = full_lab[max(0, y0 - 45) : max(10, y0 - 15), x0:x1, :]
    if bg_strip.size >= 30:
        bg_lab = np.median(bg_strip.reshape(-1, 3), axis=0)
    else:
        bg_lab = np.median(pocket_lab.reshape(-1, 3), axis=0)

    diff_bg = np.sqrt(np.sum((pocket_lab - bg_lab) ** 2, axis=2))
    fg_mask = diff_bg >= float(scfg.get("pocket_contrast_min", 20.0))

    mean_ref_diff = 0.0
    if reference_open_bgr is not None and reference_open_bgr.shape == closed_bgr.shape:
        ref_lab = cv2.cvtColor(reference_open_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
        mean_ref_diff = float(np.mean(np.sqrt(np.sum((pocket_lab - ref_lab) ** 2, axis=2))))

    # Exclude dark TPU outer edge strips while keeping central object fill
    l_chan = pocket_lab[..., 0]
    thresh = float(scfg.get("pocket_fill_threshold", 0.14))
    if prefer_bright or bool(scfg.get("prefer_bright_target", False)):
        # Bright-target mode: examine the inner pocket core (avoiding the top open-tip mat sliver).
        # an empty closed pocket is dark TPU (L<55) with at most narrow edge glare, whereas a held
        # white marshmallow fills the gap solidly even when shaded (L~65-125).
        ph_i, pw_i = pocket.shape[:2]
        lw_i = max(1, int(pw_i * 0.25))
        rw_i0 = min(pw_i - 1, int(pw_i * 0.75))
        outer_dark = 0.5 * (
            float(np.mean(pocket_lab[:, :lw_i, 0] < 60.0))
            + float(np.mean(pocket_lab[:, rw_i0:, 0] < 60.0))
        )
        r0, r1 = int(ph_i * 0.20), max(int(ph_i * 0.20) + 4, int(ph_i * 0.90))
        c0, c1 = int(pw_i * 0.28), max(int(pw_i * 0.28) + 4, int(pw_i * 0.72))
        core = pocket_lab[r0:r1, c0:c1, :]
        core_l = core[..., 0]
        chroma_c = np.sqrt((core[..., 1] - 128.0) ** 2 + (core[..., 2] - 128.0) ** 2)
        if outer_dark >= 0.25:
            # Closed dark TPU pads flank the pocket: do not let bg_strip subtract a tall/sideways treat from itself
            core_fg = np.ones(core_l.shape, dtype=bool)
        else:
            core_fg = fg_mask[r0:r1, c0:c1] | ((core_l >= 195.0) & (chroma_c <= 20.0))
        base_min_fill_l = float(scfg.get("pocket_shaded_l_min", 62.0))
        low_light_ref_l = float(scfg.get("pocket_low_light_ref_l", 60.0))
        low_light_floor_l = float(scfg.get("pocket_low_light_l_floor", 32.0))
        frame_mean_l = float(np.mean(full_lab[..., 0]))
        if low_light_ref_l > 0.0 and frame_mean_l < low_light_ref_l:
            min_fill_l = max(
                min(low_light_floor_l, base_min_fill_l),
                base_min_fill_l * (frame_mean_l / low_light_ref_l),
            )
        else:
            min_fill_l = base_min_fill_l
        # Lift threshold above the surrounding dark mat in bright daylight so an empty jaw gap stays EMPTY
        sy0 = max(0, y0 - 70)
        sy1 = min(h_img, max(sy0 + 10, y0 - 20))
        side_strips = (
            full_lab[sy0:sy1, max(0, x0 - 120) : max(1, x0 - 40), 0],
            full_lab[sy0:sy1, min(w_img - 1, x1 + 40) : min(w_img, x1 + 120), 0],
        )
        side_meds = [float(np.median(s)) for s in side_strips if s.size >= 30]
        if side_meds:
            mat_l = min(side_meds)
            dark_mat_max_l = float(scfg.get("pocket_dark_mat_max_l", 115.0))
            mat_l_margin = float(scfg.get("pocket_mat_l_margin", 24.0))
            if mat_l < dark_mat_max_l:
                min_fill_l = max(min_fill_l, mat_l + mat_l_margin)
        chroma_max = float(scfg.get("pocket_chroma_max", 14.0))
        fill_ratio = float(np.mean(core_fg & (core_l >= min_fill_l) & (chroma_c <= chroma_max)))
        thresh = max(thresh, 0.45)
    else:
        center_w = max(8, int(pocket.shape[1] * 0.55))
        cx0 = (pocket.shape[1] - center_w) // 2
        center_fg = fg_mask[:, cx0 : cx0 + center_w]
        center_non_jaw = l_chan[:, cx0 : cx0 + center_w] > float(scfg.get("jaw_dark_l_max", 45.0))
        fill_ratio = float(np.mean(center_fg & center_non_jaw))

    occupied = fill_ratio >= thresh
    color = (0, 220, 0) if occupied else (0, 0, 255)
    cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
    cv2.putText(
        vis,
        f"{'HOLD' if occupied else 'EMPTY'} fill={fill_ratio:.2f}",
        (x0, max(18, y0 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )
    return WristGripCheck(occupied, fill_ratio, mean_ref_diff, "ok"), vis


def save_pocket_debug_image(
    debug_dir: Path,
    vis_bgr: np.ndarray,
    *,
    occupied: bool,
    fill_ratio: float,
    max_history: int = 100,
) -> Path | None:
    """Write latest `wrist_pocket_debug.jpg` and keep a rolling archive of `max_history` images."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / "wrist_pocket_debug.jpg"), vis_bgr)
    if max_history <= 0:
        return None

    hist_dir = debug_dir / "pocket_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    verdict = "HOLD" if occupied else "EMPTY"
    base = f"{stamp}_{verdict}_fill{fill_ratio:.2f}"
    out_path = hist_dir / f"{base}.jpg"
    suffix = 1
    while out_path.exists():
        out_path = hist_dir / f"{base}_{suffix}.jpg"
        suffix += 1
    cv2.imwrite(str(out_path), vis_bgr)

    hist_files = sorted(hist_dir.glob("*.jpg"))
    if len(hist_files) > max_history:
        for old_path in hist_files[:-max_history]:
            old_path.unlink(missing_ok=True)
    return out_path
