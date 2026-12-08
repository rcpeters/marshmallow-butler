"""Generate WORKSPACE_PRINT.pdf: true-scale 6-sheet (2x3 Landscape 8.5x11) calibration mat."""

from __future__ import annotations

import argparse
import math
import re
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import load_hardware_config
from src.skills.calibration import MatCalibration, solve_homography_from_points
from src.skills.ik_controller import (
    SO101Kinematics,
    _try_solve_ik_within_limits,
    parse_joint_limits,
)

PT_PER_MM = 72.0 / 25.4
PAGE_W_PT = 11.0 * 72.0   # 792.0 pt (US Letter Landscape)
PAGE_H_PT = 8.5 * 72.0    # 612.0 pt
MARGIN_PT = 0.5 * 72.0    # 36.0 pt (0.5 in)
TILE_W_MM = 10.0 * 25.4   # 254.0 mm
TILE_H_MM = 7.5 * 25.4    # 190.5 mm
GRID_COLS = 3
GRID_ROWS = 2
CANVAS_W_MM = GRID_COLS * TILE_W_MM  # 762.0 mm (y in [-381, +381] mm)
CANVAS_H_MM = GRID_ROWS * TILE_H_MM  # 381.0 mm
X_MIN_MM = -75.0                      # +X extends to +306.0 mm (covers back of SO-101 base foot)

MAT_457X762_WIDTH_MM = 762.0
MAT_457X762_HEIGHT_MM = 457.0
MAT_457X762_GRID_ROWS = 3
MAT_457X762_TILE_H_MM = MAT_457X762_HEIGHT_MM / MAT_457X762_GRID_ROWS  # 152.333... mm (6.0 in)
MAT_457X762_X_MIN_MM = -61.2  # 0 mm rear clearance behind CAD base foot (extends to +395.8 mm)

# Exact 1:1 CAD outer foot silhouette (base_so101_v2.stl) in mm relative to shoulder_pan (0, 0)
_FOOT_HALF_MM: tuple[tuple[float, float], ...] = (
    (-61.2, 41.4),
    (-60.0, 43.0),
    (-45.5, 43.3),
    (-24.4, 55.5),
    (-14.4, 55.5),
    (24.8, 33.0),
    (25.8, 31.3),
    (25.8, 24.3),
    (24.9, 22.8),
    (3.8, 10.5),
    (-17.2, 10.5),
    (-19.2, 9.1),
    (-25.2, 9.1),
    (-32.1, 13.9),
    (-34.6, 13.5),
    (-36.4, 10.8),
)
SO101_BASE_FOOTPRINT_MM: tuple[tuple[float, float], ...] = _FOOT_HALF_MM + tuple(
    (x, -y) for x, y in reversed(_FOOT_HALF_MM)
)

DEFAULT_PRINT_MARKERS: dict[int, tuple[float, float]] = {
    1: (0.04, 0.30),    # Near-left, just outside x~0 edge of reachable zone
    2: (0.04, -0.30),   # Near-right, just outside x~0 edge of reachable zone
    3: (0.26, 0.22),    # Far-left, outside 20-zone/90-20-zone reachable area (unsplit by tile seam)
    4: (0.26, -0.22),   # Far-right, outside 20-zone/90-20-zone reachable area (unsplit by tile seam)
    5: (0.26, 0.34),    # Mid-left outer border (extra distortion/occlusion anchor)
    6: (0.26, -0.34),   # Mid-right outer border (extra distortion/occlusion anchor)
}
EXTENDED_PRINT_MARKERS: dict[int, tuple[float, float]] = {
    1: (0.04, 0.30),    # Near-left
    2: (0.04, -0.30),   # Near-right
    3: (0.40, 0.22),    # Extended far-left for 3-row (~42cm pitched reach) mat
    4: (0.40, -0.22),   # Extended far-right for 3-row (~42cm pitched reach) mat
    5: (0.26, 0.34),    # Mid-left outer border (outside 42cm zone, unsplit by tile seam)
    6: (0.26, -0.34),   # Mid-right outer border (outside 42cm zone, unsplit by tile seam)
}
MAT_457X762_PRINT_MARKERS: dict[int, tuple[float, float]] = {
    1: (0.040, 0.300),   # Row 3 near-left
    2: (0.040, -0.300),  # Row 3 near-right
    3: (0.355, 0.240),   # Row 1 far-left (outside 42cm zone)
    4: (0.355, -0.240),  # Row 1 far-right (outside 42cm zone)
    5: (0.170, 0.345),   # Row 2 mid-left outer border
    6: (0.170, -0.345),  # Row 2 mid-right outer border
}


def compute_x_pos_reach_polygon(
    kin_cfg: dict[str, Any],
    z_m: float,
    num_angles: int = 181,
) -> list[tuple[float, float]]:
    """Compute the x >= 0 closed boundary polygon [(x_m, y_m), ...] reachable at height `z_m`."""
    ik = SO101Kinematics(kin_cfg)
    dz = z_m + ik.wrist_to_tip_m - ik.base_height_m
    span_max = ik.upper_arm_m + ik.forearm_m - 1e-4
    span_min = abs(ik.upper_arm_m - ik.forearm_m) + 1e-4
    if abs(dz) >= span_max:
        return []

    r_wrist_max = math.sqrt(span_max * span_max - dz * dz)
    r_max = min(ik.r_max, ik.shoulder_offset_x_m + r_wrist_max)

    if abs(dz) < span_min:
        r_wrist_min = math.sqrt(span_min * span_min - dz * dz)
        r_min = max(ik.r_min, ik.shoulder_offset_x_m + r_wrist_min)
    else:
        r_min = ik.r_min

    if r_max <= r_min:
        return []

    pan_lo, pan_hi = -90.0, 90.0
    angles = np.linspace(math.radians(pan_lo), math.radians(pan_hi), num_angles)
    outer = [(r_max * math.cos(a), r_max * math.sin(a)) for a in angles]
    inner = [(r_min * math.cos(a), r_min * math.sin(a)) for a in reversed(angles)]
    return outer + inner


def compute_pitched_reach_polygon(
    kin_cfg: dict[str, Any],
    ws_cfg: dict[str, Any],
    arm_cfg: dict[str, Any] | None = None,
    z_m: float = 0.0,
    num_angles: int = 181,
) -> list[tuple[float, float]]:
    """Compute the outer x >= 0 pitched-reach boundary [(x_m, y_m), ...] within joint limits."""
    pitched_cfg = ws_cfg.get("pitched_reach") or {}
    if not pitched_cfg.get("enabled", False):
        return []
    ik = SO101Kinematics(kin_cfg)
    limits = parse_joint_limits(arm_cfg)
    min_pitch = float(pitched_cfg.get("min_pitch_deg", -25.0))
    min_wrist_z = float(pitched_cfg.get("min_wrist_z_m", 0.055))
    z_eval = max(float(z_m), ik.min_z)

    fallback_pitch = pitched_cfg.get("fallback_pitch_deg")
    if fallback_pitch is not None:
        pitch_list = [float(fallback_pitch)]
    else:
        pitch_list = []
        p = -85.0
        while p <= min_pitch + 1e-6:
            pitch_list.append(p)
            p += 2.5

    best_r = 0.0
    for p in pitch_list:
        p_rad = math.radians(p)
        z_wrist = z_eval - ik.wrist_to_tip_m * math.sin(p_rad)
        if z_wrist >= min_wrist_z:
            dz = z_wrist - ik.base_height_m
            span = ik.upper_arm_m + ik.forearm_m - 0.002
            if abs(dz) < span:
                r_max_p = min(
                    ik.r_max,
                    ik.shoulder_offset_x_m + ik.wrist_to_tip_m * math.cos(p_rad) + math.sqrt(span * span - dz * dz),
                )
                for step in range(12):
                    r_try = r_max_p - step * 0.004
                    if r_try < ik.r_min:
                        break
                    if _try_solve_ik_within_limits(
                        ik, (r_try, 0.0, z_eval), 50.0, 0.0, p, limits, min_wrist_z_m=min_wrist_z
                    ) is not None:
                        best_r = max(best_r, r_try)
                        break

    if best_r <= ik.r_min:
        return []
    angles = np.linspace(math.radians(-90.0), math.radians(90.0), num_angles)
    outer = [(best_r * math.cos(a), best_r * math.sin(a)) for a in angles]
    inner = [(ik.r_min * math.cos(a), ik.r_min * math.sin(a)) for a in reversed(angles)]
    return outer + inner


def _canvas_mm(
    x_m: float,
    y_m: float,
    x_min_mm: float = X_MIN_MM,
    canvas_w_mm: float = CANVAS_W_MM,
) -> tuple[float, float]:
    """Map SO-101 base (x_m forward, y_m left) to canvas (right_mm, up_mm)."""
    return (canvas_w_mm * 0.5 - y_m * 1000.0, x_m * 1000.0 - x_min_mm)


def _tile_pt(
    x_m: float,
    y_m: float,
    tile_x0_mm: float,
    tile_y0_mm: float,
    x_min_mm: float = X_MIN_MM,
    margin_x_pt: float = MARGIN_PT,
    margin_y_pt: float = MARGIN_PT,
) -> tuple[float, float]:
    cx, cy = _canvas_mm(x_m, y_m, x_min_mm=x_min_mm)
    return (
        margin_x_pt + (cx - tile_x0_mm) * PT_PER_MM,
        margin_y_pt + (cy - tile_y0_mm) * PT_PER_MM,
    )


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_aruco_gray_bytes(dict_name: str, marker_id: int, size_px: int = 240) -> bytes:
    dict_id = getattr(cv2.aruco, dict_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    img = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    return np.ascontiguousarray(img, dtype=np.uint8).tobytes()


def _update_aruco_markers_in_yaml(config_path: str | Path, markers: dict[int, tuple[float, float]]) -> bool:
    """Update `aruco.corner_markers` entries in `config/hardware.yaml` in-place."""
    path = Path(config_path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    comments = {
        1: "   # Near-left (just outside x~0 edge)",
        2: "   # Near-right (just outside x~0 edge)",
        3: "   # Far-left (outside 20/90-20 reach)",
        4: "   # Far-right (outside 20/90-20 reach)",
        5: "   # Mid-left outer border",
        6: "   # Mid-right outer border",
    }
    in_corners = False
    replaced_block = False
    marker_indent = "    "
    out: list[str] = []
    eol_default = "\r\n" if any(line.endswith("\r\n") for line in lines) else "\n"

    def _emit_markers(indent: str, eol: str) -> list[str]:
        return [
            f"{indent}{mid}: [{mx:.3f}, {my: .3f}]{comments.get(mid, '')}{eol}"
            for mid, (mx, my) in sorted(markers.items())
        ]

    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("#"):
            if stripped == "corner_markers:":
                in_corners = True
                out.append(line)
                continue
            elif in_corners:
                m = re.match(r"^(\s+)(\d+):\s*\[[^\]]*\].*$", line.rstrip("\r\n"))
                if m:
                    marker_indent = m.group(1)
                    if not replaced_block:
                        eol = "\r\n" if line.endswith("\r\n") else eol_default
                        out.extend(_emit_markers(marker_indent, eol))
                        replaced_block = True
                    continue
                elif stripped:
                    if not replaced_block:
                        out.extend(_emit_markers(marker_indent, eol_default))
                        replaced_block = True
                    in_corners = False
        out.append(line)

    if in_corners and not replaced_block:
        out.extend(_emit_markers(marker_indent, eol_default))
        replaced_block = True

    if not replaced_block:
        return False
    path.write_text("".join(out), encoding="utf-8")
    return True


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """Convert '#rrggbb' into PDF 0..1 RGB floats."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _rgb_str(rgb: tuple[float, float, float]) -> str:
    return f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}"


# Mat palette (dark forest greens inside reach, muted dark maroon out-of-bounds/margins)
ZONE_90_RGB = _hex_to_rgb("#162619")
ZONE_90_20_RGB = _hex_to_rgb("#1d2d1f")
ZONE_20_RGB = _hex_to_rgb("#233224")
MARGIN_OOB_RGB = _hex_to_rgb("#462020")


def _build_pdf_document(pages_streams: list[bytes], marker_images: dict[int, tuple[int, bytes]]) -> bytes:
    """Assemble a clean self-contained PDF 1.4 document with FlateDecode streams & XObjects."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_reg_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    xobj_ids: dict[int, int] = {}
    for mid, (side_px, raw_gray) in sorted(marker_images.items()):
        comp = zlib.compress(raw_gray, level=9)
        header = (
            f"<< /Type /XObject /Subtype /Image /Width {side_px} /Height {side_px} "
            f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Interpolate false "
            f"/Filter /FlateDecode /Length {len(comp)} >>\nstream\n"
        ).encode("ascii")
        xobj_ids[mid] = add_obj(header + comp + b"\nendstream")

    xobj_dict = " ".join(f"/M{mid} {obj_id} 0 R" for mid, obj_id in sorted(xobj_ids.items()))
    res_str = (
        f"<< /Font << /F1 {font_reg_id} 0 R /F2 {font_bold_id} 0 R >> "
        f"/XObject << {xobj_dict} >> >>"
    )

    page_ids: list[int] = []
    for raw_stream in pages_streams:
        comp = zlib.compress(raw_stream, level=9)
        c_id = add_obj(
            f"<< /Filter /FlateDecode /Length {len(comp)} >>\nstream\n".encode("ascii")
            + comp
            + b"\nendstream"
        )
        p_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 {PAGE_W_PT:.2f} {PAGE_H_PT:.2f}] "
                f"/Resources {res_str} /Contents {c_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(p_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for idx, obj_body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj_body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def generate_workspace_pdf(
    cfg: dict[str, Any],
    out_path: str | Path = "data/WORKSPACE_PRINT.pdf",
    markers: dict[int, tuple[float, float]] | None = None,
    marker_size_cm: float = 4.5,
    quiet_border_cm: float = 0.6,
    grid_rows: int = GRID_ROWS,
    tile_h_mm: float = TILE_H_MM,
    x_min_mm: float = X_MIN_MM,
    preset: str | None = None,
) -> Path:
    """Render the tiled 8.5x11 Landscape workspace mat PDF (`grid_rows` x 3) and return its path."""
    kin = cfg["kinematics"]
    ws = cfg["workspace"]
    dict_name = str(cfg.get("aruco", {}).get("dictionary", "DICT_4X4_50"))
    if preset == "457x762":
        rows = MAT_457X762_GRID_ROWS
        tile_h_mm = MAT_457X762_TILE_H_MM
        x_min_mm = MAT_457X762_X_MIN_MM
        marker_map = markers or dict(MAT_457X762_PRINT_MARKERS)
    else:
        rows = max(2, int(grid_rows))
        marker_map = markers or dict(EXTENDED_PRINT_MARKERS if rows >= 3 else DEFAULT_PRINT_MARKERS)

    pick_poly = compute_x_pos_reach_polygon(kin, z_m=0.0)
    cup_poly = compute_x_pos_reach_polygon(kin, z_m=float(ws["transit_z_m"]))
    pitched_poly = compute_pitched_reach_polygon(kin, ws, cfg.get("arm"), z_m=0.0)
    pitched_r_cm = (max((math.hypot(x, y) for x, y in pitched_poly), default=0.0)) * 100.0
    pitched_cup_poly: list[tuple[float, float]] = []
    pitched_cfg = ws.get("pitched_reach") or {}
    if pitched_cfg.get("enabled", False):
        cup_fb = pitched_cfg.get("cup_fallback_pitch_deg", pitched_cfg.get("fallback_pitch_deg"))
        ws_cup_pitched = {
            **ws,
            "pitched_reach": {
                **pitched_cfg,
                "min_pitch_deg": float(pitched_cfg.get("cup_min_pitch_deg", -35.0)),
                "fallback_pitch_deg": float(cup_fb) if cup_fb is not None else None,
                "min_wrist_z_m": float(ws.get("cup_rim_z_m", 0.088)) + 0.045,
            },
        }
        pitched_cup_poly = compute_pitched_reach_polygon(
            kin, ws_cup_pitched, cfg.get("arm"), z_m=float(ws.get("cup_drop_z_m", 0.102))
        )
    pitched_cup_r_cm = (max((math.hypot(x, y) for x, y in pitched_cup_poly), default=0.0)) * 100.0
    shoulder_offset_x = float(kin.get("shoulder_offset_x_m", 0.0375))
    transit_z_cm = float(ws["transit_z_m"]) * 100.0
    max_canvas_x_m = (x_min_mm + rows * tile_h_mm) / 1000.0
    min_grid_x_mm = int(math.floor(x_min_mm / 50.0)) * 50
    grid_x_max_mm = int(math.ceil(max_canvas_x_m * 1000.0 / 50.0)) * 50 + 50

    side_px = 240
    marker_images = {
        mid: (side_px, _make_aruco_gray_bytes(dict_name, mid, size_px=side_px))
        for mid in sorted(marker_map)
    }

    tile_w_pt = TILE_W_MM * PT_PER_MM
    tile_h_pt = tile_h_mm * PT_PER_MM
    margin_x_pt = MARGIN_PT
    margin_y_pt = MARGIN_PT if abs(tile_h_mm - TILE_H_MM) < 1e-6 else (PAGE_H_PT - tile_h_pt) * 0.5
    marker_pt = marker_size_cm * 10.0 * PT_PER_MM
    quiet_pt = quiet_border_cm * 10.0 * PT_PER_MM
    box_pt = marker_pt + 2.0 * quiet_pt

    pages_streams: list[bytes] = []
    for row in range(rows):
        for col in range(GRID_COLS):
            tile_x0_mm = col * TILE_W_MM
            tile_y0_mm = (rows - 1 - row) * tile_h_mm
            cmds: list[str] = []

            oob_rg = f"{_rgb_str(MARGIN_OOB_RGB)} rg"
            light_gray_rg = "0.78 0.78 0.78 RG"
            white_rgb = (1.0, 1.0, 1.0)

            def pt(x_m: float, y_m: float) -> tuple[float, float]:
                return _tile_pt(
                    x_m,
                    y_m,
                    tile_x0_mm,
                    tile_y0_mm,
                    x_min_mm=x_min_mm,
                    margin_x_pt=margin_x_pt,
                    margin_y_pt=margin_y_pt,
                )

            def draw_text(px: float, py: float, text: str, font: str = "F1", size: float = 9.0, rgb: tuple[float, float, float] = white_rgb) -> None:
                r, g, b = rgb
                cmds.append(f"BT /{font} {size:.1f} Tf {r:.3f} {g:.3f} {b:.3f} rg 1 0 0 1 {px:.2f} {py:.2f} Tm ({_pdf_escape(text)}) Tj ET")

            def draw_circle(cx: float, cy: float, diameter_mm: float, width: float, gray: float) -> None:
                r_pt = (diameter_mm * 0.5) * PT_PER_MM
                k = 0.55228475 * r_pt
                cmds.append(
                    f"{gray:.2f} {gray:.2f} {gray:.2f} RG {width:.2f} w "
                    f"{cx + r_pt:.2f} {cy:.2f} m "
                    f"{cx + r_pt:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r_pt:.2f} {cx:.2f} {cy + r_pt:.2f} c "
                    f"{cx - k:.2f} {cy + r_pt:.2f} {cx - r_pt:.2f} {cy + k:.2f} {cx - r_pt:.2f} {cy:.2f} c "
                    f"{cx - r_pt:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r_pt:.2f} {cx:.2f} {cy - r_pt:.2f} c "
                    f"{cx + k:.2f} {cy - r_pt:.2f} {cx + r_pt:.2f} {cy - k:.2f} {cx + r_pt:.2f} {cy:.2f} c S"
                )

            # Edge-to-edge #462020 out-of-bounds & margin bleed across the full 8.5x11 page
            cmds.append(f"{oob_rg} 0.00 0.00 {PAGE_W_PT:.2f} {PAGE_H_PT:.2f} re f")

            # Clip workspace drawing cleanly inside the inner tile box
            cmds.append("q")
            cmds.append(f"{margin_x_pt:.2f} {margin_y_pt:.2f} {tile_w_pt:.2f} {tile_h_pt:.2f} re W n")

            # Subtle light-gray 5 cm metric background grid across out-of-bounds areas
            cmds.append("0.62 0.62 0.62 RG 0.35 w [] 0 d")
            for xm_mm in range(min_grid_x_mm, grid_x_max_mm, 50):
                p1 = pt(xm_mm / 1000.0, 0.40)
                p2 = pt(xm_mm / 1000.0, -0.40)
                cmds.append(f"{p1[0]:.2f} {p1[1]:.2f} m {p2[0]:.2f} {p2[1]:.2f} l S")
            grid_y_start_m = x_min_mm / 1000.0 - 0.005
            for ym_mm in range(-350, 400, 50):
                p1 = pt(grid_y_start_m, ym_mm / 1000.0)
                p2 = pt(max_canvas_x_m + 0.02, ym_mm / 1000.0)
                cmds.append(f"{p1[0]:.2f} {p1[1]:.2f} m {p2[0]:.2f} {p2[1]:.2f} l S")

            # #462020 fill inside < 12 cm keep-out semicircle with light-gray arc border
            r_min_m = float(kin.get("workspace_radius_min_m", 0.12))
            inner_arc = np.linspace(math.radians(-90.0), math.radians(90.0), 91)
            inner_poly = [(r_min_m * math.cos(a), r_min_m * math.sin(a)) for a in inner_arc] + [(0.0, r_min_m), (0.0, -r_min_m)]
            cmds.append(f"{oob_rg} {light_gray_rg} 0.8 w [] 0 d")
            p0_in = pt(*inner_poly[0])
            cmds.append(f"{p0_in[0]:.2f} {p0_in[1]:.2f} m")
            for vx, vy in inner_poly[1:]:
                ipx, ipy = pt(vx, vy)
                cmds.append(f"{ipx:.2f} {ipy:.2f} l")
            cmds.append("h B [] 0 d")

            # SO-101 base foot 1:1 CAD silhouette around Motor 1 pan horn (0, 0)
            cmds.append(f"{oob_rg} {light_gray_rg} 1.3 w [] 0 d")
            fp0 = pt(SO101_BASE_FOOTPRINT_MM[0][0] / 1000.0, SO101_BASE_FOOTPRINT_MM[0][1] / 1000.0)
            cmds.append(f"{fp0[0]:.2f} {fp0[1]:.2f} m")
            for fx_mm, fy_mm in SO101_BASE_FOOTPRINT_MM[1:]:
                fpx, fpy = pt(fx_mm / 1000.0, fy_mm / 1000.0)
                cmds.append(f"{fpx:.2f} {fpy:.2f} l")
            cmds.append("h B")
            if x_min_mm > -66.0:
                flx, fly = pt(-0.048, -0.062)
            else:
                flx, fly = pt(-0.068, 0.044)
            draw_text(flx, fly, "SO-101 ARM FOOT OUTLINE (1:1 CAD)", font="F2", size=7.5, rgb=white_rgb)

            # X = 0 dashed light-gray baseline across table (broken around the SO-101 base foot)
            gap_y_m = 0.058
            x0_ll, x0_lr = pt(0.0, 0.40), pt(0.0, gap_y_m)
            x0_rl, x0_rr = pt(0.0, -gap_y_m), pt(0.0, -0.40)
            cmds.append(f"{light_gray_rg} 0.9 w [4 3] 0 d {x0_ll[0]:.2f} {x0_ll[1]:.2f} m {x0_lr[0]:.2f} {x0_lr[1]:.2f} l S")
            cmds.append(f"{x0_rl[0]:.2f} {x0_rl[1]:.2f} m {x0_rr[0]:.2f} {x0_rr[1]:.2f} l S [] 0 d")

            def fill_poly(poly: list[tuple[float, float]], style_cmd: str) -> None:
                cmds.append(style_cmd)
                p0 = pt(*poly[0])
                cmds.append(f"{p0[0]:.2f} {p0[1]:.2f} m")
                for vx, vy in poly[1:]:
                    px, py = pt(vx, vy)
                    cmds.append(f"{px:.2f} {py:.2f} l")
                cmds.append("h B [] 0 d")

            # Outer 20 zone (#233224, <= ~42 cm -20 deg pick with roll=0)
            if pitched_poly:
                fill_poly(pitched_poly, f"{_rgb_str(ZONE_20_RGB)} rg {light_gray_rg} 1.4 w [8 5] 0 d")

            # Mid 90/20 zone (#1d2d1f, -90 deg pick / -20 deg cup drop)
            if pick_poly:
                fill_poly(pick_poly, f"{_rgb_str(ZONE_90_20_RGB)} rg {light_gray_rg} 1.6 w [] 0 d")

            # Inner 90 zone (#162619, cup-safe -90 transit height z = transit_z_m AND z = 0.0 m)
            if cup_poly:
                fill_poly(cup_poly, f"{_rgb_str(ZONE_90_RGB)} rg {light_gray_rg} 1.6 w [6 4] 0 d")

            # Light-gray radial guide rays from (0, 0) every 30 deg & 10 cm dashed arcs
            ray_angles_deg = (-90, -60, -30, 0, 30, 60, 90)
            max_ray_r_m = 0.47 if rows >= 3 else 0.36
            cmds.append(f"{light_gray_rg} 0.75 w [] 0 d")
            for ang_deg in ray_angles_deg:
                ang_rad = math.radians(ang_deg)
                r0_x, r0_y = pt(0.062 * math.cos(ang_rad), 0.062 * math.sin(ang_rad))
                r1_x, r1_y = pt(max_ray_r_m * math.cos(ang_rad), max_ray_r_m * math.sin(ang_rad))
                cmds.append(f"{r0_x:.2f} {r0_y:.2f} m {r1_x:.2f} {r1_y:.2f} l S")

            cmds.append(f"{light_gray_rg} 0.75 w [3 3] 0 d")
            tick_radii_m = (0.10, 0.20, 0.30, 0.40) if rows >= 3 else (0.10, 0.20, 0.30)
            arc_angles = np.linspace(math.radians(-90.0), math.radians(90.0), 121)
            for rad_m in tick_radii_m:
                p_arc0 = pt(rad_m * math.cos(arc_angles[0]), rad_m * math.sin(arc_angles[0]))
                cmds.append(f"{p_arc0[0]:.2f} {p_arc0[1]:.2f} m")
                for a in arc_angles[1:]:
                    pa = pt(rad_m * math.cos(a), rad_m * math.sin(a))
                    cmds.append(f"{pa[0]:.2f} {pa[1]:.2f} l")
                cmds.append("S")
            cmds.append("[] 0 d")

            tick_half_m = 0.0045
            for rad_m in tick_radii_m:
                for ang_deg in ray_angles_deg:
                    ang_rad = math.radians(ang_deg)
                    tx_m = rad_m * math.cos(ang_rad)
                    ty_m = rad_m * math.sin(ang_rad)
                    if abs(ty_m) > 0.372 or tx_m > max_canvas_x_m - 0.012:
                        continue
                    ux, uy = math.cos(ang_rad), math.sin(ang_rad)
                    vx, vy = -uy, ux
                    p_t1 = pt(tx_m - tick_half_m * vx, ty_m - tick_half_m * vy)
                    p_t2 = pt(tx_m + tick_half_m * vx, ty_m + tick_half_m * vy)
                    p_r1 = pt(tx_m - tick_half_m * ux, ty_m - tick_half_m * uy)
                    p_r2 = pt(tx_m + tick_half_m * ux, ty_m + tick_half_m * uy)
                    cmds.append(f"1.00 1.00 1.00 RG 1.15 w {p_t1[0]:.2f} {p_t1[1]:.2f} m {p_t2[0]:.2f} {p_t2[1]:.2f} l S")
                    cmds.append(f"{p_r1[0]:.2f} {p_r1[1]:.2f} m {p_r2[0]:.2f} {p_r2[1]:.2f} l S")
                    lx_pt, ly_pt = pt(tx_m, ty_m)
                    y_off_pt = 6.0 if ang_deg != 90 and ang_deg != -90 else 5.0
                    x_off_pt = 4.0 if ang_deg <= 0 else -64.0
                    if ang_deg == 90:
                        x_off_pt = 4.0
                    elif ang_deg == -90:
                        x_off_pt = -68.0
                    draw_text(
                        lx_pt + x_off_pt,
                        ly_pt + y_off_pt,
                        f"{int(round(rad_m * 100))}cm: ({tx_m:.3f},{ty_m:+.3f})",
                        font="F1",
                        size=6.5,
                        rgb=white_rgb,
                    )

            for ang_deg in ray_angles_deg:
                ang_rad = math.radians(ang_deg)
                lbl_r = min(max_ray_r_m - 0.025, 0.355 if abs(ang_deg) == 90 else (0.415 if abs(ang_deg) == 60 else 0.455))
                if rows < 3:
                    lbl_r = min(lbl_r, 0.285 if abs(ang_deg) <= 30 else 0.33)
                cos_a = math.cos(ang_rad)
                if cos_a > 1e-6:
                    lbl_r = min(lbl_r, (max_canvas_x_m - 0.018) / cos_a)
                alx, aly = pt(lbl_r * math.cos(ang_rad), lbl_r * math.sin(ang_rad))
                draw_text(
                    alx + (4.0 if ang_deg <= 0 else -24.0),
                    aly + 4.0,
                    f"{ang_deg:+d}deg" if ang_deg != 0 else "0deg",
                    font="F2",
                    size=6.8,
                    rgb=white_rgb,
                )

            # Concentric Motor 1 (shoulder_pan) horn circles (20, 15, 10, 5 mm) + symmetric inner crosshair
            ox, oy = pt(0.0, 0.0)
            cross_r_pt = 10.0 * PT_PER_MM
            cmds.append("1.00 1.00 1.00 RG 0.75 w")
            cmds.append(f"{ox - cross_r_pt:.2f} {oy:.2f} m {ox + cross_r_pt:.2f} {oy:.2f} l S")
            cmds.append(f"{ox:.2f} {oy - cross_r_pt:.2f} m {ox:.2f} {oy + cross_r_pt:.2f} l S")
            for diam_mm, width, gray in ((20.0, 1.2, 1.00), (15.0, 0.8, 0.92), (10.0, 0.7, 0.85), (5.0, 0.6, 0.80)):
                draw_circle(ox, oy, diam_mm, width=width, gray=gray)
            lbl_x, lbl_y = pt(0.0, -0.060)
            cmds.append(f"{light_gray_rg} 0.5 w [2 2] 0 d {ox + cross_r_pt + 2:.2f} {oy:.2f} m {lbl_x - 3:.2f} {lbl_y:.2f} l S [] 0 d")
            draw_text(lbl_x, lbl_y + 5, "MOTOR 1 PAN HORN (0, 0)", font="F2", size=8.0, rgb=white_rgb)
            draw_text(lbl_x, lbl_y - 10, "Rings: 20, 15, 10, 5 mm dia", font="F1", size=7.0, rgb=white_rgb)

            # +X forward arrow starts cleanly outside the 20 mm circle (x = +13 mm) to eliminate crosshair illusion
            ax_start, ay_start = pt(0.013, 0.0)
            ax, ay = pt(shoulder_offset_x, 0.0)
            ax_tip, ay_tip = pt(shoulder_offset_x + 0.035, 0.0)
            cmds.append(f"1.00 1.00 1.00 RG 1.4 w {ax_start:.2f} {ay_start:.2f} m {ax_tip:.2f} {ay_tip:.2f} l S")
            cmds.append(f"{ax - 7:.2f} {ay:.2f} m {ax + 7:.2f} {ay:.2f} l S")
            cmds.append(f"{ax_tip - 4:.2f} {ay_tip - 6:.2f} m {ax_tip:.2f} {ay_tip:.2f} l {ax_tip + 4:.2f} {ay_tip - 6:.2f} l S")
            draw_text(ax + 12, ay - 3, f"SHOULDER LIFT AXLE (+{shoulder_offset_x * 100:.2f} cm, +X)", font="F1", size=7.5, rgb=white_rgb)

            # Dashed light-gray pitched cup-drop arc (far cup drop inside the 20-zone pitched pick ring)
            if pitched_cup_poly:
                carc_pts = pitched_cup_poly[: len(pitched_cup_poly) // 2]
                cmds.append(f"{light_gray_rg} 1.2 w [4 4] 0 d")
                p0 = pt(*carc_pts[0])
                cmds.append(f"{p0[0]:.2f} {p0[1]:.2f} m")
                for vx, vy in carc_pts[1:]:
                    px, py = pt(vx, vy)
                    cmds.append(f"{px:.2f} {py:.2f} l")
                cmds.append("S [] 0 d")

            # Subtle light-gray wrist-calibration alignment target at (0.200, 0.0)
            wcx, wcy = pt(0.200, 0.0)
            wc_r = 4.0 * PT_PER_MM
            cmds.append("0.72 0.72 0.72 RG 0.5 w [] 0 d")
            cmds.append(f"{wcx - wc_r:.2f} {wcy:.2f} m {wcx + wc_r:.2f} {wcy:.2f} l S")
            cmds.append(f"{wcx:.2f} {wcy - wc_r:.2f} m {wcx:.2f} {wcy + wc_r:.2f} l S")

            # Inner keep-out note (< 12 cm min radius)
            kx, ky = pt(0.082, 0.044)
            draw_text(kx, ky, "MIN REACH KEEP-OUT (< 12 cm)", font="F1", size=6.5, rgb=white_rgb)

            # Legend & Tips in bottom corner (#462020 fill, light-gray border, white text)
            lx, ly = pt(-0.018, 0.368)
            cmds.append(f"{oob_rg} {light_gray_rg} 0.6 w [] 0 d")
            cmds.append(f"{lx - 4:.2f} {ly - 40:.2f} 262.00 50.00 re B")
            draw_text(lx, ly + 1, "WORKSPACE ZONES & ASSEMBLY NOTES", font="F2", size=7.2, rgb=white_rgb)
            cmds.append(f"{_rgb_str(ZONE_90_RGB)} rg {light_gray_rg} 0.5 w {lx:.2f} {ly - 9:.2f} 7.00 7.00 re B")
            draw_text(lx + 11, ly - 8, f"90 ZONE: Full -90 Safe (z=0 & transit {transit_z_cm:.1f} cm)", font="F1", size=6.6, rgb=white_rgb)
            cmds.append(f"{_rgb_str(ZONE_90_20_RGB)} rg {light_gray_rg} 0.5 w {lx:.2f} {ly - 18:.2f} 7.00 7.00 re B")
            draw_text(lx + 11, ly - 17, "90/20 ZONE: -90 Pick / -20 Cup Drop", font="F1", size=6.6, rgb=white_rgb)
            if pitched_poly:
                cmds.append(f"{_rgb_str(ZONE_20_RGB)} rg {light_gray_rg} 0.5 w {lx:.2f} {ly - 27:.2f} 7.00 7.00 re B")
                cup_note = f" | Dash: -20 cup <= ~{pitched_cup_r_cm:.0f} cm" if pitched_cup_poly else ""
                draw_text(lx + 11, ly - 26, f"20 ZONE: -20 Pitched Pick <= ~{pitched_r_cm:.0f} cm (roll=0){cup_note}", font="F1", size=6.6, rgb=white_rgb)
            draw_text(lx, ly - 35, "Tip: Use matte tape on outer seams; wrist calib dots at (0.200,0) & (0.300,0)", font="F1", size=5.9, rgb=white_rgb)

            cx_tip, cy_tip = pt(-0.025, -0.135)
            draw_text(cx_tip, cy_tip, "BEST CUP SPOT: Right side (-Y) inside 90 Zone", font="F2", size=7.2, rgb=white_rgb)
            draw_text(cx_tip, cy_tip - 10, "(Keeps folded left home arm clear of overhead camera view)", font="F1", size=6.4, rgb=white_rgb)

            # 6 ArUco markers with crisp B&W quiet borders on top of #462020 surround
            for mid, (mx, my) in sorted(marker_map.items()):
                mcx, mcy = pt(mx, my)
                bx, by = mcx - box_pt * 0.5, mcy - box_pt * 0.5
                ix, iy = mcx - marker_pt * 0.5, mcy - marker_pt * 0.5
                # White quiet zone box
                cmds.append(f"1 1 1 rg {light_gray_rg} 0.6 w {bx:.2f} {by:.2f} {box_pt:.2f} {box_pt:.2f} re B")
                # Marker bitmap
                cmds.append(f"q {marker_pt:.2f} 0 0 {marker_pt:.2f} {ix:.2f} {iy:.2f} cm /M{mid} Do Q")
                draw_text(bx, by - 10, f"ID {mid} ({mx:.2f}, {my:+.2f} m)", font="F2", size=7.5, rgb=white_rgb)

            # 10.0 cm calibration check ruler on bottom-center sheet (last row, col=1)
            if row == rows - 1 and col == 1:
                bottom_row_top_x_m = (x_min_mm + tile_h_mm) / 1000.0
                ruler_x_m = 0.088 if bottom_row_top_x_m >= 0.105 else 0.068
                rx0, ry0 = pt(ruler_x_m, 0.050)
                rw_pt = 100.0 * PT_PER_MM
                cmds.append(f"1.00 1.00 1.00 RG 1.2 w {rx0:.2f} {ry0:.2f} m {rx0 + rw_pt:.2f} {ry0:.2f} l S")
                for cm in range(11):
                    tx = rx0 + cm * 10.0 * PT_PER_MM
                    tick_h = 8.0 if cm % 5 == 0 else 4.5
                    cmds.append(f"{tx:.2f} {ry0:.2f} m {tx:.2f} {ry0 + tick_h:.2f} l S")
                draw_text(rx0, ry0 + 11, "10.0 cm SCALE CHECK (must match ruler at 100% print)", font="F2", size=7.5, rgb=white_rgb)

            cmds.append("Q")

            # Light-gray dashed trim box + white seam alignment crosshairs outside clip
            cmds.append(f"{light_gray_rg} 0.7 w [4 4] 0 d")
            cmds.append(f"{margin_x_pt:.2f} {margin_y_pt:.2f} {tile_w_pt:.2f} {tile_h_pt:.2f} re S [] 0 d")
            for sx in (margin_x_pt, margin_x_pt + tile_w_pt * 0.5, margin_x_pt + tile_w_pt):
                for sy in (margin_y_pt, margin_y_pt + tile_h_pt * 0.5, margin_y_pt + tile_h_pt):
                    if sx == margin_x_pt + tile_w_pt * 0.5 and sy == margin_y_pt + tile_h_pt * 0.5:
                        continue
                    cmds.append(f"1.00 1.00 1.00 RG 0.8 w {sx - 6:.2f} {sy:.2f} m {sx + 6:.2f} {sy:.2f} l S")
                    cmds.append(f"{sx:.2f} {sy - 6:.2f} m {sx:.2f} {sy + 6:.2f} l S")

            if preset == "457x762":
                header_text = (
                    f"SO-101 WORKSPACE MAT (457x762 mm)  |  Sheet R{row + 1}C{col + 1} "
                    f"({rows}x{GRID_COLS} Landscape Letter 8.5x11, 10x6 in tile)  |  "
                    "Print at 100% Actual Size, trim/overlap along dashed border"
                )
            else:
                header_text = (
                    f"SO-101 WORKSPACE MAT  |  Sheet R{row + 1}C{col + 1} "
                    f"({rows}x{GRID_COLS} Landscape Letter 8.5x11)  |  "
                    "Print at 100% Actual Size, trim/overlap along dashed border"
                )
            draw_text(
                MARGIN_PT,
                PAGE_H_PT - 22.0,
                header_text,
                font="F2",
                size=8.5,
                rgb=white_rgb,
            )
            pages_streams.append("\n".join(cmds).encode("ascii"))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_build_pdf_document(pages_streams, marker_images))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate workspace calibration mat PDF tiled across 8.5x11 sheets.")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--preset", choices=["default", "457x762"], default="default", help="Mat size preset ('default' or '457x762' mm).")
    parser.add_argument("--out", default=None, help="Output PDF path (defaults to data/WORKSPACE_PRINT.pdf or data/WORKSPACE_PRINT_457x762.pdf).")
    parser.add_argument("--rows", type=int, default=GRID_ROWS, choices=[2, 3], help="Tile rows for default preset (2=up to 30.6cm, 3=full 42cm pitched reach).")
    parser.add_argument("--marker-cm", type=float, default=4.5, help="ArUco black square width in cm.")
    parser.add_argument("--quiet-cm", type=float, default=0.6, help="White quiet margin around each marker in cm.")
    parser.add_argument(
        "--update-config",
        action="store_true",
        help="Write the 6 printed ArUco coordinates into aruco.corner_markers in config/hardware.yaml.",
    )
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    if args.preset == "457x762":
        markers = dict(MAT_457X762_PRINT_MARKERS)
        rows = MAT_457X762_GRID_ROWS
        out_path = args.out or "data/WORKSPACE_PRINT_457x762.pdf"
        preset_arg: str | None = "457x762"
    else:
        markers = dict(EXTENDED_PRINT_MARKERS if args.rows >= 3 else DEFAULT_PRINT_MARKERS)
        rows = args.rows
        out_path = args.out or "data/WORKSPACE_PRINT.pdf"
        preset_arg = None

    out = generate_workspace_pdf(
        cfg,
        out_path=out_path,
        markers=markers,
        marker_size_cm=args.marker_cm,
        quiet_border_cm=args.quiet_cm,
        grid_rows=rows,
        preset=preset_arg,
    )
    if args.preset == "457x762":
        print(
            f"Generated {out} ({MAT_457X762_HEIGHT_MM:.1f} x {MAT_457X762_WIDTH_MM:.1f} mm, "
            f"{rows}x{GRID_COLS} = {rows * GRID_COLS} Landscape 8.5x11 sheets)."
        )
    else:
        print(f"Generated {out} ({rows}x{GRID_COLS} = {rows * GRID_COLS} Landscape 8.5x11 sheets).")
    for mid, (mx, my) in sorted(markers.items()):
        print(f"  ArUco ID {mid}: ({mx:.3f}, {my:+.3f}) m (r={math.hypot(mx, my):.3f} m)")

    # Sanity-check homography convexity
    dummy_px = {mid: (500.0 - my * 1000.0, 500.0 - mx * 1000.0) for mid, (mx, my) in markers.items()}
    cal = solve_homography_from_points(dummy_px, {k: list(v) for k, v in markers.items()}, (0.2, 0.0, 0.45), 1280, 720)
    assert isinstance(cal, MatCalibration)

    if args.update_config:
        if _update_aruco_markers_in_yaml(args.config, markers):
            print(f"Updated aruco.corner_markers in {args.config}.")
        else:
            print(f"Warning: could not update corner_markers in {args.config}.")


if __name__ == "__main__":
    main()
