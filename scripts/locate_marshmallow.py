"""Debug tool: capture overhead view, locate marshmallow via Gemini, and print base-frame (x, y, z) without moving the arm."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import cv2

from src.brain.gemini_hydrogen import GeminiHydrogenBrain, norm_yx_to_pixel
from src.config import load_hardware_config
from src.hardware.cameras import DualCameraRig
from src.skills.calibration import MatCalibration
from src.skills.pick_planner import apply_radial_reach_comp_xy, compute_radial_sag_comp_m


def locate_marshmallow_xyz(
    cfg: dict[str, Any],
    calibration: MatCalibration,
    brain: Any,
    cameras: Any,
    frame_bgr: Any,
    item_type: str = "marshmallow",
    target_name: str = "marshmallow",
) -> dict[str, Any]:
    """Run Gemini locate + undistorted parallax projection and return structured coordinates."""
    brain_cfg = cfg["brain"]
    ws = cfg["workspace"]
    kin_cfg = cfg["kinematics"]
    plan_jpeg = cameras.encode_jpeg(
        frame_bgr,
        quality=int(brain_cfg.get("plan_jpeg_quality", 78)),
        max_width=brain_cfg.get("plan_image_max_width", 800),
    )
    loc = brain.locate_item(plan_jpeg, target_name=target_name)
    vis = frame_bgr.copy()
    if not loc.found or loc.pick_point is None:
        return {"found": False, "reason": loc.reason, "annotated": vis}

    h, w = frame_bgr.shape[:2]
    u, v = norm_yx_to_pixel(loc.pick_point, calibration.image_width or w, calibration.image_height or h)
    z_pick_base = float(ws["item_pick_z_m"][item_type])
    z_visual = float(ws.get("item_point_z_m", {}).get(item_type, z_pick_base))
    gx, gy, _ = calibration.pixel_to_base_xyz(u, v, z_target_m=0.0)
    px, py, _ = calibration.pixel_to_base_xyz(u, v, z_target_m=z_visual)
    px_cmd, py_cmd = apply_radial_reach_comp_xy(px, py, kin_cfg)
    pz_cmd = z_pick_base + compute_radial_sag_comp_m(px, py, kin_cfg)

    iu, iv = int(round(u)), int(round(v))
    cv2.drawMarker(vis, (iu, iv), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
    cv2.circle(vis, (iu, iv), 10, (0, 255, 0), 2)
    cv2.putText(
        vis,
        f"({px:.4f}, {py:+.4f}, {z_pick_base:.3f})m",
        (iu + 12, max(24, iv - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
    )
    return {
        "found": True,
        "px": (float(u), float(v)),
        "gnd_xy": (float(gx), float(gy)),
        "xyz": (float(px), float(py), float(z_pick_base)),
        "cmd_xyz": (float(px_cmd), float(py_cmd), float(pz_cmd)),
        "r_m": float(math.hypot(px, py)),
        "ang_deg": float(math.degrees(math.atan2(py, px))),
        "reason": loc.reason,
        "annotated": vis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Print base-frame (x, y, z) where Gemini sees the marshmallow (zero arm motion).")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--calibration", default="config/calibration.yaml")
    parser.add_argument("--item", default="marshmallow", choices=("marshmallow", "sugar_cube", "rigid_object"))
    parser.add_argument("--name", default="marshmallow", help="Object description passed to Gemini (default: marshmallow).")
    parser.add_argument("--image", default=None, help="Optional static overhead image instead of live webcam.")
    parser.add_argument("--out", default="data/locate_marshmallow_debug.png")
    parser.add_argument("--loop", action="store_true", help="Press Enter to sample repeatedly after moving item (q to quit).")
    args = parser.parse_args()

    cfg = load_hardware_config(args.config)
    cal = MatCalibration.load(args.calibration)
    cameras = DualCameraRig(cfg["cameras"])
    brain_cfg = cfg["brain"]
    brain = GeminiHydrogenBrain(
        model=brain_cfg["model"],
        thinking_level=brain_cfg["thinking_level"],
        verify_thinking_level=brain_cfg.get("verify_thinking_level", "low"),
        media_resolution=brain_cfg.get("media_resolution", "medium"),
        verify_media_resolution=brain_cfg.get("verify_media_resolution", "low"),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        frame = cv2.imread(args.image) if args.image else cameras.capture_overhead()
        if frame is None:
            raise RuntimeError(f"Failed to read overhead frame ({args.image or 'camera'}).")

        res = locate_marshmallow_xyz(
            cfg=cfg,
            calibration=cal,
            brain=brain,
            cameras=cameras,
            frame_bgr=frame,
            item_type=args.item,
            target_name=args.name,
        )
        cv2.imwrite(str(out_path), res["annotated"])
        if not res["found"]:
            print(f"NOT FOUND: {res['reason']} (saved -> {out_path})")
        else:
            x, y, z = res["xyz"]
            cx, cy, cz = res["cmd_xyz"]
            gx, gy = res["gnd_xy"]
            u, v = res["px"]
            print(
                f"Marshmallow XYZ: ({x:.4f}, {y:+.4f}, {z:.4f}) m | "
                f"r={res['r_m']:.4f}m ang={res['ang_deg']:+.1f}deg | "
                f"gnd=({gx:.4f}, {gy:+.4f})m | cmd_comp=({cx:.4f}, {cy:+.4f}, {cz:.4f})m | "
                f"px=({u:.1f}, {v:.1f}) | saved -> {out_path}"
            )

        if not args.loop or args.image:
            break
        nxt = input("Move marshmallow and press Enter to re-sample (or 'q' to quit): ").strip().lower()
        if nxt in {"q", "quit", "exit"}:
            break


if __name__ == "__main__":
    main()
