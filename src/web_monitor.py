"""Non-interfering HTTP dashboard streaming both webcams and auto-refreshing debug images."""

from __future__ import annotations

import argparse
from collections import deque
import json
import logging
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

import cv2
import numpy as np

from src.brain.gemini_hydrogen import norm_box_to_pixels
from src.config import load_hardware_config
from src.hardware.cameras import DualCameraRig
from src.skills.pick_planner import annotate_action_overlay, mark_rejected_pick_overlay
from src.skills.wrist_vision import resolve_wrist_servo_cfg

logger = logging.getLogger(__name__)

VALID_CAMERAS = ("overhead", "wrist")
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

DEFAULT_DEBUG_FILES: tuple[tuple[str, str], ...] = (
    ("last_plan_debug.png", "Overhead Plan & Fences"),
    ("wrist_servo_debug.jpg", "Wrist Centering (Pass 1)"),
    ("wrist_servo_trim_debug.jpg", "Wrist Centering (Pass 2)"),
    ("wrist_pocket_debug.jpg", "Closed-Jaw Pocket Check"),
    ("cup_measure_debug.jpg", "Cup Side Measurement"),
    ("bowl_measure_debug.jpg", "Bowl Side Measurement"),
)


def list_debug_images(debug_dir: str | Path) -> list[dict[str, Any]]:
    """Return metadata entries for existing debug images in `debug_dir`."""
    root = Path(debug_dir)
    if not root.is_dir():
        return []

    seen: set[str] = set()
    entries: list[dict[str, Any]] = []

    def _add_entry(path: Path, label: str) -> None:
        try:
            if not path.is_file():
                return
            st = path.stat()
        except OSError:
            return
        mtime_ms = int(st.st_mtime * 1000)
        name = path.name
        seen.add(name)
        entries.append(
            {
                "name": name,
                "label": label,
                "mtime_ms": mtime_ms,
                "size_bytes": int(st.st_size),
                "url": f"/debug/{quote(name)}?t={mtime_ms}",
            }
        )

    for fname, label in DEFAULT_DEBUG_FILES:
        _add_entry(root / fname, label)

    extras: list[tuple[float, Path]] = []
    try:
        for child in root.iterdir():
            if (
                child.name not in seen
                and not child.name.startswith(".")
                and child.suffix.lower() in ALLOWED_IMAGE_EXTS
                and child.is_file()
            ):
                extras.append((child.stat().st_mtime, child))
    except OSError:
        extras = []

    for _mtime, child in sorted(extras, key=lambda item: (-item[0], item[1].name)):
        _add_entry(child, child.name)

    return entries


def _draw_status_pill(
    image: np.ndarray,
    text: str,
    *,
    org: tuple[int, int] = (10, 24),
    color: tuple[int, int, int] = (230, 237, 243),
) -> None:
    """Draw readable dark-backed status text onto an OpenCV BGR image."""
    if not text:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    h_img, w_img = image.shape[:2]
    x0 = max(0, x - 5)
    y0 = max(0, y - th - 5)
    x1 = min(w_img - 1, x + tw + 5)
    y1 = min(h_img - 1, y + baseline + 4)
    cv2.rectangle(image, (x0, y0), (x1, y1), (15, 19, 24), -1)
    cv2.rectangle(image, (x0, y0), (x1, y1), (42, 52, 65), 1)
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_overhead_plan_overlay(frame_bgr: np.ndarray, state: dict[str, Any] | None) -> np.ndarray:
    """Project active plan targets, fences, rejected spots, and FK path onto an overhead frame copy."""
    if not state:
        return frame_bgr
    expires_at = state.get("expires_at")
    if expires_at is not None and time.monotonic() > float(expires_at):
        return frame_bgr

    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    cal = state.get("calibration")

    for q_idx, q_act in enumerate(state.get("queued_actions") or (), start=2):
        try:
            u0, v0, u1, v1 = norm_box_to_pixels(q_act.pick_box, w, h)
            cv2.rectangle(vis, (int(u0), int(v0)), (int(u1), int(v1)), (255, 220, 0), 1)
            cv2.putText(
                vis,
                f"Q{q_idx}",
                (int(u0), max(16, int(v0) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 0),
                1,
            )
        except Exception:
            pass

    for r_act, r_tag in state.get("rejected") or ():
        try:
            mark_rejected_pick_overlay(vis, r_act, w, h, label=str(r_tag or "SKIP"))
        except Exception:
            pass

    active_action = state.get("active_action")
    active_targets = state.get("active_targets")
    if active_action is not None and active_targets is not None:
        try:
            annotate_action_overlay(
                vis,
                1,
                active_action,
                float(active_targets.width_m) * 1000.0,
                w,
                h,
                calibration=cal,
                targets=active_targets,
            )
        except Exception:
            pass
        if cal is not None and hasattr(cal, "base_xyz_to_pixel"):
            try:
                cu, cv_ = cal.base_xyz_to_pixel(*active_targets.pick_xyz)
                c_pt = (int(round(cu)), int(round(cv_)))
                cv2.drawMarker(vis, c_pt, (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
                cv2.putText(
                    vis,
                    "CMD",
                    (c_pt[0] + 10, max(16, c_pt[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    2,
                )
            except (ValueError, TypeError, AttributeError):
                pass

    path_uv = state.get("path_uv") or []
    if len(path_uv) >= 2:
        pts = np.array(path_uv, dtype=np.int32)
        cv2.polylines(vis, [pts], False, (255, 220, 0), 2)
        for pt in path_uv:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 3, (255, 220, 0), -1)

    _draw_status_pill(vis, str(state.get("status_label") or ""))
    return vis


def draw_wrist_hud_overlay(frame_bgr: np.ndarray, state: dict[str, Any] | None) -> np.ndarray:
    """Draw calibrated pinch ROI, pocket check box, and centering arrow onto a wrist frame copy."""
    if not state or not state.get("wrist_cfg"):
        return frame_bgr

    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    pitch_deg = float(state.get("pitch_deg", -90.0))
    scfg = resolve_wrist_servo_cfg(state["wrist_cfg"], pitch_deg=pitch_deg)

    pinch_uv = scfg.get("pinch_uv") or [w * 0.53, h * 0.66]
    pu, pv = float(pinch_uv[0]), float(pinch_uv[1])
    rx, ry = [int(x) for x in scfg.get("roi_radius_px", [110, 95])]
    x0 = max(0, int(round(pu - rx)))
    y0 = max(0, int(round(pv - ry)))
    x1 = min(w - 1, int(round(pu + rx)))
    y1 = min(h - 1, int(round(pv + ry)))
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 200, 0), 1)
    cv2.drawMarker(vis, (int(round(pu)), int(round(pv))), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

    pocket_uv = scfg.get("pocket_uv")
    if isinstance(pocket_uv, (list, tuple)) and len(pocket_uv) >= 2:
        pku, pkv = float(pocket_uv[0]), float(pocket_uv[1])
        pw, ph = [int(x) for x in scfg.get("pocket_half_size_px", [28, 28])]
        px0 = max(0, int(round(pku - pw)))
        py0 = max(0, int(round(pkv - ph)))
        px1 = min(w - 1, int(round(pku + pw)))
        py1 = min(h - 1, int(round(pkv + ph)))
        cv2.rectangle(vis, (px0, py0), (px1, py1), (80, 220, 100), 1)
        cv2.putText(
            vis,
            "POCKET",
            (px0, max(16, py0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 220, 100),
            1,
        )

    centroid_uv = state.get("centroid_uv")
    centroid_ts = float(state.get("centroid_ts", 0.0))
    if centroid_uv is not None and (time.monotonic() - centroid_ts) <= 6.0:
        c_pt = (int(round(float(centroid_uv[0]))), int(round(float(centroid_uv[1]))))
        cv2.circle(vis, c_pt, 5, (0, 0, 255), -1)
        cv2.arrowedLine(vis, (int(round(pu)), int(round(pv))), c_pt, (0, 255, 0), 2)

    label = str(state.get("status_label") or f"WRIST {pitch_deg:.0f}deg")
    _draw_status_pill(vis, label)
    return vis


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SO-101 Camera &amp; Debug Monitor</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1318;
      --panel: #171d24;
      --border: #2a3441;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #3fb950;
      --btn: #232b35;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 18px 22px 36px;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 1.2rem; font-weight: 600; }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .status { font-size: 0.85rem; color: var(--muted); display: flex; align-items: center; gap: 6px; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); display: inline-block; }
    .dot.paused { background: #d29922; }
    .dot.offline { background: #f85149; }
    button, a.btn {
      background: var(--btn);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 11px;
      font-size: 0.85rem;
      cursor: pointer;
      text-decoration: none;
    }
    button:hover, a.btn:hover { border-color: #58a6ff; }
    h2 { margin: 20px 0 10px; font-size: 1rem; color: #c9d1d9; font-weight: 600; }
    .grid-cams {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
    }
    .grid-debug {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 9px 12px;
      border-bottom: 1px solid var(--border);
      font-size: 0.9rem;
      font-weight: 600;
    }
    .meta { font-size: 0.78rem; color: var(--muted); font-weight: 400; }
    .frame-wrap {
      background: #090c10;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 210px;
    }
    .frame-wrap img {
      width: 100%;
      height: auto;
      display: block;
      object-fit: contain;
      cursor: zoom-in;
    }
    .empty { color: var(--muted); padding: 24px; font-size: 0.9rem; }
    .command-card { margin-top: 14px; }
    .command-body { padding: 12px; display: flex; flex-direction: column; gap: 10px; }
    .preset-row { display: flex; flex-wrap: wrap; gap: 8px; }
    .command-form { display: flex; gap: 8px; flex-wrap: wrap; }
    .command-input {
      flex: 1 1 240px;
      background: #090c10;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 11px;
      font-size: 0.9rem;
      outline: none;
    }
    .command-input:focus { border-color: #58a6ff; }
    button:disabled, .command-input:disabled { opacity: 0.55; cursor: not-allowed; }
    #micBtn.muted, #speakerBtn.muted {
      background: rgba(248, 81, 73, 0.2);
      border-color: #f85149;
      color: #ffb4ae;
    }
    .transcript-card { margin-bottom: 14px; }
    .transcript-log {
      background: #090c10;
      padding: 8px 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.88rem;
      line-height: 1.45;
      height: calc(3 * 1.45em + 16px);
      overflow-y: auto;
    }
    .log-line {
      display: flex;
      align-items: baseline;
      gap: 8px;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .badge {
      display: inline-block;
      min-width: 48px;
      text-align: center;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 1px 6px;
      border-radius: 4px;
      letter-spacing: 0.03em;
    }
    .badge.heard { background: rgba(88, 166, 255, 0.18); color: #58a6ff; }
    .badge.say { background: rgba(63, 185, 80, 0.18); color: #3fb950; }
    .log-time { color: var(--muted); font-size: 0.78rem; flex-shrink: 0; }
    .log-text { color: var(--text); }
    .modal {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.86);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      z-index: 50;
    }
    .modal.open { display: flex; }
    .modal img { max-width: 96vw; max-height: 92vh; border-radius: 8px; }

    /* Winter-holiday theme, viewport garland frame, and snow canvas */
    body.holiday-mode {
      --bg: #0b1613;
      --panel: #13231d;
      --border: #2f4a3d;
      --accent: #f2c14e;
      --btn: #1b3129;
      padding: 50px 30px 64px;
      background:
        radial-gradient(circle at 20% 0%, rgba(242, 193, 78, 0.09), transparent 45%),
        radial-gradient(circle at 80% 0%, rgba(168, 218, 220, 0.08), transparent 40%),
        #0b1613;
    }
    @media (max-width: 640px) {
      body.holiday-mode { padding: 44px 16px 52px; }
    }
    body.holiday-mode header { border-bottom-width: 2px; border-bottom-color: rgba(242, 193, 78, 0.38); }
    body.holiday-mode h1 { color: #fff3d1; text-shadow: 0 0 12px rgba(242, 193, 78, 0.22); }
    body.holiday-mode .card {
      border-width: 2px;
      border-color: rgba(242, 193, 78, 0.45);
      box-shadow: 0 0 0 1px rgba(242, 193, 78, 0.08), 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    body.holiday-mode .card-head {
      background: rgba(27, 49, 41, 0.55);
      border-bottom-color: rgba(242, 193, 78, 0.24);
    }
    body.holiday-mode h2 { color: #f6e2b3; }
    body.holiday-mode #holidayBtn {
      background: #5b1f24;
      border-color: #e6b85c;
      color: #fff6e0;
    }
    body.holiday-mode .command-input { border-color: rgba(242, 193, 78, 0.35); }
    body.holiday-mode .command-input:focus { border-color: #f2c14e; }
    .holiday-frame {
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 40;
      display: none;
      overflow: hidden;
    }
    body.holiday-mode .holiday-frame { display: block; }
    .holiday-border {
      position: absolute;
      inset: 6px;
      border: 5px solid rgba(242, 193, 78, 0.48);
      border-bottom-color: rgba(236, 245, 255, 0.85);
      border-radius: 16px;
      box-shadow:
        inset 0 0 42px rgba(180, 225, 255, 0.16),
        inset 0 0 12px rgba(242, 193, 78, 0.24),
        0 0 0 2px rgba(27, 67, 50, 0.85);
    }
    .holiday-garland {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 50px;
      display: block;
    }
    .holiday-corner {
      position: absolute;
      width: 68px;
      height: 68px;
      display: block;
    }
    .holiday-corner.tl { top: 4px; left: 4px; }
    .holiday-corner.tr { top: 4px; right: 4px; transform: scaleX(-1); }
    .holiday-snowbank {
      position: absolute;
      bottom: 0;
      left: 0;
      width: 100%;
      height: 52px;
      display: block;
    }
    @keyframes twinkle {
      0%, 100% { opacity: 0.98; }
      50% { opacity: 0.42; }
    }
    .holiday-frame .bulb { animation: twinkle 2.8s ease-in-out infinite; }
    .holiday-frame .b2 { animation-delay: 0.7s; }
    .holiday-frame .b3 { animation-delay: 1.4s; }
    .holiday-frame .b4 { animation-delay: 2.1s; }
    #snowCanvas {
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: 45;
      display: none;
    }
    body.holiday-mode #snowCanvas { display: block; }
    @media (prefers-reduced-motion: reduce) {
      .holiday-frame .bulb { animation: none; opacity: 0.95; }
    }
  </style>
</head>
<body>
  <div id="holidayFrame" class="holiday-frame" aria-hidden="true">
    <div class="holiday-border"></div>
    <svg class="holiday-garland" viewBox="0 0 1200 50" preserveAspectRatio="none">
      <path d="M0,12 Q150,32 300,14 T600,14 T900,14 T1200,12" fill="none" stroke="#1b4332" stroke-width="16" stroke-linecap="round"/>
      <path d="M0,15 Q150,35 300,17 T600,17 T900,17 T1200,15" fill="none" stroke="#2d6a4f" stroke-width="7" stroke-linecap="round" stroke-dasharray="16 8"/>
      <path d="M0,13 Q150,34 300,16 T600,16 T900,16 T1200,13" fill="none" stroke="#8c6d2f" stroke-width="1.6" opacity="0.75"/>
      <circle cx="70" cy="24" r="4.5" fill="#ffd166" class="bulb b1"/>
      <circle cx="150" cy="29" r="4.5" fill="#c1121f"/>
      <circle cx="225" cy="23" r="4.5" fill="#ef476f" class="bulb b2"/>
      <circle cx="300" cy="16" r="4.5" fill="#d62828"/>
      <circle cx="375" cy="24" r="4.5" fill="#a8dadc" class="bulb b3"/>
      <circle cx="450" cy="29" r="4.5" fill="#c1121f"/>
      <circle cx="525" cy="23" r="4.5" fill="#52b788" class="bulb b4"/>
      <circle cx="600" cy="16" r="4.5" fill="#d62828"/>
      <circle cx="675" cy="24" r="4.5" fill="#ffd166" class="bulb b1"/>
      <circle cx="750" cy="29" r="4.5" fill="#c1121f"/>
      <circle cx="825" cy="23" r="4.5" fill="#ef476f" class="bulb b2"/>
      <circle cx="900" cy="16" r="4.5" fill="#d62828"/>
      <circle cx="975" cy="24" r="4.5" fill="#a8dadc" class="bulb b3"/>
      <circle cx="1050" cy="29" r="4.5" fill="#c1121f"/>
      <circle cx="1130" cy="23" r="4.5" fill="#52b788" class="bulb b4"/>
    </svg>
    <svg class="holiday-corner tl" viewBox="0 0 64 64">
      <path d="M6,50 C10,24 24,10 50,6 C34,18 20,32 6,50 Z" fill="#1b4332"/>
      <path d="M8,36 C16,20 26,14 42,10 C28,20 18,28 8,36 Z" fill="#2d6a4f"/>
      <circle cx="18" cy="18" r="4" fill="#d62828"/>
      <circle cx="25" cy="15" r="3.5" fill="#c1121f"/>
      <circle cx="15" cy="25" r="3.5" fill="#c1121f"/>
      <circle cx="33" cy="12" r="4" fill="#ffd166" class="bulb b2"/>
    </svg>
    <svg class="holiday-corner tr" viewBox="0 0 64 64">
      <path d="M6,50 C10,24 24,10 50,6 C34,18 20,32 6,50 Z" fill="#1b4332"/>
      <path d="M8,36 C16,20 26,14 42,10 C28,20 18,28 8,36 Z" fill="#2d6a4f"/>
      <circle cx="18" cy="18" r="4" fill="#d62828"/>
      <circle cx="25" cy="15" r="3.5" fill="#c1121f"/>
      <circle cx="15" cy="25" r="3.5" fill="#c1121f"/>
      <circle cx="33" cy="12" r="4" fill="#ffd166" class="bulb b3"/>
    </svg>
    <svg id="holidaySnowbank" class="holiday-snowbank" viewBox="0 0 1200 52" preserveAspectRatio="none">
      <path d="M0,26 Q130,8 270,24 T560,22 T880,25 T1200,19 L1200,52 L0,52 Z" fill="#cfe3f5" opacity="0.65"/>
      <path d="M0,34 Q180,14 360,30 T720,26 T1040,32 T1200,24 L1200,52 L0,52 Z" fill="#e8f3fc" opacity="0.85"/>
      <path d="M0,40 Q150,25 320,37 T650,35 T960,38 T1200,31 L1200,52 L0,52 Z" fill="#f6fbff" opacity="0.95"/>
      <circle cx="110" cy="24" r="2.2" fill="#ffffff" opacity="0.85"/>
      <circle cx="315" cy="31" r="2.0" fill="#ffffff" opacity="0.8"/>
      <circle cx="520" cy="27" r="2.4" fill="#ffffff" opacity="0.9"/>
      <circle cx="770" cy="29" r="2.0" fill="#ffffff" opacity="0.8"/>
      <circle cx="1010" cy="26" r="2.3" fill="#ffffff" opacity="0.85"/>
    </svg>
  </div>
  <canvas id="snowCanvas" aria-hidden="true"></canvas>
  <header>
    <div>
      <h1 id="pageTitle">SO-101 Camera &amp; Debug Monitor</h1>
      <div class="status"><span id="statusDot" class="dot"></span><span id="statusText">Live preview</span></div>
    </div>
    <div class="controls">
      <button id="holidayBtn" type="button" aria-pressed="false">Holiday: OFF</button>
      <button id="overlayBtn" type="button">Overlays: ON</button>
      <button id="toggleBtn" type="button">Pause Streams</button>
      <button id="refreshDebugBtn" type="button">Refresh Debug</button>
    </div>
  </header>

  <section class="card transcript-card">
    <div class="card-head">
      <span>Butler Hearing &amp; Speech</span>
      <span class="meta"><span class="badge heard">HEARD</span> <span class="badge say">SAYS</span></span>
    </div>
    <div id="transcriptLog" class="transcript-log">
      <div class="empty" style="padding:4px 0;">Waiting for speech or commands...</div>
    </div>
  </section>

  <section class="grid-cams">
    <div class="card">
      <div class="card-head">
        <span>Overhead Camera</span>
        <a id="snap-overhead" class="btn" href="/snapshot/overhead?overlay=1" target="_blank" rel="noopener">Snapshot</a>
      </div>
      <div class="frame-wrap">
        <img id="cam-overhead" src="/stream/overhead?overlay=1" alt="Overhead camera feed" />
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <span>Wrist Camera</span>
        <a id="snap-wrist" class="btn" href="/snapshot/wrist?overlay=1" target="_blank" rel="noopener">Snapshot</a>
      </div>
      <div class="frame-wrap">
        <img id="cam-wrist" src="/stream/wrist?overlay=1" alt="Wrist camera feed" />
      </div>
    </div>
  </section>

  <section id="commandCard" class="card command-card">
    <div class="card-head">
      <span>Send Command to Mr. S More</span>
      <span class="controls" style="gap:8px;">
        <span id="cmdStatus" class="meta">Ready</span>
        <button id="micBtn" type="button" aria-pressed="false" style="display:none;">Mic: ON</button>
        <button id="speakerBtn" type="button" aria-pressed="false" style="display:none;">Speaker: ON</button>
      </span>
    </div>
    <div class="command-body">
      <div class="preset-row">
        <button type="button" class="preset-btn" data-cmd="1 marshmallow">1 Marshmallow</button>
        <button type="button" class="preset-btn" data-cmd="2 marshmallows">2 Marshmallows</button>
        <button type="button" class="preset-btn" data-cmd="Mr. S More, tell me a joke">Mr. S More, tell me a joke</button>
      </div>
      <form id="commandForm" class="command-form">
        <input id="commandInput" class="command-input" type="text" placeholder="Type a command (e.g. '2 marshmallows' or 'Mr. S More, tell me a joke')..." autocomplete="off" />
        <button id="sendCmdBtn" type="submit">Send</button>
      </form>
    </div>
  </section>

  <h2>Latest Debug Images</h2>
  <section id="debugGrid" class="grid-debug">
    <div class="empty">Waiting for debug images...</div>
  </section>

  <div id="modal" class="modal" title="Click to close">
    <img id="modalImg" src="" alt="Enlarged preview" />
  </div>

  <script>
    const overImg = document.getElementById('cam-overhead');
    const wristImg = document.getElementById('cam-wrist');
    const snapOver = document.getElementById('snap-overhead');
    const snapWrist = document.getElementById('snap-wrist');
    const pageTitle = document.getElementById('pageTitle');
    const holidayBtn = document.getElementById('holidayBtn');
    const snowCanvas = document.getElementById('snowCanvas');
    const overlayBtn = document.getElementById('overlayBtn');
    const toggleBtn = document.getElementById('toggleBtn');
    const refreshDebugBtn = document.getElementById('refreshDebugBtn');
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');
    const transcriptLog = document.getElementById('transcriptLog');
    const cmdStatus = document.getElementById('cmdStatus');
    const micBtn = document.getElementById('micBtn');
    const speakerBtn = document.getElementById('speakerBtn');
    const commandForm = document.getElementById('commandForm');
    const commandInput = document.getElementById('commandInput');
    const sendCmdBtn = document.getElementById('sendCmdBtn');
    const presetBtns = Array.from(document.querySelectorAll('.preset-btn'));
    const debugGrid = document.getElementById('debugGrid');
    const modal = document.getElementById('modal');
    const modalImg = document.getElementById('modalImg');

    let paused = false;
    let overlayEnabled = true;
    const knownMtimes = new Map();

    function ovFlag() { return overlayEnabled ? '1' : '0'; }
    function updateCameraSources() {
      const ov = ovFlag();
      const ts = Date.now();
      const baseRoute = paused ? '/snapshot/' : '/stream/';
      overImg.src = baseRoute + 'overhead?overlay=' + ov + '&t=' + ts;
      wristImg.src = baseRoute + 'wrist?overlay=' + ov + '&t=' + ts;
      snapOver.href = '/snapshot/overhead?overlay=' + ov;
      snapWrist.href = '/snapshot/wrist?overlay=' + ov;
    }

    function openModal(src) {
      if (!src) return;
      modalImg.src = src;
      modal.classList.add('open');
    }
    modal.addEventListener('click', () => {
      modal.classList.remove('open');
      modalImg.src = '';
    });
    overImg.addEventListener('click', () => openModal('/snapshot/overhead?overlay=' + ovFlag() + '&t=' + Date.now()));
    wristImg.addEventListener('click', () => openModal('/snapshot/wrist?overlay=' + ovFlag() + '&t=' + Date.now()));

    overlayBtn.addEventListener('click', () => {
      overlayEnabled = !overlayEnabled;
      overlayBtn.textContent = overlayEnabled ? 'Overlays: ON' : 'Overlays: OFF';
      updateCameraSources();
    });

    toggleBtn.addEventListener('click', () => {
      paused = !paused;
      toggleBtn.textContent = paused ? 'Resume Streams' : 'Pause Streams';
      statusDot.classList.toggle('paused', paused);
      statusText.textContent = paused ? 'Streams paused' : 'Live preview';
      updateCameraSources();
    });

    function formatTime(ms) {
      return new Date(ms).toLocaleTimeString();
    }

    async function pollDebugImages() {
      try {
        const res = await fetch('/api/debug-images', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const images = data.images || [];
        if (images.length === 0) {
          knownMtimes.clear();
          debugGrid.innerHTML = '<div class="empty">No debug images saved in data/ yet.</div>';
          return;
        }
        const names = images.map(i => i.name).join('|');
        const prevNames = debugGrid.dataset.names || '';
        if (names !== prevNames) {
          debugGrid.dataset.names = names;
          knownMtimes.clear();
          debugGrid.innerHTML = '';
          for (const item of images) {
            const card = document.createElement('div');
            card.className = 'card';
            card.dataset.name = item.name;
            const head = document.createElement('div');
            head.className = 'card-head';
            const title = document.createElement('span');
            title.textContent = item.label;
            const meta = document.createElement('span');
            meta.className = 'meta';
            meta.textContent = formatTime(item.mtime_ms);
            head.append(title, meta);
            const wrap = document.createElement('div');
            wrap.className = 'frame-wrap';
            const img = document.createElement('img');
            img.alt = item.label;
            img.src = item.url;
            img.addEventListener('click', () => openModal(img.src));
            wrap.appendChild(img);
            card.append(head, wrap);
            debugGrid.appendChild(card);
            knownMtimes.set(item.name, item.mtime_ms);
          }
          return;
        }
        for (const item of images) {
          if (knownMtimes.get(item.name) !== item.mtime_ms) {
            knownMtimes.set(item.name, item.mtime_ms);
            const card = Array.from(debugGrid.children).find(el => el.dataset.name === item.name);
            if (card) {
              const img = card.querySelector('img');
              const meta = card.querySelector('.meta');
              if (img) img.src = item.url;
              if (meta) meta.textContent = formatTime(item.mtime_ms);
            }
          }
        }
      } catch (_err) {
        // Ignore transient polling failures
      }
    }

    refreshDebugBtn.addEventListener('click', pollDebugImages);
    pollDebugImages();
    setInterval(pollDebugImages, 2000);

    let lastSeq = -1;
    async function pollTranscript() {
      try {
        const res = await fetch('/api/transcript', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        const entries = data.entries || [];
        if (entries.length === 0) {
          if (lastSeq !== 0) {
            lastSeq = 0;
            transcriptLog.innerHTML = '<div class="empty" style="padding:4px 0;">Waiting for speech or commands...</div>';
          }
          return;
        }
        const newestSeq = entries[entries.length - 1].seq;
        if (newestSeq === lastSeq) return;
        lastSeq = newestSeq;
        transcriptLog.innerHTML = '';
        for (const item of entries) {
          const row = document.createElement('div');
          row.className = 'log-line';
          const badge = document.createElement('span');
          badge.className = 'badge ' + (item.kind === 'heard' ? 'heard' : 'say');
          badge.textContent = item.kind === 'heard' ? 'HEARD' : 'SAYS';
          const ts = document.createElement('span');
          ts.className = 'log-time';
          ts.textContent = formatTime(item.ts_ms);
          const msg = document.createElement('span');
          msg.className = 'log-text';
          msg.textContent = item.text;
          row.append(badge, ts, msg);
          transcriptLog.appendChild(row);
        }
        transcriptLog.scrollTop = transcriptLog.scrollHeight;
      } catch (_err) {
        // Ignore transient polling failures
      }
    }
    pollTranscript();
    setInterval(pollTranscript, 1000);

    let knownInstanceId = null;
    let wasOffline = false;
    let healthInFlight = false;
    let lastStreamErrorHealthMs = 0;

    async function pollHealth() {
      if (healthInFlight) return;
      healthInFlight = true;
      try {
        const res = await fetch('/health', { cache: 'no-store' });
        if (!res.ok) throw new Error('health status ' + res.status);
        const data = await res.json();
        const inst = data && data.instance_id ? String(data.instance_id) : '';
        if (knownInstanceId === null) {
          if (inst) knownInstanceId = inst;
          statusDot.classList.remove('offline');
        } else if ((inst && inst !== knownInstanceId) || wasOffline) {
          statusDot.classList.remove('offline');
          statusText.textContent = 'Server restarted \u2014 refreshing...';
          window.location.reload();
        } else if (wasOffline) {
          wasOffline = false;
          statusDot.classList.remove('offline');
        }
      } catch (_err) {
        wasOffline = true;
        statusDot.classList.add('offline');
        statusText.textContent = 'Server offline \u2014 waiting for restart...';
      } finally {
        healthInFlight = false;
      }
    }

    function onStreamError() {
      const now = Date.now();
      if (now - lastStreamErrorHealthMs > 500) {
        lastStreamErrorHealthMs = now;
        pollHealth();
      }
    }
    overImg.addEventListener('error', onStreamError);
    wristImg.addEventListener('error', onStreamError);
    pollHealth();
    setInterval(pollHealth, 2000);

    // Winter-holiday mode: Cozy Hot-Cocoa & Pine palette + viewport frame + gentle falling snow
    const HOLIDAY_STORAGE_KEY = 'so101_holiday_mode';
    const DEFAULT_TITLE = 'SO-101 Camera & Debug Monitor';
    const HOLIDAY_TITLE = 'Mr. S More \u2014 Winter Holiday Monitor';
    const reducedMotionQuery = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;

    let holidayEnabled = false;
    try {
      holidayEnabled = localStorage.getItem(HOLIDAY_STORAGE_KEY) === '1';
    } catch (_err) {
      holidayEnabled = false;
    }

    let snowRafId = null;
    let snowLastTs = 0;
    let snowflakes = [];

    function resizeSnowCanvas() {
      if (!snowCanvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth || 800;
      const h = window.innerHeight || 600;
      snowCanvas.width = Math.max(1, Math.floor(w * dpr));
      snowCanvas.height = Math.max(1, Math.floor(h * dpr));
      const ctx = snowCanvas.getContext('2d');
      if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function initSnowflakes() {
      const w = window.innerWidth || 800;
      const h = window.innerHeight || 600;
      const count = 55;
      snowflakes = [];
      for (let i = 0; i < count; i++) {
        snowflakes.push({
          x: Math.random() * w,
          y: Math.random() * h,
          r: 4.5 + Math.random() * 6.5,
          vy: 18 + Math.random() * 28,
          swayAmp: 10 + Math.random() * 18,
          swayFreq: 0.4 + Math.random() * 0.7,
          phase: Math.random() * Math.PI * 2,
          angle: Math.random() * Math.PI * 2,
          spin: (Math.random() - 0.5) * 0.9,
          alpha: 0.30 + Math.random() * 0.45,
        });
      }
    }

    function drawSnowflake(ctx, x, y, r, angle, alpha) {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(angle);
      ctx.lineCap = 'round';
      ctx.lineWidth = Math.max(0.8, r * 0.13);
      ctx.strokeStyle = 'rgba(236, 246, 255, ' + alpha.toFixed(2) + ')';
      ctx.fillStyle = 'rgba(236, 246, 255, ' + alpha.toFixed(2) + ')';
      const branchPos = r * 0.62;
      const branchLen = r * 0.38;
      ctx.beginPath();
      for (let arm = 0; arm < 6; arm++) {
        const theta = (arm * Math.PI) / 3;
        const ca = Math.cos(theta);
        const sa = Math.sin(theta);
        ctx.moveTo(0, 0);
        ctx.lineTo(ca * r, sa * r);
        const bx = ca * branchPos;
        const by = sa * branchPos;
        for (const side of [-0.65, 0.65]) {
          const bt = theta + side;
          ctx.moveTo(bx, by);
          ctx.lineTo(bx + Math.cos(bt) * branchLen, by + Math.sin(bt) * branchLen);
        }
      }
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(0, 0, Math.max(0.7, r * 0.14), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    function drawSnowFrame(dtSec, animate) {
      if (!snowCanvas) return;
      const ctx = snowCanvas.getContext('2d');
      if (!ctx) return;
      const w = window.innerWidth || 800;
      const h = window.innerHeight || 600;
      ctx.clearRect(0, 0, w, h);
      for (const f of snowflakes) {
        const margin = f.r + 4;
        if (animate) {
          f.y += f.vy * dtSec;
          f.phase += f.swayFreq * dtSec;
          f.angle += f.spin * dtSec;
          f.x += Math.sin(f.phase) * f.swayAmp * dtSec;
          if (f.y - margin > h) {
            f.y = -margin;
            f.x = Math.random() * w;
          }
          if (f.x < -margin) f.x = w + margin;
          if (f.x > w + margin) f.x = -margin;
        }
        drawSnowflake(ctx, f.x, f.y, f.r, f.angle, f.alpha);
      }
    }

    function stopSnow() {
      if (snowRafId !== null) {
        cancelAnimationFrame(snowRafId);
        snowRafId = null;
      }
      snowLastTs = 0;
      if (snowCanvas) {
        const ctx = snowCanvas.getContext('2d');
        if (ctx) ctx.clearRect(0, 0, window.innerWidth || 800, window.innerHeight || 600);
      }
    }

    function snowTick(ts) {
      if (!holidayEnabled || document.hidden) {
        snowRafId = null;
        return;
      }
      const dtSec = snowLastTs ? Math.min(0.05, Math.max(0.001, (ts - snowLastTs) / 1000)) : 0.016;
      snowLastTs = ts;
      drawSnowFrame(dtSec, true);
      snowRafId = requestAnimationFrame(snowTick);
    }

    function startSnow() {
      if (!holidayEnabled || !snowCanvas) return;
      resizeSnowCanvas();
      if (snowflakes.length === 0) initSnowflakes();
      if (reducedMotionQuery && reducedMotionQuery.matches) {
        drawSnowFrame(0, false);
        return;
      }
      if (snowRafId === null && !document.hidden) {
        snowLastTs = 0;
        snowRafId = requestAnimationFrame(snowTick);
      }
    }

    function applyHolidayMode(enabled) {
      holidayEnabled = Boolean(enabled);
      document.body.classList.toggle('holiday-mode', holidayEnabled);
      if (holidayBtn) {
        holidayBtn.textContent = holidayEnabled ? 'Holiday: ON' : 'Holiday: OFF';
        holidayBtn.setAttribute('aria-pressed', holidayEnabled ? 'true' : 'false');
      }
      if (pageTitle) {
        pageTitle.textContent = holidayEnabled ? HOLIDAY_TITLE : DEFAULT_TITLE;
      }
      if (holidayEnabled) {
        startSnow();
      } else {
        stopSnow();
      }
    }

    if (holidayBtn) {
      holidayBtn.addEventListener('click', () => {
        const next = !holidayEnabled;
        try {
          localStorage.setItem(HOLIDAY_STORAGE_KEY, next ? '1' : '0');
        } catch (_err) {
          // Ignore storage restrictions
        }
        applyHolidayMode(next);
      });
    }
    window.addEventListener('resize', () => {
      if (holidayEnabled) {
        resizeSnowCanvas();
        if (reducedMotionQuery && reducedMotionQuery.matches) drawSnowFrame(0, false);
      }
    });
    document.addEventListener('visibilitychange', () => {
      if (!holidayEnabled) return;
      if (document.hidden) {
        if (snowRafId !== null) {
          cancelAnimationFrame(snowRafId);
          snowRafId = null;
        }
      } else {
        startSnow();
      }
    });
    applyHolidayMode(holidayEnabled);

    let cmdBusy = false;
    let cmdEnabled = true;
    let micAvailable = false;
    let micMuted = false;
    let speakerAvailable = false;
    let speakerMuted = false;

    function renderControlStatus(data) {
      cmdEnabled = Boolean(data && data.command_enabled);
      cmdBusy = Boolean(data && data.busy);
      micAvailable = Boolean(data && data.mic_available);
      micMuted = Boolean(data && data.mic_muted);
      speakerAvailable = Boolean(data && data.speaker_available);
      speakerMuted = Boolean(data && data.speaker_muted);

      const blocked = !cmdEnabled || cmdBusy;
      if (commandInput) commandInput.disabled = blocked;
      if (sendCmdBtn) sendCmdBtn.disabled = blocked;
      for (const btn of presetBtns) btn.disabled = blocked;

      if (cmdStatus) {
        if (!cmdEnabled) {
          cmdStatus.textContent = 'Commands unavailable (standalone)';
        } else if (cmdBusy) {
          cmdStatus.textContent = 'Busy...';
        } else {
          cmdStatus.textContent = 'Ready';
        }
      }
      if (micBtn) {
        micBtn.style.display = micAvailable ? '' : 'none';
        micBtn.textContent = micMuted ? 'Mic: MUTED' : 'Mic: ON';
        micBtn.setAttribute('aria-pressed', micMuted ? 'true' : 'false');
        micBtn.classList.toggle('muted', micMuted);
      }
      if (speakerBtn) {
        speakerBtn.style.display = speakerAvailable ? '' : 'none';
        speakerBtn.textContent = speakerMuted ? 'Speaker: MUTED' : 'Speaker: ON';
        speakerBtn.setAttribute('aria-pressed', speakerMuted ? 'true' : 'false');
        speakerBtn.classList.toggle('muted', speakerMuted);
      }
    }

    async function pollControlStatus() {
      try {
        const res = await fetch('/api/control-status', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        renderControlStatus(data);
      } catch (_err) {
        // Ignore transient polling failures
      }
    }

    async function sendCommand(rawText, clearInput) {
      const text = String(rawText || '').trim();
      if (!text || cmdBusy || !cmdEnabled) return;
      try {
        const res = await fetch('/api/command', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text }),
        });
        if (res.status === 202) {
          if (clearInput && commandInput) commandInput.value = '';
          renderControlStatus({
            command_enabled: true,
            busy: true,
            mic_available: micAvailable,
            mic_muted: micMuted,
            speaker_available: speakerAvailable,
            speaker_muted: speakerMuted,
          });
          pollTranscript();
          setTimeout(pollTranscript, 300);
          setTimeout(pollControlStatus, 300);
          return;
        }
        if (res.status === 409) {
          if (cmdStatus) cmdStatus.textContent = 'Busy \u2014 waiting for current command...';
          pollControlStatus();
          return;
        }
        const errData = await res.json().catch(() => ({}));
        if (cmdStatus) cmdStatus.textContent = errData.error || ('Command error (' + res.status + ')');
      } catch (_err) {
        if (cmdStatus) cmdStatus.textContent = 'Failed to reach server';
      }
    }

    if (commandForm) {
      commandForm.addEventListener('submit', (ev) => {
        ev.preventDefault();
        sendCommand(commandInput ? commandInput.value : '', true);
      });
    }
    for (const btn of presetBtns) {
      btn.addEventListener('click', () => {
        sendCommand(btn.getAttribute('data-cmd') || btn.textContent || '', false);
      });
    }
    if (micBtn) {
      micBtn.addEventListener('click', async () => {
        if (!micAvailable) return;
        try {
          const res = await fetch('/api/mic', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ muted: !micMuted }),
          });
          if (!res.ok) return;
          const data = await res.json();
          renderControlStatus({
            command_enabled: cmdEnabled,
            busy: cmdBusy,
            mic_available: data.mic_available,
            mic_muted: data.mic_muted,
            speaker_available: speakerAvailable,
            speaker_muted: speakerMuted,
          });
        } catch (_err) {
          // Ignore transient failures
        }
      });
    }
    if (speakerBtn) {
      speakerBtn.addEventListener('click', async () => {
        if (!speakerAvailable) return;
        try {
          const res = await fetch('/api/speaker', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ muted: !speakerMuted }),
          });
          if (!res.ok) return;
          const data = await res.json();
          renderControlStatus({
            command_enabled: cmdEnabled,
            busy: cmdBusy,
            mic_available: micAvailable,
            mic_muted: micMuted,
            speaker_available: data.speaker_available,
            speaker_muted: data.speaker_muted,
          });
        } catch (_err) {
          // Ignore transient failures
        }
      });
    }
    pollControlStatus();
    setInterval(pollControlStatus, 1000);
  </script>
</body>
</html>
"""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class WebMonitorServer:
    """Thread-safe, non-blocking HTTP server for live webcam streams and debug images."""

    def __init__(
        self,
        cameras: Any,
        cfg: dict[str, Any] | None = None,
        *,
        wrist_cfg: dict[str, Any] | None = None,
    ) -> None:
        c = cfg or {}
        self.cameras = cameras
        self.enabled = bool(c.get("enabled", True))
        self.host = str(c.get("host", "0.0.0.0") or "0.0.0.0")
        self.port = int(c.get("port", 8080))
        self.fps = max(0.5, min(20.0, float(c.get("fps", 8.0))))
        self.jpeg_quality = max(30, min(95, int(c.get("jpeg_quality", 75))))
        max_w = c.get("max_width", 640)
        self.max_width: int | None = int(max_w) if max_w is not None and int(max_w) > 0 else None
        self.debug_dir = Path(str(c.get("debug_dir", "data")))
        self.max_stream_clients = max(1, int(c.get("max_stream_clients", 4)))

        self.bound_port: int | None = None
        self.instance_id: str = uuid.uuid4().hex[:12]
        self._stop_event = threading.Event()
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stream_lock = threading.Lock()
        self._active_streams: dict[str, int] = {cam: 0 for cam in VALID_CAMERAS}
        self._transcript_lock = threading.Lock()
        self._transcript: deque[dict[str, Any]] = deque(
            maxlen=max(3, int(c.get("max_transcript_entries", 50)))
        )
        self._transcript_seq = 0
        self._overlay_lock = threading.Lock()
        self._plan_overlay: dict[str, Any] | None = None
        self._wrist_overlay: dict[str, Any] = {
            "wrist_cfg": dict(wrist_cfg) if isinstance(wrist_cfg, dict) else {},
            "pitch_deg": -90.0,
            "status_label": "WRIST -90deg",
            "centroid_uv": None,
            "centroid_ts": 0.0,
        }
        self._cmd_lock = threading.Lock()
        self._cmd_busy = False
        self._cmd_active_text = ""
        self._on_command: Any = None
        self._get_mic_muted: Any = None
        self._set_mic_muted: Any = None
        self._get_speaker_muted: Any = None
        self._set_speaker_muted: Any = None

    def configure_controls(
        self,
        *,
        on_command: Any = None,
        get_mic_muted: Any = None,
        set_mic_muted: Any = None,
        get_speaker_muted: Any = None,
        set_speaker_muted: Any = None,
    ) -> None:
        """Attach runtime command-execution, manual mic-mute, and speaker-mute callbacks."""
        with self._cmd_lock:
            self._on_command = on_command
            self._get_mic_muted = get_mic_muted
            self._set_mic_muted = set_mic_muted
            self._get_speaker_muted = get_speaker_muted
            self._set_speaker_muted = set_speaker_muted

    def try_begin_command(self, text: str = "") -> bool:
        """Mark the butler busy if currently idle; returns False if another command is active."""
        with self._cmd_lock:
            if self._cmd_busy:
                return False
            self._cmd_busy = True
            self._cmd_active_text = str(text).strip()[:120]
            return True

    def end_command(self) -> None:
        """Release the busy lock when the active command completes."""
        with self._cmd_lock:
            self._cmd_busy = False
            self._cmd_active_text = ""

    def get_control_status(self) -> dict[str, Any]:
        """Return web command readiness, busy state, and optional voice mic/speaker mute status."""
        with self._cmd_lock:
            on_cmd = self._on_command
            busy = self._cmd_busy
            active_text = self._cmd_active_text
            get_mic = self._get_mic_muted
            set_mic = self._set_mic_muted
            get_spk = self._get_speaker_muted
            set_spk = self._set_speaker_muted
        mic_available = get_mic is not None and set_mic is not None
        mic_muted = False
        if mic_available:
            try:
                mic_muted = bool(get_mic())
            except Exception:
                mic_muted = False
        speaker_available = get_spk is not None and set_spk is not None
        speaker_muted = False
        if speaker_available:
            try:
                speaker_muted = bool(get_spk())
            except Exception:
                speaker_muted = False
        return {
            "command_enabled": on_cmd is not None,
            "busy": busy,
            "active_command": active_text,
            "mic_available": mic_available,
            "mic_muted": mic_muted,
            "speaker_available": speaker_available,
            "speaker_muted": speaker_muted,
        }

    def submit_command(self, text: str) -> tuple[HTTPStatus, dict[str, Any]]:
        """Dispatch one web text command on a daemon worker unless busy or unconfigured."""
        clean = str(text).strip()
        if not clean:
            return HTTPStatus.BAD_REQUEST, {"error": "empty_command"}
        with self._cmd_lock:
            on_cmd = self._on_command
            if on_cmd is None:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "commands_disabled"}
            if self._cmd_busy:
                return HTTPStatus.CONFLICT, {"error": "busy", "active_command": self._cmd_active_text}
            self._cmd_busy = True
            self._cmd_active_text = clean[:120]

        def _worker() -> None:
            try:
                on_cmd(clean)
            except Exception:
                logger.exception("Web command execution failed for %r", clean)
            finally:
                self.end_command()

        threading.Thread(target=_worker, name="web-command-exec", daemon=True).start()
        return HTTPStatus.ACCEPTED, {"status": "accepted", "text": clean, "busy": True}

    def set_mic_muted(self, muted: bool) -> tuple[HTTPStatus, dict[str, Any]]:
        """Toggle persistent room mic mute via configured callback."""
        with self._cmd_lock:
            set_mic = self._set_mic_muted
        if set_mic is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "mic_unavailable"}
        state = bool(set_mic(bool(muted)))
        return HTTPStatus.OK, {"mic_available": True, "mic_muted": state}

    def set_speaker_muted(self, muted: bool) -> tuple[HTTPStatus, dict[str, Any]]:
        """Toggle speaker audio output mute via configured callback."""
        with self._cmd_lock:
            set_spk = self._set_speaker_muted
        if set_spk is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "speaker_unavailable"}
        state = bool(set_spk(bool(muted)))
        return HTTPStatus.OK, {"speaker_available": True, "speaker_muted": state}

    def set_plan_overlay(
        self,
        *,
        active_action: Any,
        active_targets: Any,
        calibration: Any,
        path_uv: list[tuple[int, int]] | None = None,
        queued_actions: list[Any] | None = None,
        rejected: list[tuple[Any, str]] | None = None,
        status_label: str = "",
    ) -> None:
        """Update the active overhead plan overlay shown on live preview streams."""
        with self._overlay_lock:
            self._plan_overlay = {
                "active_action": active_action,
                "active_targets": active_targets,
                "calibration": calibration,
                "path_uv": list(path_uv or ()),
                "queued_actions": list(queued_actions or ()),
                "rejected": list(rejected or ()),
                "status_label": str(status_label),
                "expires_at": None,
            }

    def mark_plan_idle(self, *, linger_s: float = 15.0) -> None:
        """Mark the current plan finished so the overhead overlay clears after `linger_s`."""
        with self._overlay_lock:
            if self._plan_overlay is not None:
                cur_label = str(self._plan_overlay.get("status_label") or "PLAN").rstrip()
                if not cur_label.endswith("[DONE]"):
                    cur_label = f"{cur_label} [DONE]"
                self._plan_overlay = {
                    **self._plan_overlay,
                    "status_label": cur_label,
                    "expires_at": time.monotonic() + max(0.0, float(linger_s)),
                }
            self._wrist_overlay = {
                **self._wrist_overlay,
                "pitch_deg": -90.0,
                "status_label": "WRIST -90deg",
                "centroid_uv": None,
                "centroid_ts": 0.0,
            }

    def set_wrist_overlay(
        self,
        *,
        pitch_deg: float = -90.0,
        status_label: str = "",
        centroid_uv: tuple[float, float] | None = None,
        update_centroid: bool = False,
    ) -> None:
        """Update the live wrist HUD pitch profile and optional centering centroid."""
        with self._overlay_lock:
            updated = {
                **self._wrist_overlay,
                "pitch_deg": float(pitch_deg),
                "status_label": str(status_label) if status_label else f"WRIST {float(pitch_deg):.0f}deg",
            }
            if update_centroid:
                updated["centroid_uv"] = centroid_uv
                updated["centroid_ts"] = time.monotonic() if centroid_uv is not None else 0.0
            self._wrist_overlay = updated

    def record_event(self, kind: str, text: str) -> None:
        """Append a heard/spoken line to the transcript ring buffer."""
        msg = str(text).strip()
        if not msg:
            return
        with self._transcript_lock:
            self._transcript_seq += 1
            self._transcript.append(
                {
                    "seq": self._transcript_seq,
                    "kind": kind,
                    "text": msg,
                    "ts_ms": int(time.time() * 1000),
                }
            )

    def record_heard(self, text: str) -> None:
        """Record a phrase heard by Whisper ASR or typed into CLI."""
        self.record_event("heard", text)

    def record_say(self, text: str) -> None:
        """Record a phrase the butler is about to speak."""
        self.record_event("say", text)

    def get_transcript(self) -> list[dict[str, Any]]:
        """Return buffered transcript entries oldest-to-newest."""
        with self._transcript_lock:
            return list(self._transcript)

    def __enter__(self) -> WebMonitorServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def _capture_preview_jpeg(self, cam_name: str, *, overlay: bool = True) -> bytes | None:
        frame = self.cameras.capture_preview(cam_name)
        if frame is None:
            return None
        vis = frame
        if overlay:
            with self._overlay_lock:
                plan_state = dict(self._plan_overlay) if self._plan_overlay is not None else None
                wrist_state = dict(self._wrist_overlay)
            if cam_name == "overhead":
                vis = draw_overhead_plan_overlay(frame, plan_state)
            elif cam_name == "wrist":
                vis = draw_wrist_hud_overlay(frame, wrist_state)
        return DualCameraRig.encode_jpeg(vis, quality=self.jpeg_quality, max_width=self.max_width)

    def _acquire_stream_slot(self, cam_name: str) -> bool:
        with self._stream_lock:
            cur = self._active_streams.get(cam_name, 0)
            if cur >= self.max_stream_clients:
                return False
            self._active_streams[cam_name] = cur + 1
            return True

    def _release_stream_slot(self, cam_name: str) -> None:
        with self._stream_lock:
            self._active_streams[cam_name] = max(0, self._active_streams.get(cam_name, 1) - 1)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        monitor = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("WebMonitor HTTP: " + format, *args)

            def _send_bytes(
                self,
                body: bytes,
                *,
                status: HTTPStatus = HTTPStatus.OK,
                content_type: str = "text/plain; charset=utf-8",
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self._send_bytes(raw, status=status, content_type="application/json")

            def _read_json_body(self, max_bytes: int = 4096) -> dict[str, Any] | None:
                raw_len = self.headers.get("Content-Length", "").strip()
                if not raw_len:
                    return {}
                try:
                    length = int(raw_len)
                except ValueError:
                    return None
                if length < 0 or length > max_bytes:
                    return None
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None
                return parsed if isinstance(parsed, dict) else None

            def _serve_debug_file(self, raw_rel: str) -> None:
                name = unquote(raw_rel)
                if not name or "/" in name or "\\" in name or ".." in name or Path(name).name != name:
                    self._send_json({"error": "invalid_filename"}, status=HTTPStatus.BAD_REQUEST)
                    return
                ext = Path(name).suffix.lower()
                if ext not in ALLOWED_IMAGE_EXTS:
                    self._send_json({"error": "unsupported_extension"}, status=HTTPStatus.BAD_REQUEST)
                    return
                root = monitor.debug_dir.resolve()
                target = (root / name).resolve()
                if target.parent != root:
                    self._send_json({"error": "invalid_path"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if not target.is_file():
                    self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
                    return
                ctype = "image/png" if ext == ".png" else "image/jpeg"
                self._send_bytes(target.read_bytes(), content_type=ctype)

            def _serve_stream(self, cam_name: str, *, overlay: bool = True) -> None:
                if not monitor._acquire_stream_slot(cam_name):
                    self._send_json({"error": "too_many_stream_clients"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                interval_s = 1.0 / monitor.fps
                try:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while not monitor._stop_event.is_set():
                        t0 = time.monotonic()
                        jpg = monitor._capture_preview_jpeg(cam_name, overlay=overlay)
                        if jpg is not None:
                            part_head = (
                                f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                            ).encode("ascii")
                            self.wfile.write(part_head)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        elapsed = time.monotonic() - t0
                        remaining = max(0.01, interval_s - elapsed)
                        if monitor._stop_event.wait(remaining):
                            break
                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                    pass
                finally:
                    monitor._release_stream_slot(cam_name)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlsplit(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)
                overlay = qs.get("overlay", ["1"])[0].lower() not in ("0", "false", "off")
                if path == "/" or path == "/index.html":
                    self._send_bytes(_DASHBOARD_HTML.encode("utf-8"), content_type="text/html; charset=utf-8")
                    return
                if path == "/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "instance_id": monitor.instance_id,
                            "cameras": list(VALID_CAMERAS),
                            "debug_dir": str(monitor.debug_dir),
                        }
                    )
                    return
                if path == "/api/debug-images":
                    self._send_json({"images": list_debug_images(monitor.debug_dir)})
                    return
                if path == "/api/transcript":
                    self._send_json({"entries": monitor.get_transcript()})
                    return
                if path == "/api/control-status":
                    self._send_json(monitor.get_control_status())
                    return
                if path.startswith("/debug/"):
                    self._serve_debug_file(path[len("/debug/") :])
                    return
                if path.startswith("/snapshot/"):
                    cam = path[len("/snapshot/") :]
                    if cam not in VALID_CAMERAS:
                        self._send_json({"error": "unknown_camera"}, status=HTTPStatus.NOT_FOUND)
                        return
                    jpg = monitor._capture_preview_jpeg(cam, overlay=overlay)
                    if jpg is None:
                        self._send_json({"error": "no_frame"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_bytes(jpg, content_type="image/jpeg")
                    return
                if path.startswith("/stream/"):
                    cam = path[len("/stream/") :]
                    if cam not in VALID_CAMERAS:
                        self._send_json({"error": "unknown_camera"}, status=HTTPStatus.NOT_FOUND)
                        return
                    self._serve_stream(cam, overlay=overlay)
                    return
                self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                if path not in ("/api/command", "/api/mic", "/api/speaker"):
                    self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
                    return
                data = self._read_json_body()
                if data is None:
                    self._send_json({"error": "invalid_json"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if path == "/api/command":
                    status, payload = monitor.submit_command(str(data.get("text", "")))
                    self._send_json(payload, status=status)
                    return
                if not isinstance(data.get("muted"), bool):
                    self._send_json({"error": "invalid_muted_flag"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if path == "/api/mic":
                    status, payload = monitor.set_mic_muted(bool(data["muted"]))
                else:
                    status, payload = monitor.set_speaker_muted(bool(data["muted"]))
                self._send_json(payload, status=status)

        return _Handler

    def start(self) -> bool:
        """Bind the HTTP server and launch its background daemon thread."""
        if not self.enabled or self._server is not None:
            return False
        self._stop_event.clear()
        try:
            server = _ReusableThreadingHTTPServer((self.host, self.port), self._make_handler())
        except OSError as exc:
            logger.warning("Web monitor could not bind %s:%s (%s); continuing without it.", self.host, self.port, exc)
            return False
        self._server = server
        self.bound_port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="web-monitor-http",
            daemon=True,
        )
        self._thread.start()
        logger.info("Web monitor listening on http://%s:%d", self.host, self.bound_port)
        return True

    def stop(self) -> None:
        """Shut down active MJPEG streams and stop the HTTP server."""
        self._stop_event.set()
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone webcam + debug image HTTP monitor")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--debug-dir", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = load_hardware_config(args.config)
    wcfg = dict(cfg.get("web_monitor") or {})
    wcfg["enabled"] = True
    if args.host is not None:
        wcfg["host"] = args.host
    if args.port is not None:
        wcfg["port"] = args.port
    if args.debug_dir is not None:
        wcfg["debug_dir"] = args.debug_dir

    with DualCameraRig(cfg["cameras"]) as cameras:
        wrist_cfg = (cfg.get("workspace") or {}).get("wrist_servo")
        monitor = WebMonitorServer(cameras, wcfg, wrist_cfg=wrist_cfg)
        if not monitor.start():
            raise SystemExit(1)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            monitor.stop()


if __name__ == "__main__":
    main()
