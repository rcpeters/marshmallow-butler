"""Dual USB webcam MJPEG capture with stale-buffer flushing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class LensCoverCheckResult:
    """Image-statistics check indicating whether a camera lens cover appears to be on."""

    camera_name: str
    covered: bool
    mean_luma: float
    std_luma: float
    dynamic_range: float
    laplacian_var: float
    reason: str


def detect_lens_cover(
    frame_bgr: np.ndarray,
    camera_name: str = "camera",
    cfg: dict[str, Any] | None = None,
) -> LensCoverCheckResult:
    """Detect whether a captured frame looks blocked by an opaque or frosted lens cover."""
    if frame_bgr is None or frame_bgr.size == 0:
        return LensCoverCheckResult(camera_name, True, 0.0, 0.0, 0.0, 0.0, "empty_frame")

    c = cfg or {}
    max_dark_mean = float(c.get("max_dark_mean", 20.0))
    max_dark_range = float(c.get("max_dark_range", 35.0))
    max_flat_std = float(c.get("max_flat_std", 7.5))
    max_flat_range = float(c.get("max_flat_range", 26.0))
    max_flat_lap_var = float(c.get("max_flat_lap_var", 15.0))

    h, w = frame_bgr.shape[:2]
    if h >= 40 and w >= 40:
        crop = frame_bgr[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    else:
        crop = frame_bgr

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    p05, p95 = np.percentile(gray, [5.0, 95.0])
    dynamic_range = float(p95 - p05)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    laplacian_var = float(cv2.Laplacian(blurred, cv2.CV_64F).var())

    is_dark_cap = (
        mean_luma <= max_dark_mean
        and dynamic_range <= max_dark_range
        and laplacian_var <= max_flat_lap_var
    )
    is_flat_cover = (
        std_luma <= max_flat_std
        and dynamic_range <= max_flat_range
        and laplacian_var <= max_flat_lap_var
    )
    if is_dark_cap:
        reason = "dark_cap"
    elif is_flat_cover:
        reason = "flat_cover"
    else:
        reason = "ok"

    return LensCoverCheckResult(
        camera_name=camera_name,
        covered=bool(is_dark_cap or is_flat_cover),
        mean_luma=mean_luma,
        std_luma=std_luma,
        dynamic_range=dynamic_range,
        laplacian_var=laplacian_var,
        reason=reason,
    )


def is_frame_blank_or_washed_out(frame_bgr: np.ndarray | None) -> tuple[bool, str]:
    """Return `(True, reason)` if a captured frame is empty, flat, too dark, or blown-out white."""
    if frame_bgr is None or frame_bgr.size == 0:
        return True, "empty"
    h, w = frame_bgr.shape[:2]
    crop = (
        frame_bgr[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
        if (h >= 40 and w >= 40)
        else frame_bgr
    )
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    p05, p95 = np.percentile(gray, [5.0, 95.0])
    dyn_range = float(p95 - p05)
    if mean_luma < 15.0 and dyn_range < 25.0:
        return True, "too_dark"
    if mean_luma > 242.0 and dyn_range < 25.0:
        return True, "overexposed"
    if std_luma < 4.0 and dyn_range < 12.0:
        return True, "flat_blank"
    return False, "ok"


@dataclass(frozen=True)
class CameraSpec:
    """Configuration for one V4L2 USB webcam."""

    name: str
    device: str | int
    width: int
    height: int
    fps: int
    fourcc: str = "MJPG"
    warmup_frames: int = 5


class DualCameraRig:
    """On-demand snapshot capture for overhead and wrist USB webcams."""

    def __init__(self, cams_cfg: dict[str, Any]) -> None:
        self.overhead = self._spec_from_dict("overhead", cams_cfg["overhead"])
        self.wrist = self._spec_from_dict("wrist", cams_cfg["wrist"])

    @staticmethod
    def _spec_from_dict(name: str, cfg: dict[str, Any]) -> CameraSpec:
        dev: str | int = cfg["device"]
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)
        return CameraSpec(
            name=name,
            device=dev,
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            fps=int(cfg["fps"]),
            fourcc=str(cfg.get("fourcc", "MJPG")),
            warmup_frames=int(cfg.get("warmup_frames", 5)),
        )

    @staticmethod
    def _capture_spec(spec: CameraSpec) -> np.ndarray:
        cap = cv2.VideoCapture(spec.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(spec.device)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {spec.name} camera at {spec.device!r}.")

        try:
            fourcc_code = cv2.VideoWriter_fourcc(*spec.fourcc)
            cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, spec.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, spec.height)
            cap.set(cv2.CAP_PROP_FPS, spec.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            frame: np.ndarray | None = None
            for _ in range(max(1, spec.warmup_frames)):
                ok, candidate = cap.read()
                if ok and candidate is not None:
                    frame = candidate

            # Retry until auto-exposure settles or UVC webcam finishes cold-open spin-up
            if frame is None or is_frame_blank_or_washed_out(frame)[0]:
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    ok, candidate = cap.read()
                    if ok and candidate is not None:
                        frame = candidate
                        if not is_frame_blank_or_washed_out(candidate)[0]:
                            break
                    time.sleep(0.03)

            if frame is None:
                raise RuntimeError(f"Camera {spec.name} ({spec.device!r}) returned no frames.")
            return frame
        finally:
            cap.release()

    def capture_overhead(self) -> np.ndarray:
        """Capture one fresh BGR frame from the overhead webcam."""
        return self._capture_spec(self.overhead)

    def capture_wrist(self) -> np.ndarray:
        """Capture one fresh BGR frame from the wrist webcam."""
        return self._capture_spec(self.wrist)

    def check_lens_covers(
        self,
        check_wrist: bool = True,
        cover_cfg: dict[str, Any] | None = None,
    ) -> list[LensCoverCheckResult]:
        """Capture snapshot(s) and check overhead (and optionally wrist) for lens covers."""
        results = [detect_lens_cover(self.capture_overhead(), "overhead", cover_cfg)]
        if check_wrist:
            results.append(detect_lens_cover(self.capture_wrist(), "wrist", cover_cfg))
        return results

    @staticmethod
    def encode_jpeg(frame_bgr: np.ndarray, quality: int = 90, max_width: int | None = None) -> bytes:
        """Encode BGR image to JPEG bytes, optionally downscaling to `max_width`."""
        img = frame_bgr
        if max_width is not None and max_width > 0 and frame_bgr.shape[1] > max_width:
            scale = float(max_width) / float(frame_bgr.shape[1])
            new_h = max(1, int(round(frame_bgr.shape[0] * scale)))
            img = cv2.resize(frame_bgr, (int(max_width), new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode camera frame.")
        return buf.tobytes()
