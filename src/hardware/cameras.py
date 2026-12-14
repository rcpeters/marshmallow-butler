"""Dual USB webcam MJPEG capture with stale-buffer flushing."""

from __future__ import annotations

import atexit
import logging
import shutil
import subprocess
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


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
    max_dark_std = float(c.get("max_dark_std", 6.5))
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
        and std_luma <= max_dark_std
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
    if mean_luma < 15.0 and dyn_range < 25.0 and std_luma < 6.5:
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
    flush_frames: int = 4
    v4l2_controls: tuple[tuple[str, int], ...] = ()


def _apply_v4l2_controls(spec: CameraSpec) -> None:
    """Apply optional V4L2 camera controls (e.g. low-light auto-exposure) via `v4l2-ctl`."""
    if not spec.v4l2_controls or not isinstance(spec.device, str) or not spec.device.startswith("/dev/"):
        return
    v4l2_bin = shutil.which("v4l2-ctl")
    if v4l2_bin is None:
        return

    ctrl_arg = ",".join(f"{name}={val}" for name, val in spec.v4l2_controls)
    try:
        res = subprocess.run(
            [v4l2_bin, "-d", spec.device, f"--set-ctrl={ctrl_arg}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if res.returncode != 0 and len(spec.v4l2_controls) > 1:
            for name, val in spec.v4l2_controls:
                subprocess.run(
                    [v4l2_bin, "-d", spec.device, f"--set-ctrl={name}={val}"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Skipping V4L2 controls for %s (%s)", spec.name, exc)


def _open_capture(spec: CameraSpec) -> Any:
    """Open and configure one V4L2 VideoCapture device with minimal buffer size."""
    cap = cv2.VideoCapture(spec.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(spec.device)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {spec.name} camera at {spec.device!r}.")

    fourcc_code = cv2.VideoWriter_fourcc(*spec.fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, spec.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, spec.height)
    cap.set(cv2.CAP_PROP_FPS, spec.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    _apply_v4l2_controls(spec)
    return cap


def _read_with_blank_retry(
    cap: Any, initial_frame: np.ndarray | None, timeout_s: float = 1.5
) -> np.ndarray | None:
    """Retry reads briefly if frame is missing or auto-exposure returned blank/washed-out."""
    frame = initial_frame
    if frame is None or is_frame_blank_or_washed_out(frame)[0]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
                if not is_frame_blank_or_washed_out(candidate)[0]:
                    break
            time.sleep(0.03)
    return frame


class DualCameraRig:
    """Persistent or on-demand snapshot capture for overhead and wrist USB webcams."""

    def __init__(self, cams_cfg: dict[str, Any]) -> None:
        self.overhead = self._spec_from_dict("overhead", cams_cfg["overhead"])
        self.wrist = self._spec_from_dict("wrist", cams_cfg["wrist"])
        self._persistent = bool(cams_cfg.get("persistent", True))
        self._handles: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = {
            "overhead": threading.Lock(),
            "wrist": threading.Lock(),
        }
        self._latest_frames: dict[str, tuple[np.ndarray, float]] = {}
        self._latest_lock = threading.Lock()
        self._robot_busy: dict[str, int] = {"overhead": 0, "wrist": 0}
        rig_ref = weakref.ref(self)

        def _cleanup_on_exit() -> None:
            rig = rig_ref()
            if rig is not None:
                rig.close()

        atexit.register(_cleanup_on_exit)

    def __enter__(self) -> DualCameraRig:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _close_handle(self, name: str) -> None:
        cap = self._handles.pop(name, None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def close(self) -> None:
        """Release any persistent open camera handles."""
        for name in list(self._locks):
            with self._locks[name]:
                self._close_handle(name)

    def _record_latest(self, name: str, frame: np.ndarray) -> None:
        with self._latest_lock:
            self._latest_frames[name] = (frame, time.time())

    def _adjust_robot_busy(self, name: str, delta: int) -> None:
        with self._latest_lock:
            self._robot_busy[name] = max(0, self._robot_busy.get(name, 0) + delta)

    def _is_robot_busy(self, name: str) -> bool:
        with self._latest_lock:
            return self._robot_busy.get(name, 0) > 0

    def get_latest_frame(self, name: str) -> tuple[np.ndarray | None, float]:
        """Return `(frame_bgr, unix_ts)` for the last cached frame without locking hardware."""
        with self._latest_lock:
            entry = self._latest_frames.get(name)
            return entry if entry is not None else (None, 0.0)

    @staticmethod
    def _spec_from_dict(name: str, cfg: dict[str, Any]) -> CameraSpec:
        dev: str | int = cfg["device"]
        if isinstance(dev, str) and dev.isdigit():
            dev = int(dev)
        raw_ctrls = cfg.get("v4l2_controls")
        v4l2_controls = (
            tuple((str(k), int(v)) for k, v in raw_ctrls.items())
            if isinstance(raw_ctrls, dict)
            else ()
        )
        return CameraSpec(
            name=name,
            device=dev,
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            fps=int(cfg["fps"]),
            fourcc=str(cfg.get("fourcc", "MJPG")),
            warmup_frames=int(cfg.get("warmup_frames", 5)),
            flush_frames=int(cfg.get("flush_frames", 4)),
            v4l2_controls=v4l2_controls,
        )

    @staticmethod
    def _read_warmup_frame(cap: Any, spec: CameraSpec) -> np.ndarray | None:
        frame: np.ndarray | None = None
        for _ in range(max(1, spec.warmup_frames)):
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
        return _read_with_blank_retry(cap, frame, timeout_s=1.5)

    @classmethod
    def _open_and_warmup_handle(cls, spec: CameraSpec) -> tuple[Any, np.ndarray]:
        cap = _open_capture(spec)
        try:
            frame = cls._read_warmup_frame(cap, spec)
            if frame is None:
                raise RuntimeError(f"Camera {spec.name} ({spec.device!r}) returned no frames.")
            return cap, frame
        except Exception:
            try:
                cap.release()
            except Exception:
                pass
            raise

    @staticmethod
    def _read_warm_handle(cap: Any, spec: CameraSpec) -> np.ndarray | None:
        """Drain buffered frames via grab() and return a fresh non-blank frame, or None to reopen."""
        frame: np.ndarray | None = None
        if hasattr(cap, "grab") and hasattr(cap, "retrieve"):
            for _ in range(max(1, spec.flush_frames)):
                t0 = time.monotonic()
                ok = cap.grab()
                dt = time.monotonic() - t0
                if not ok:
                    return None
                if dt >= 0.025:
                    ok_ret, candidate = cap.retrieve()
                    if ok_ret and candidate is not None:
                        frame = candidate
                    break
        if frame is None:
            ok, candidate = cap.read()
            if not ok or candidate is None:
                return None
            frame = candidate
        return _read_with_blank_retry(cap, frame, timeout_s=1.5)

    def _capture_persistent(self, spec: CameraSpec) -> np.ndarray:
        self._adjust_robot_busy(spec.name, 1)
        try:
            if not self._persistent:
                frame = self._capture_spec(spec)
                self._record_latest(spec.name, frame)
                return frame
            lock = self._locks.setdefault(spec.name, threading.Lock())
            with lock:
                cap = self._handles.get(spec.name)
                if cap is not None and cap.isOpened():
                    frame = self._read_warm_handle(cap, spec)
                    if frame is not None:
                        self._record_latest(spec.name, frame)
                        return frame
                    logger.warning("Warm read failed on %s camera; reopening handle.", spec.name)
                    self._close_handle(spec.name)

                cap, frame = self._open_and_warmup_handle(spec)
                self._handles[spec.name] = cap
                self._record_latest(spec.name, frame)
                return frame
        finally:
            self._adjust_robot_busy(spec.name, -1)

    def capture_preview(self, name: str, *, allow_open: bool = True) -> np.ndarray | None:
        """Grab one non-blocking preview frame, yielding immediately to robot captures."""
        if name not in ("overhead", "wrist"):
            raise ValueError(f"Unknown camera name: {name!r}")
        spec = self.overhead if name == "overhead" else self.wrist
        if self._is_robot_busy(spec.name):
            return self.get_latest_frame(spec.name)[0]
        lock = self._locks.setdefault(spec.name, threading.Lock())
        if not lock.acquire(blocking=False):
            return self.get_latest_frame(spec.name)[0]
        try:
            if self._is_robot_busy(spec.name):
                return self.get_latest_frame(spec.name)[0]
            cap = self._handles.get(spec.name)
            if cap is not None and cap.isOpened():
                ok, candidate = cap.read()
                if ok and candidate is not None:
                    self._record_latest(spec.name, candidate)
                    return candidate
                return self.get_latest_frame(spec.name)[0]
            if allow_open and self._persistent:
                cap, frame = self._open_and_warmup_handle(spec)
                self._handles[spec.name] = cap
                self._record_latest(spec.name, frame)
                return frame
            return self.get_latest_frame(spec.name)[0]
        except Exception as exc:
            logger.debug("Preview capture failed on %s (%s); serving cached frame.", spec.name, exc)
            return self.get_latest_frame(spec.name)[0]
        finally:
            lock.release()

    @classmethod
    def _capture_spec(cls, spec: CameraSpec) -> np.ndarray:
        cap = _open_capture(spec)
        try:
            frame = cls._read_warmup_frame(cap, spec)
            if frame is None:
                raise RuntimeError(f"Camera {spec.name} ({spec.device!r}) returned no frames.")
            return frame
        finally:
            cap.release()

    def capture_overhead(self) -> np.ndarray:
        """Capture one fresh BGR frame from the overhead webcam."""
        return self._capture_persistent(self.overhead)

    def capture_wrist(self) -> np.ndarray:
        """Capture one fresh BGR frame from the wrist webcam."""
        return self._capture_persistent(self.wrist)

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
