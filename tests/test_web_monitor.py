"""Offline tests for non-blocking webcam preview sharing and HTTP debug monitor."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from src.config import load_hardware_config
from src.hardware.cameras import DualCameraRig
from src.web_monitor import WebMonitorServer


class _FakeCap:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame
        self.read_calls = 0

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        self.read_calls += 1
        return True, self.frame

    def release(self) -> None:
        pass


class _StubCameras:
    def __init__(self, overhead_frame: np.ndarray, wrist_frame: np.ndarray) -> None:
        self.frames = {"overhead": overhead_frame, "wrist": wrist_frame}

    def capture_preview(self, name: str, *, allow_open: bool = True) -> np.ndarray | None:
        del allow_open
        return self.frames.get(name)


def _sample_cams_cfg() -> dict[str, Any]:
    return {
        "overhead": {"device": "/dev/video0", "width": 640, "height": 480, "fps": 30, "warmup_frames": 1},
        "wrist": {"device": "/dev/video2", "width": 640, "height": 480, "fps": 30, "warmup_frames": 1},
    }


def test_dual_camera_rig_capture_preview_yields_to_robot_and_updates_cache() -> None:
    """Preview capture must never block robot locks and should update the cached frame when idle."""
    rig = DualCameraRig(_sample_cams_cfg())
    try:
        cached = np.full((60, 80, 3), 50, dtype=np.uint8)
        live = np.full((60, 80, 3), 180, dtype=np.uint8)
        cap = _FakeCap(live)
        rig._handles["overhead"] = cap
        rig._record_latest("overhead", cached)

        # 1) When robot lock is held, capture_preview immediately returns cached frame without calling cap.read()
        rig._locks["overhead"].acquire()
        try:
            got_locked = rig.capture_preview("overhead", allow_open=False)
            assert got_locked is cached
            assert cap.read_calls == 0
        finally:
            rig._locks["overhead"].release()

        # 2) When _robot_busy > 0, capture_preview immediately returns cached frame
        rig._adjust_robot_busy("overhead", 1)
        try:
            got_busy = rig.capture_preview("overhead", allow_open=False)
            assert got_busy is cached
            assert cap.read_calls == 0
        finally:
            rig._adjust_robot_busy("overhead", -1)

        # 3) When idle, capture_preview reads one frame from open handle and updates latest cache
        got_idle = rig.capture_preview("overhead", allow_open=False)
        assert got_idle is live
        assert cap.read_calls == 1
        latest_frame, latest_ts = rig.get_latest_frame("overhead")
        assert latest_frame is live
        assert latest_ts > 0.0
    finally:
        rig.close()


def test_web_monitor_routes_mjpeg_stream_debug_files_and_port_conflict(tmp_path: Path) -> None:
    """HTTP monitor serves dashboard, snapshots, MJPEG streams, debug images, and handles conflicts safely."""
    over = np.full((120, 160, 3), (40, 120, 40), dtype=np.uint8)
    wrist = np.full((120, 160, 3), (120, 40, 40), dtype=np.uint8)
    cams = _StubCameras(over, wrist)

    # Seed debug directory (standard files + extra file)
    plan_png = tmp_path / "last_plan_debug.png"
    plan_png.write_bytes(b"\x89PNG\r\n\x1a\nplan1")
    pocket_jpg = tmp_path / "wrist_pocket_debug.jpg"
    pocket_jpg.write_bytes(b"\xff\xd8\xff\xd9")
    extra_jpg = tmp_path / "custom_extra.jpg"
    extra_jpg.write_bytes(b"\xff\xd8\xffextra")

    server = WebMonitorServer(
        cams,
        {
            "enabled": True,
            "host": "127.0.0.1",
            "port": 0,
            "fps": 10.0,
            "jpeg_quality": 75,
            "max_width": 160,
            "debug_dir": str(tmp_path),
        },
    )
    assert server.start() is True
    assert server.bound_port is not None
    base = f"http://127.0.0.1:{server.bound_port}"

    try:
        # 1) HTML dashboard
        with urllib.request.urlopen(f"{base}/", timeout=3.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "/stream/overhead" in html
            assert "/stream/wrist" in html
            assert "/api/debug-images" in html

        # 2) Health JSON
        with urllib.request.urlopen(f"{base}/health", timeout=3.0) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["cameras"] == ["overhead", "wrist"]

        # 3) Debug listing order + overwrite mtime refresh
        with urllib.request.urlopen(f"{base}/api/debug-images", timeout=3.0) as resp:
            listing = json.loads(resp.read().decode("utf-8"))["images"]
        names = [item["name"] for item in listing]
        assert names == ["last_plan_debug.png", "wrist_pocket_debug.jpg", "custom_extra.jpg"]
        old_mtime = listing[0]["mtime_ms"]

        plan_png.write_bytes(b"\x89PNG\r\n\x1a\nplan2")
        new_sec = (old_mtime / 1000.0) + 5.0
        os.utime(plan_png, (new_sec, new_sec))
        with urllib.request.urlopen(f"{base}/api/debug-images", timeout=3.0) as resp:
            listing2 = json.loads(resp.read().decode("utf-8"))["images"]
        assert listing2[0]["mtime_ms"] > old_mtime

        # 4) Debug image bytes & traversal protection
        with urllib.request.urlopen(f"{base}/debug/last_plan_debug.png", timeout=3.0) as resp:
            assert resp.status == 200
            assert resp.read() == b"\x89PNG\r\n\x1a\nplan2"

        try:
            urllib.request.urlopen(f"{base}/debug/..%2Fconfig%2Fhardware.yaml", timeout=3.0)
            raise AssertionError("Expected HTTPError for traversal path")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        try:
            urllib.request.urlopen(f"{base}/debug/nonexistent.png", timeout=3.0)
            raise AssertionError("Expected HTTPError for missing file")
        except urllib.error.HTTPError as err:
            assert err.code == 404

        # 5) Snapshots
        for cam_name in ("overhead", "wrist"):
            with urllib.request.urlopen(f"{base}/snapshot/{cam_name}", timeout=3.0) as resp:
                assert resp.status == 200
                data = resp.read()
                assert data.startswith(b"\xff\xd8")

        # 6) MJPEG stream
        with urllib.request.urlopen(f"{base}/stream/overhead", timeout=3.0) as resp:
            assert resp.status == 200
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            assert "boundary=frame" in ctype
            chunk = resp.read(512)
            assert b"--frame" in chunk
            assert b"\xff\xd8" in chunk

        # 7) Port conflict returns False without raising
        conflict = WebMonitorServer(cams, {"enabled": True, "host": "127.0.0.1", "port": server.bound_port})
        try:
            assert conflict.start() is False
        finally:
            conflict.stop()
    finally:
        server.stop()

    hw_web = load_hardware_config("config/hardware.yaml")["web_monitor"]
    assert hw_web["enabled"] is True
    assert int(hw_web["port"]) == 8080
