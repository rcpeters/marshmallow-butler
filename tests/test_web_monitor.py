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
            assert "/health" in html
            assert "instance_id" in html
            assert "window.location.reload()" in html

        # 2) Health JSON
        with urllib.request.urlopen(f"{base}/health", timeout=3.0) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert isinstance(health["instance_id"], str) and len(health["instance_id"]) > 0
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

        # 7) Port conflict returns False without raising; new instance gets distinct instance_id
        conflict = WebMonitorServer(cams, {"enabled": True, "host": "127.0.0.1", "port": server.bound_port})
        assert conflict.instance_id != server.instance_id
        try:
            assert conflict.start() is False
        finally:
            conflict.stop()
    finally:
        server.stop()

    hw_web = load_hardware_config("config/hardware.yaml")["web_monitor"]
    assert hw_web["enabled"] is True
    assert int(hw_web["port"]) == 8080


def test_web_monitor_transcript_box_records_heard_and_say(tmp_path: Path, monkeypatch) -> None:
    """Top 3-line transcript box records both Whisper/CLI heard phrases and butler speech."""
    from unittest.mock import MagicMock
    from src.main import DrinkAssistantOrchestrator, handle_voice_transcript
    from src.skills.calibration import MatCalibration
    from src.voice.gatekeeper import VoiceGatekeeper

    over = np.full((60, 80, 3), (40, 120, 40), dtype=np.uint8)
    wrist = np.full((60, 80, 3), (120, 40, 40), dtype=np.uint8)
    cams = _StubCameras(over, wrist)

    server = WebMonitorServer(
        cams,
        {
            "enabled": True,
            "host": "127.0.0.1",
            "port": 0,
            "debug_dir": str(tmp_path),
            "max_transcript_entries": 6,
        },
    )
    assert server.start() is True
    assert server.bound_port is not None
    base = f"http://127.0.0.1:{server.bound_port}"

    try:
        # 1) HTML includes top 3-line box and /api/transcript endpoint
        with urllib.request.urlopen(f"{base}/", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="transcriptLog"' in html
        assert "height: calc(3 * 1.45em + 16px);" in html
        assert "/api/transcript" in html

        # 2) Blank/whitespace strings ignored; >6 entries keep newest 6 with monotonic seq
        server.record_heard("   ")
        server.record_say("")
        for i in range(1, 5):
            server.record_heard(f"heard {i}")
            server.record_say(f"say {i}")

        with urllib.request.urlopen(f"{base}/api/transcript", timeout=3.0) as resp:
            entries = json.loads(resp.read().decode("utf-8"))["entries"]
        assert len(entries) == 6
        assert [(e["kind"], e["text"]) for e in entries] == [
            ("heard", "heard 2"),
            ("say", "say 2"),
            ("heard", "heard 3"),
            ("say", "say 3"),
            ("heard", "heard 4"),
            ("say", "say 4"),
        ]
        seqs = [e["seq"] for e in entries]
        assert seqs == sorted(seqs) and len(set(seqs)) == 6

        # 3) VoiceGatekeeper.speak fires on_speak -> record_say, and handle_voice_transcript records heard
        monkeypatch.setattr("src.voice.gatekeeper.ensure_playback_unmuted", lambda _d: None)
        fake_resp = MagicMock(content=b"RIFFdata")
        fake_resp.raise_for_status.return_value = None
        fake_client = MagicMock()
        fake_client.post.return_value = fake_resp
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = False
        monkeypatch.setattr("src.voice.gatekeeper.httpx.Client", lambda **_kw: fake_client)
        monkeypatch.setattr(
            "src.voice.gatekeeper.subprocess.run",
            lambda *_a, **_kw: MagicMock(returncode=0, stderr=""),
        )

        gk = VoiceGatekeeper(
            {
                "gemma_api_url": "http://127.0.0.1:9999/v1/chat/completions",
                "gemma_model": "gemma-4-E2B_q4_0-it",
                "tts_api_url": "http://127.0.0.1:9100/speak",
                "playback_device": "",
                "mute_padding_s": 0.0,
            },
            on_speak=server.record_say,
        )
        cal = MatCalibration(
            homography=np.diag([0.001, 0.001, 1.0]),
            camera_position_m=(0.03, 0.0, 0.57),
            image_width=1280,
            image_height=720,
            reprojection_error_m=0.0,
        )
        arm = MagicMock()
        arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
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
                "workspace": {
                    "pre_grasp_offset_m": 0.065,
                    "item_pick_z_m": {"marshmallow": 0.015},
                    "cup_rim_z_m": 0.088,
                    "transit_z_m": 0.110,
                    "cup_drop_z_m": 0.102,
                    "gripper_profiles": {"open_pct": 75.0, "marshmallow": {"close_pct": 0.0}},
                },
            },
            calibration=cal,
            brain=None,
            cameras=cams,
            arm=arm,
            gatekeeper=gk,
            verify_drops=False,
            web_monitor=server,
        )
        monkeypatch.setattr(orch, "handle_request", lambda _req, pre_speak="": gk.speak(pre_speak) or True)
        assert handle_voice_transcript(orch, gk, "Mr. S'mores, grab a marshmallow") is True

        with urllib.request.urlopen(f"{base}/api/transcript", timeout=3.0) as resp:
            after = json.loads(resp.read().decode("utf-8"))["entries"]
        assert ("heard", "Mr. S'mores, grab a marshmallow") in [(e["kind"], e["text"]) for e in after]
        assert after[-1]["kind"] == "say"
        assert after[-1]["text"]
    finally:
        server.stop()


def test_web_monitor_live_plan_and_wrist_hud_overlays(tmp_path: Path) -> None:
    """Overhead live feed projects active plans/fences/paths and wrist feed renders calibrated HUD overlays."""
    from src.brain.gemini_hydrogen import PickDropAction
    from src.skills.calibration import MatCalibration
    from src.skills.pick_planner import ResolvedActionTargets
    from src.web_monitor import draw_overhead_plan_overlay, draw_wrist_hud_overlay

    over_raw = np.full((240, 320, 3), 40, dtype=np.uint8)
    wrist_raw = np.full((240, 320, 3), 55, dtype=np.uint8)
    over_snap_orig = over_raw.copy()
    wrist_snap_orig = wrist_raw.copy()

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.57),
        image_width=320,
        image_height=240,
        reprojection_error_m=0.0,
    )
    act = PickDropAction(
        item_type="rigid_object",
        pick_point=[500, 500],
        pick_box=[460, 460, 540, 540],
        grasp_p1=[500, 460],
        grasp_p2=[500, 540],
        estimated_height_mm=15,
        cup_point=[500, 750],
        cup_box=[420, 680, 580, 820],
        cup_height_mm=80,
    )
    rej_act = PickDropAction(
        item_type="marshmallow",
        pick_point=[250, 250],
        pick_box=[220, 220, 280, 280],
        grasp_p1=[250, 220],
        grasp_p2=[250, 280],
        estimated_height_mm=14,
        cup_point=[500, 750],
    )
    targets = ResolvedActionTargets(
        pick_xyz=(0.160, 0.132, 0.004),
        cup_xyz=(0.240, 0.120, 0.080),
        gnd_pick_xy=(0.160, 0.120),
        gnd_cup_xy=(0.240, 0.120),
        pick_px=(160.0, 120.0),
        cup_px=(240.0, 120.0),
        width_m=0.020,
        length_m=0.025,
        open_pct=75.0,
        close_pct=18.0,
        wrist_roll_deg=0.0,
        open_jaw_limit_m=0.080,
        too_wide=False,
        pick_pitch_deg=-90.0,
        cup_pitch_deg=-20.0,
        cup_radius_m=0.045,
        cup_fence_xy=(0.240, 0.120),
        cup_fence_radius_m=0.055,
        cup_fence_height_m=0.095,
    )

    plan_state = {
        "active_action": act,
        "active_targets": targets,
        "calibration": cal,
        "path_uv": [(160, 120), (160, 60), (240, 120)],
        "queued_actions": [rej_act],
        "rejected": [(rej_act, "FENCE")],
        "status_label": "ACTIVE: rigid_object (-90deg)",
        "expires_at": None,
    }
    over_drawn = draw_overhead_plan_overlay(over_raw, plan_state)
    assert np.array_equal(over_raw, over_snap_orig)
    assert not np.array_equal(over_drawn, over_raw)

    wrist_cfg = {
        "enabled": True,
        "pinch_uv": [160, 100],
        "pocket_uv": [150, 170],
        "pocket_half_size_px": [18, 18],
        "roi_radius_px": [50, 45],
        "pitched_20": {"enabled": True, "pinch_uv": [165, 190], "roi_radius_px": [55, 45]},
    }
    wrist_90 = draw_wrist_hud_overlay(
        wrist_raw,
        {
            "wrist_cfg": wrist_cfg,
            "pitch_deg": -90.0,
            "status_label": "WRIST -90deg",
            "centroid_uv": (175.0, 112.0),
            "centroid_ts": time.monotonic(),
        },
    )
    wrist_20 = draw_wrist_hud_overlay(
        wrist_raw,
        {
            "wrist_cfg": wrist_cfg,
            "pitch_deg": -20.0,
            "status_label": "WRIST -20deg",
            "centroid_uv": None,
            "centroid_ts": 0.0,
        },
    )
    assert np.array_equal(wrist_raw, wrist_snap_orig)
    assert not np.array_equal(wrist_90, wrist_raw)
    assert not np.array_equal(wrist_20, wrist_90)

    # Live HTTP server checks: UI toggle, ?overlay=1 vs ?overlay=0, and mark_plan_idle clearing
    cams = _StubCameras(over_raw, wrist_raw)
    server = WebMonitorServer(
        cams,
        {"enabled": True, "host": "127.0.0.1", "port": 0, "debug_dir": str(tmp_path), "max_width": 320},
        wrist_cfg=wrist_cfg,
    )
    server.set_plan_overlay(
        active_action=act,
        active_targets=targets,
        calibration=cal,
        path_uv=[(160, 120), (240, 120)],
        rejected=[(rej_act, "FENCE")],
        status_label="ACTIVE: rigid_object",
    )
    server.set_wrist_overlay(
        pitch_deg=-90.0,
        status_label="WRIST -90deg",
        centroid_uv=(175.0, 112.0),
        update_centroid=True,
    )
    assert server.start() is True
    assert server.bound_port is not None
    base = f"http://127.0.0.1:{server.bound_port}"

    try:
        with urllib.request.urlopen(f"{base}/", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="overlayBtn"' in html

        with urllib.request.urlopen(f"{base}/snapshot/overhead?overlay=1", timeout=3.0) as r1:
            over_ov1 = r1.read()
        with urllib.request.urlopen(f"{base}/snapshot/overhead?overlay=0", timeout=3.0) as r0:
            over_ov0 = r0.read()
        assert over_ov1 != over_ov0

        with urllib.request.urlopen(f"{base}/snapshot/wrist?overlay=1", timeout=3.0) as rw1:
            wrist_ov1 = rw1.read()
        with urllib.request.urlopen(f"{base}/snapshot/wrist?overlay=0", timeout=3.0) as rw0:
            wrist_ov0 = rw0.read()
        assert wrist_ov1 != wrist_ov0

        server.mark_plan_idle(linger_s=0.0)
        time.sleep(0.01)
        with urllib.request.urlopen(f"{base}/snapshot/overhead?overlay=1", timeout=3.0) as r_idle:
            assert r_idle.read() == over_ov0
    finally:
        server.stop()


def test_web_monitor_winter_holiday_mode_markup(tmp_path: Path) -> None:
    """Dashboard HTML includes toggleable winter-holiday theme, non-blocking frame, and snow canvas."""
    over = np.full((60, 80, 3), (40, 120, 40), dtype=np.uint8)
    wrist = np.full((60, 80, 3), (120, 40, 40), dtype=np.uint8)
    server = WebMonitorServer(
        _StubCameras(over, wrist),
        {"enabled": True, "host": "127.0.0.1", "port": 0, "debug_dir": str(tmp_path)},
    )
    assert server.start() is True
    assert server.bound_port is not None
    base = f"http://127.0.0.1:{server.bound_port}"

    try:
        with urllib.request.urlopen(f"{base}/", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
        for token in (
            'id="holidayBtn"',
            "Holiday: OFF",
            'id="holidayFrame"',
            'id="holidaySnowbank"',
            'id="snowCanvas"',
            'id="pageTitle"',
            "holiday-snowbank",
            "drawSnowflake",
            "so101_holiday_mode",
            "holiday-mode",
            "Mr. S More",
            "pointer-events: none;",
            "prefers-reduced-motion",
        ):
            assert token in html
        assert html.index('class="grid-cams"') < html.index('id="transcriptLog"') < html.index('id="commandCard"')
    finally:
        server.stop()


def test_web_monitor_command_box_busy_lock_and_mic_mute(tmp_path: Path, monkeypatch) -> None:
    """Command box runs voice pipeline verbatim, returns 409 while busy, and persists mic mute."""
    import threading
    import urllib.error
    from unittest.mock import MagicMock
    from src.main import DrinkAssistantOrchestrator, handle_voice_transcript
    from src.skills.calibration import MatCalibration
    from src.voice.gatekeeper import VoiceGatekeeper

    over = np.full((60, 80, 3), (40, 120, 40), dtype=np.uint8)
    wrist = np.full((60, 80, 3), (120, 40, 40), dtype=np.uint8)
    cams = _StubCameras(over, wrist)

    def _post_json(url: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    # 1) Standalone server reports commands/mic unavailable (503) and HTML renders box + presets
    standalone = WebMonitorServer(
        cams,
        {"enabled": True, "host": "127.0.0.1", "port": 0, "debug_dir": str(tmp_path)},
    )
    assert standalone.start() is True
    assert standalone.bound_port is not None
    base_sa = f"http://127.0.0.1:{standalone.bound_port}"
    try:
        with urllib.request.urlopen(f"{base_sa}/", timeout=3.0) as resp:
            html = resp.read().decode("utf-8")
        for token in (
            'id="commandForm"',
            'id="commandInput"',
            'id="sendCmdBtn"',
            'id="micBtn"',
            'id="speakerBtn"',
            "1 marshmallow",
            "2 marshmallows",
            "Mr. S More, tell me a joke",
            "/api/command",
            "/api/mic",
            "/api/speaker",
            "/api/control-status",
        ):
            assert token in html
        assert html.index('class="grid-cams"') < html.index('id="transcriptLog"') < html.index('id="commandCard"')
        with urllib.request.urlopen(f"{base_sa}/api/control-status", timeout=3.0) as resp:
            st_sa = json.loads(resp.read().decode("utf-8"))
        assert st_sa["command_enabled"] is False
        assert st_sa["mic_available"] is False
        assert st_sa["speaker_available"] is False
        assert _post_json(f"{base_sa}/api/command", {"text": "1 marshmallow"})[0] == 503
        assert _post_json(f"{base_sa}/api/mic", {"muted": True})[0] == 503
        assert _post_json(f"{base_sa}/api/speaker", {"muted": True})[0] == 503
    finally:
        standalone.stop()

    # 2) Wired server enforces 400 on empty, 202 + 409 busy lock on active command
    gate = threading.Event()
    started = threading.Event()
    seen_cmds: list[str] = []

    def _blocking_cmd(cmd_text: str) -> None:
        seen_cmds.append(cmd_text)
        started.set()
        gate.wait(timeout=3.0)

    server = WebMonitorServer(
        cams,
        {"enabled": True, "host": "127.0.0.1", "port": 0, "debug_dir": str(tmp_path)},
    )
    server.configure_controls(on_command=_blocking_cmd)
    assert server.start() is True
    assert server.bound_port is not None
    base = f"http://127.0.0.1:{server.bound_port}"
    try:
        assert _post_json(f"{base}/api/command", {"text": "   "})[0] == 400

        st1, body1 = _post_json(f"{base}/api/command", {"text": "1 marshmallow"})
        assert st1 == 202 and body1["busy"] is True
        assert started.wait(timeout=2.0) is True

        st_conflict, body_conflict = _post_json(f"{base}/api/command", {"text": "2 marshmallows"})
        assert st_conflict == 409
        assert body_conflict["error"] == "busy"

        gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/control-status", timeout=3.0) as resp:
                st_done = json.loads(resp.read().decode("utf-8"))
            if not st_done["busy"]:
                break
            time.sleep(0.02)
        assert st_done["busy"] is False
        assert seen_cmds == ["1 marshmallow"]

        # 3) Verbatim voice pipeline + persistent manual mic mute with VoiceGatekeeper
        monkeypatch.setattr("src.voice.gatekeeper.ensure_playback_unmuted", lambda _d: None)
        fake_resp = MagicMock(content=b"RIFFdata")
        fake_resp.raise_for_status.return_value = None
        fake_client = MagicMock()
        fake_client.post.return_value = fake_resp
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = False
        monkeypatch.setattr("src.voice.gatekeeper.httpx.Client", lambda **_kw: fake_client)
        monkeypatch.setattr(
            "src.voice.gatekeeper.subprocess.run",
            lambda *_a, **_kw: MagicMock(returncode=0, stderr=""),
        )

        gk = VoiceGatekeeper(
            {
                "gemma_api_url": "http://127.0.0.1:9999/v1/chat/completions",
                "gemma_model": "gemma-4-E2B_q4_0-it",
                "tts_api_url": "http://127.0.0.1:9100/speak",
                "playback_device": "",
                "mute_padding_s": 0.0,
            },
            on_speak=server.record_say,
        )
        cal = MatCalibration(
            homography=np.diag([0.001, 0.001, 1.0]),
            camera_position_m=(0.03, 0.0, 0.57),
            image_width=1280,
            image_height=720,
            reprojection_error_m=0.0,
        )
        arm = MagicMock()
        arm.home_pose_deg = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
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
                "workspace": {
                    "pre_grasp_offset_m": 0.065,
                    "item_pick_z_m": {"marshmallow": 0.015},
                    "cup_rim_z_m": 0.088,
                    "transit_z_m": 0.110,
                    "cup_drop_z_m": 0.102,
                    "gripper_profiles": {"open_pct": 75.0, "marshmallow": {"close_pct": 0.0}},
                },
            },
            calibration=cal,
            brain=None,
            cameras=cams,
            arm=arm,
            gatekeeper=gk,
            verify_drops=False,
            web_monitor=server,
        )

        def _run_web_voice(cmd_text: str) -> None:
            with gk.suppress_listening():
                handle_voice_transcript(orch, gk, cmd_text, ignore_mute=True)

        server.configure_controls(
            on_command=_run_web_voice,
            get_mic_muted=lambda: gk.manual_muted,
            set_mic_muted=gk.set_manual_muted,
            get_speaker_muted=lambda: gk.speaker_muted,
            set_speaker_muted=gk.set_speaker_muted,
        )

        # Manual mic mute blocks room mic calls, while webpage command still speaks CSV joke and keeps mute ON
        st_m1, body_m1 = _post_json(f"{base}/api/mic", {"muted": True})
        assert st_m1 == 200 and body_m1 == {"mic_available": True, "mic_muted": True}
        assert gk.manual_muted is True and gk.is_muted is True
        assert handle_voice_transcript(orch, gk, "Mr. S More, tell me a joke") is False

        st_j, _ = _post_json(f"{base}/api/command", {"text": "Mr. S More, tell me a joke"})
        assert st_j == 202
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/control-status", timeout=3.0) as resp:
                if not json.loads(resp.read().decode("utf-8"))["busy"]:
                    break
            time.sleep(0.02)
        assert gk.manual_muted is True and gk.is_muted is True
        entries = server.get_transcript()
        assert ("heard", "Mr. S More, tell me a joke") in [(e["kind"], e["text"]) for e in entries]
        assert entries[-1]["kind"] == "say" and len(entries[-1]["text"]) > 0

        # Verbatim voice behavior: "tell me a joke" without "Mr. S More" is ignored without speaking
        say_before = sum(1 for e in entries if e["kind"] == "say")
        fake_gemma_resp = MagicMock()
        fake_gemma_resp.status_code = 200
        fake_gemma_resp.raise_for_status.return_value = None
        fake_gemma_resp.json.return_value = {
            "choices": [{"message": {"content": '{"dispatch": false, "reply": "", "request_text": ""}'}}]
        }
        fake_client.post.return_value = fake_gemma_resp
        assert _post_json(f"{base}/api/command", {"text": "tell me a joke"})[0] == 202
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/api/control-status", timeout=3.0) as resp:
                if not json.loads(resp.read().decode("utf-8"))["busy"]:
                    break
            time.sleep(0.02)
        say_after = sum(1 for e in server.get_transcript() if e["kind"] == "say")
        assert say_after == say_before

        # Unmuting restores live mic listening
        st_m0, body_m0 = _post_json(f"{base}/api/mic", {"muted": False})
        assert st_m0 == 200 and body_m0 == {"mic_available": True, "mic_muted": False}
        assert gk.manual_muted is False and gk.is_muted is False

        # Speaker mute suppresses TTS HTTP/aplay calls while still logging to transcript box
        st_s1, body_s1 = _post_json(f"{base}/api/speaker", {"muted": True})
        assert st_s1 == 200 and body_s1 == {"speaker_available": True, "speaker_muted": True}
        assert gk.speaker_muted is True
        fake_client.post.reset_mock()
        gk.speak("Silent butler note")
        assert fake_client.post.call_count == 0
        assert ("say", "Silent butler note") in [(e["kind"], e["text"]) for e in server.get_transcript()]

        st_s0, body_s0 = _post_json(f"{base}/api/speaker", {"muted": False})
        assert st_s0 == 200 and body_s0 == {"speaker_available": True, "speaker_muted": False}
        assert gk.speaker_muted is False
    finally:
        server.stop()
