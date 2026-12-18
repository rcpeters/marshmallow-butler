"""Offline tests for Mr. S More gatekeeper, Whisper/Kokoro protocols, and voice orchestration."""

from __future__ import annotations

import base64
import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.brain.gemini_hydrogen import GeminiHydrogenBrain, PlanResponse, VerificationResponse
from src.hardware.cameras import DualCameraRig
from src.main import DrinkAssistantOrchestrator, handle_voice_transcript
from src.skills.calibration import MatCalibration
from src.voice.audio_pipeline import (
    build_asr_audio_message,
    build_asr_create_payload,
    parse_asr_ws_event,
)
from src.voice.gatekeeper import (
    GatekeeperDecision,
    VoiceGatekeeper,
    addresses_mr_smore,
    build_tts_payload,
    ensure_playback_unmuted,
    extract_joke_subject,
    fast_match_transcript,
    parse_gatekeeper_json,
    should_evaluate_transcript,
)


def _sample_kin_cfg() -> dict:
    return {
        "base_height_m": 0.115,
        "shoulder_offset_x_m": 0.030,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.095,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.32,
        "min_z_m": 0.008,
    }


def _sample_workspace_cfg() -> dict:
    return {
        "pre_grasp_offset_m": 0.065,
        "item_pick_z_m": {"sugar_cube": 0.012, "marshmallow": 0.018, "rigid_object": 0.012},
        "cup_rim_z_m": 0.110,
        "transit_z_m": 0.170,
        "cup_drop_z_m": 0.135,
        "gripper_profiles": {
            "open_pct": 75.0,
            "sugar_cube": {"close_pct": 22.0},
            "marshmallow": {"close_pct": 36.0},
            "rigid_object": {"close_pct": 18.0},
        },
    }


def test_parse_gatekeeper_json_strips_fences() -> None:
    raw = '```json\n{"dispatch": true, "reply": "On it!", "request_text": "put one marshmallow in the cup"}\n```'
    decision = parse_gatekeeper_json(raw)
    assert decision.dispatch is True
    assert decision.reply == "On it!"
    assert decision.request_text == "put one marshmallow in the cup"

    # Compact schema: d/r/q keys, default "Right away!" on dispatch without reply, and minimal chatter {"d":false}
    compact_dispatch = parse_gatekeeper_json('{"d":true,"q":"7 marshmallows"}')
    assert compact_dispatch == GatekeeperDecision(
        dispatch=True,
        reply="Right away!",
        request_text="7 marshmallows",
    )
    compact_chatter = parse_gatekeeper_json('{"d":false}')
    assert compact_chatter == GatekeeperDecision(dispatch=False, reply="", request_text="")
    compact_chat = parse_gatekeeper_json('{"d":false,"r":"Splendid!"}')
    assert compact_chat == GatekeeperDecision(dispatch=False, reply="Splendid!", request_text="")


def test_warmup_llm_caches_system_prompt_and_uses_compact_token_cap(monkeypatch) -> None:
    """warmup_llm pre-fills _GEMMA_SYSTEM_PROMPT and evaluate_transcript caps output at 90 tokens."""
    import httpx
    from src.voice.prompts import build_gatekeeper_messages

    posted_payloads: list[dict] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": '{"d":true,"q":"red lego"}'}}]}

    class _FakeClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_args) -> None:
            return None

        def post(self, _url: str, json: dict):  # noqa: A002
            posted_payloads.append(json)
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    gk = VoiceGatekeeper({
        "gemma_api_url": "http://127.0.0.1:9/v1/chat/completions",
        "gemma_model": "gemma-4-E2B_q4_0-it",
        "tts_api_url": "http://127.0.0.1:9/speak",
        "mute_padding_s": 0.0,
    })
    gk.warmup_llm()
    dec = gk.evaluate_transcript("Mr More red lego please")

    assert len(posted_payloads) == 2
    assert posted_payloads[0]["messages"] == build_gatekeeper_messages("ok")
    assert posted_payloads[1]["max_tokens"] == 90
    assert dec == GatekeeperDecision(dispatch=True, reply="Right away!", request_text="red lego")


def test_voice_pipeline_protocols_and_gatekeeper_helpers() -> None:
    thought_raw = '<think>considering request</think>\n{"dispatch": true, "reply": "On it!", "request_text": "put a marshmallow in the cup"}'
    parsed = parse_gatekeeper_json(thought_raw)
    assert parsed.dispatch is True
    assert parsed.reply == "On it!"
    assert parsed.request_text == "put a marshmallow in the cup"

    assert build_tts_payload("http://kokoro-tts:9100/speak", "Hello!", voice="af_heart", speed=1.1) == {
        "text": "Hello!",
        "voice": "af_heart",
        "speed": 1.1,
        "lang": "en-us",
    }
    assert build_tts_payload("http://local-tts:8000/v1/audio/speech", "Hello!") == {
        "input": "Hello!",
        "response_format": "wav",
    }

    create_body = build_asr_create_payload(model="whisper-small-quantized", language="en", vad_ms=700)
    assert create_body["model"] == "whisper-small-quantized"
    assert create_body["stream"] is True
    assert create_body["language"] == "en"
    params = json.loads(create_body["parameters"])
    assert {"key": "format", "value": "pcm_s16le"} in params

    audio_msg = build_asr_audio_message("sess-1", b"\x01\x02\x03\x04")
    assert audio_msg["message_type"] == "transcriptions_session_audio"
    assert audio_msg["type"] == "input_audio"
    assert base64.b64decode(audio_msg["data"]) == b"\x01\x02\x03\x04"

    assert parse_asr_ws_event('{"state": "connection_established"}', "sess-1") == ("established", "")
    assert parse_asr_ws_event('{"session_id": "other", "type": "transcript.text.done", "text": "hi"}', "sess-1") is None
    assert parse_asr_ws_event('{"session_id": "sess-1", "type": "transcript.text.done", "text": "  put a marshmallow in "} ', "sess-1") == (
        "done",
        "put a marshmallow in",
    )

    orch = MagicMock()
    gk = MagicMock()
    gk.is_muted = True
    assert handle_voice_transcript(orch, gk, "put a lego in") is False
    gk.evaluate_transcript.assert_not_called()

    gk.is_muted = False
    gk.speak.reset_mock()
    gk.evaluate_transcript.return_value = GatekeeperDecision(
        dispatch=False,
        reply="Why did the marshmallow cross the road? To get toasted on the other side!",
        request_text="",
    )
    assert handle_voice_transcript(orch, gk, "Hey Mr. S More, tell me a marshmallow joke") is False
    gk.speak.assert_called_once()
    orch.handle_request.assert_not_called()

    gk.speak.reset_mock()
    gk.evaluate_transcript.return_value = GatekeeperDecision(
        dispatch=True,
        reply="Grabbing the block!",
        request_text="put the block in the cup",
    )
    assert handle_voice_transcript(orch, gk, "put the block in the cup") is True
    gk.speak.assert_not_called()
    orch.handle_request.assert_called_once_with("put the block in the cup", pre_speak="Grabbing the block!")

    fast_m = fast_match_transcript("Mr. More marshmallow, please!")
    assert fast_m is not None
    assert fast_m.dispatch is True
    assert "marshmallow" in fast_m.request_text

    assert fast_match_transcript("Hey Mr. S More, tell me a marshmallow joke") is None
    assert fast_match_transcript("So I went to the store") is None

    assert addresses_mr_smore("Hey Mr. S More, how are you?") is True
    assert addresses_mr_smore("Mr. S'more tell me a joke") is True
    assert addresses_mr_smore("Mr More, good evening") is True
    assert addresses_mr_smore("So anyway I went to the store") is False
    assert addresses_mr_smore("Can I have more coffee") is False

    assert should_evaluate_transcript("How is the weather today?") is False
    assert should_evaluate_transcript("Tell me a joke") is False
    assert should_evaluate_transcript("Hey Mr. S More, tell me a joke") is True
    assert should_evaluate_transcript("I want a marshmallow") is True
    assert should_evaluate_transcript("put the red lego in the cup") is True


def test_butler_nested_mute_joke_and_missing_item_speech() -> None:
    gk = VoiceGatekeeper({
        "gemma_api_url": "http://127.0.0.1:9/v1/chat/completions",
        "gemma_model": "gemma-4-E2B_q4_0-it",
        "tts_api_url": "http://127.0.0.1:9/speak",
        "mute_padding_s": 0.0,
    })
    with gk.suppress_listening():
        assert gk.is_muted is True
        with gk.suppress_listening():
            assert gk.is_muted is True
        assert gk.is_muted is True
    assert gk.is_muted is False

    assert extract_joke_subject("put the fox in the cup", "rigid_object") == "fox"
    assert extract_joke_subject("put a marshmallow in the cup", "marshmallow") == "marshmallow"

    m_joke = gk.generate_marshmallow_joke(timeout_s=0.1)
    assert len(m_joke) > 10

    fox_joke = gk.generate_item_joke("put the fox in the cup", item_type="rigid_object", timeout_s=0.1)
    assert "fox" in fox_joke.lower()
    assert "marshmallow" not in fox_joke.lower()

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    mock_cams = MagicMock()
    mock_cams.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    mock_cams.encode_jpeg.return_value = b"jpeg"
    mock_brain = MagicMock()
    mock_brain.plan_task.return_value = PlanResponse(
        feasible=False,
        spoken_reply="I cannot see any marshmallow on the mat right now.",
        actions=[],
    )
    mock_gk = MagicMock()
    orch = DrinkAssistantOrchestrator(
        cfg={
            "kinematics": _sample_kin_cfg(),
            "workspace": _sample_workspace_cfg(),
            "brain": {"max_retries": 0},
        },
        calibration=cal,
        brain=mock_brain,
        cameras=mock_cams,
        arm=MagicMock(home_pose_deg={"shoulder_pan": 0.0}),
        gatekeeper=mock_gk,
        verify_drops=False,
    )
    assert orch.handle_request("put a marshmallow in the cup") is False
    mock_gk.speak.assert_called_once_with(
        "Oh my, I can't serve any marshmallows right now. Please be a dear and add some "
        "to the bowl or place a few on the mat away from any cups or bowls."
    )

    # Missing cup still preserves the cup-missing explanation
    mock_gk.speak.reset_mock()
    mock_brain.plan_task.return_value = PlanResponse(
        feasible=False,
        spoken_reply="I cannot see a cup on the mat right now.",
        actions=[],
    )
    assert orch.handle_request("put a marshmallow in the cup") is False
    mock_gk.speak.assert_called_once_with("I cannot see a cup on the mat right now.")


def test_ensure_playback_unmuted_only_unmutes_when_off_or_zero(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run_muted(cmd, **_kwargs):
        calls.append(cmd)
        if "sget" in cmd:
            return MagicMock(returncode=0, stdout="  Front Left: Playback 0 [0%] [-28.37dB] [off]")
        return MagicMock(returncode=0, stdout="")

    monkeypatch.setattr("src.voice.gatekeeper.subprocess.run", fake_run_muted)
    assert ensure_playback_unmuted("plughw:CARD=Device,DEV=0") is True
    assert calls == [
        ["amixer", "-c", "Device", "sget", "PCM"],
        ["amixer", "-q", "-c", "Device", "sset", "PCM", "85%", "unmute"],
    ]

    calls.clear()

    def fake_run_on(cmd, **_kwargs):
        calls.append(cmd)
        return MagicMock(returncode=0, stdout="  Front Left: Playback 125 [85%] [-5.05dB] [on]")

    monkeypatch.setattr("src.voice.gatekeeper.subprocess.run", fake_run_on)
    assert ensure_playback_unmuted("plughw:CARD=Device,DEV=0") is False
    assert calls == [["amixer", "-c", "Device", "sget", "PCM"]]


def test_gemini_minimal_thinking_media_resolution_and_jpeg_downscale(monkeypatch) -> None:
    import cv2
    from google.genai import types

    captured_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_calls.append({"model": model, "contents": contents, "config": config})
            schema = config.response_schema
            parsed = (
                PlanResponse(feasible=True, spoken_reply="ok", actions=[])
                if schema is PlanResponse
                else VerificationResponse(success=True, reason="clear", spoken_reply="done")
            )
            return MagicMock(parsed=parsed)

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("src.brain.gemini_hydrogen.genai.Client", FakeClient)
    brain = GeminiHydrogenBrain(
        thinking_level="low",
        verify_thinking_level="low",
        media_resolution="medium",
        verify_media_resolution="low",
        api_key="test-key",
    )
    brain.plan_task(b"jpg", "grab block")
    brain.verify_drop(b"jpg", "grab block")

    assert len(captured_calls) == 2
    plan_cfg = captured_calls[0]["config"]
    verify_cfg = captured_calls[1]["config"]
    assert plan_cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert plan_cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
    assert verify_cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert verify_cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_LOW
    assert plan_cfg.automatic_function_calling.disable is True

    raw = np.zeros((720, 1280, 3), dtype=np.uint8)
    encoded = DualCameraRig.encode_jpeg(raw, quality=75, max_width=640)
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[:2] == (360, 640)


def test_measure_cup_and_bowl_use_low_media_res_compact_prompts_and_verify_jpeg(
    tmp_path, monkeypatch, caplog
) -> None:
    """Speedup #4: measure_cup/bowl use verify resolution/JPEGs, <=8-word reason prompt, and explicit cache-miss logs."""
    import logging
    from google.genai import types

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction
    from src.main import load_hardware_config

    captured_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_calls.append({"model": model, "contents": contents, "config": config})
            schema = config.response_schema
            if schema is CupMeasureResponse:
                parsed = CupMeasureResponse(cup_height_mm=95, cup_diameter_mm=85, reason="white mug")
            else:
                parsed = BowlMeasureResponse(
                    bowl_rim_height_mm=60,
                    bowl_diameter_mm=150,
                    item_center_z_mm=22,
                    fill_level="low",
                    reason="shallow bowl",
                )
            return MagicMock(parsed=parsed)

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr("src.brain.gemini_hydrogen.genai.Client", FakeClient)
    brain = GeminiHydrogenBrain(
        thinking_level="low",
        verify_thinking_level="low",
        media_resolution="medium",
        verify_media_resolution="low",
        api_key="test-key",
    )
    brain.measure_cup(b"oh", b"side", camera_z_mm=150)
    brain.measure_bowl(b"oh", b"side", camera_z_mm=140, item_type="marshmallow")

    assert len(captured_calls) == 2
    cup_cfg = captured_calls[0]["config"]
    bowl_cfg = captured_calls[1]["config"]
    assert cup_cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_LOW
    assert bowl_cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_LOW
    assert cup_cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert bowl_cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert "<= 8 words" in cup_cfg.system_instruction
    assert "<= 8 words" in bowl_cfg.system_instruction
    assert captured_calls[0]["contents"][-1] == "Measure cup. Wrist cam ~150mm high."
    assert captured_calls[1]["contents"][-1] == "Measure marshmallow bowl. Wrist cam ~140mm high."

    cfg = load_hardware_config("config/hardware.yaml")
    cfg["workspace"]["wrist_servo"]["debug_dir"] = str(tmp_path)
    cfg["cameras"]["lens_cover_check"]["enabled"] = False
    cal = MatCalibration(
        homography=np.array([[0.0, -0.001, 0.35], [-0.001, 0.0, 0.25], [0.0, 0.0, 1.0]]),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    cams = MagicMock()
    cams.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpg"
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 96.0,
        "wrist_flex": 63.0,
        "wrist_roll": 0.0,
        "gripper": 0.0,
    }
    arm = MagicMock(dry_run=False, home_pose_deg=home)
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
    act = PickDropAction(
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
        bowl_rim_height_mm=60,
        item_center_z_mm=20,
    )
    plan = PlanResponse(feasible=True, spoken_reply="Done!", actions=[act])

    with caplog.at_level(logging.INFO):
        orch._maybe_measure_cup_and_bowl(plan, frame)
    assert any("Cup cache miss (no prior measurement)" in rec.message for rec in caplog.records)
    # Overhead + cup wrist + bowl wrist all use verify JPEG size/quality (640, q=72)
    assert len(cams.encode_jpeg.call_args_list) == 3
    for call in cams.encode_jpeg.call_args_list:
        assert call.kwargs["quality"] == cfg["brain"]["verify_jpeg_quality"]
        assert call.kwargs["max_width"] == cfg["brain"]["verify_image_max_width"]

    caplog.clear()
    moved_act = act.model_copy(update={"cup_point": [210, 460], "cup_box": [165, 415, 255, 505]})
    with caplog.at_level(logging.INFO):
        orch._maybe_measure_cup_and_bowl(PlanResponse(feasible=True, spoken_reply="Done!", actions=[moved_act]), frame)
    assert any("Cup cache miss (shift=" in rec.message for rec in caplog.records)


def test_orchestrator_skips_cup_verification_when_brain_verify_drops_false() -> None:
    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    orch = DrinkAssistantOrchestrator(
        cfg={
            "kinematics": _sample_kin_cfg(),
            "workspace": _sample_workspace_cfg(),
            "brain": {"verify_drops": False, "max_retries": 0},
        },
        calibration=cal,
        brain=MagicMock(),
        cameras=MagicMock(),
        arm=MagicMock(home_pose_deg={"shoulder_pan": 0.0}),
    )
    assert orch.verify_drops is False

    # Future-tense plan reply is never spoken literally after completing the drop
    mock_cams = MagicMock()
    mock_cams.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    mock_cams.encode_jpeg.return_value = b"jpeg"
    mock_brain = MagicMock()
    from src.brain.gemini_hydrogen import PickDropAction

    mock_brain.plan_task.return_value = PlanResponse(
        feasible=True,
        spoken_reply="I'll pick up the marshmallow and drop it into the cup.",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[0, 200],
                pick_box=[0, 190, 20, 210],
                grasp_p1=[0, 190],
                grasp_p2=[0, 210],
                estimated_height_mm=15,
                cup_point=[120, 160],
            )
        ],
    )
    mock_gk = MagicMock()
    orch2 = DrinkAssistantOrchestrator(
        cfg={
            "kinematics": _sample_kin_cfg(),
            "workspace": {
                **_sample_workspace_cfg(),
                "item_pick_z_m": {"marshmallow": 0.018},
                "cup_rim_z_m": 0.088,
                "transit_z_m": 0.110,
                "cup_drop_z_m": 0.102,
            },
            "brain": {"verify_drops": False, "max_retries": 0},
        },
        calibration=cal,
        brain=mock_brain,
        cameras=mock_cams,
        arm=MagicMock(home_pose_deg={j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}),
        gatekeeper=mock_gk,
        mode="cocoa",
    )
    assert orch2.handle_request("put a marshmallow in the cup") is True
    assert any("will there be anything else, sir or madam?" in str(call.args[0]).lower() for call in mock_gk.speak.call_args_list)
    assert not any("i'll pick up" in str(call.args[0]).lower() for call in mock_gk.speak.call_args_list)
    orch2.arm.relax_at_home.assert_called_once_with()


def test_explicit_marshmallow_drop_count_spoken_per_request_and_session() -> None:
    """Explicit marshmallow drop counters track per-request and cumulative cup drops across success and partial abort."""
    from src.brain.gemini_hydrogen import PickDropAction, VerificationResponse
    from src.hardware.arm import GripResult
    from src.skills.calibration import MatCalibration

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    home = {
        j: 0.0
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    }
    ws = {
        **_sample_workspace_cfg(),
        "item_pick_z_m": {"marshmallow": 0.018, "rigid_object": 0.012},
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 0.0},
            "rigid_object": {"close_pct": 18.0},
            "contact_detection": {
                "enabled": True,
                "item_types": ["marshmallow", "rigid_object"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
        },
        "wrist_servo": {"enabled": False, "max_regrab_attempts": 1},
    }
    m1 = PickDropAction(
        item_type="marshmallow",
        pick_point=[0, 200],
        pick_box=[0, 190, 20, 210],
        grasp_p1=[0, 190],
        grasp_p2=[0, 210],
        estimated_height_mm=15,
        cup_point=[120, 160],
    )
    m2 = PickDropAction(
        item_type="marshmallow",
        pick_point=[30, 220],
        pick_box=[20, 210, 40, 230],
        grasp_p1=[30, 210],
        grasp_p2=[30, 230],
        estimated_height_mm=15,
        cup_point=[120, 160],
    )
    toy = PickDropAction(
        item_type="rigid_object",
        pick_point=[30, 220],
        pick_box=[20, 210, 40, 230],
        grasp_p1=[30, 210],
        grasp_p2=[30, 230],
        estimated_height_mm=15,
        cup_point=[120, 160],
    )

    cams = MagicMock()
    cams.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpeg"
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)
    empty_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=40, peak_current_ma=10.0)
    arm = MagicMock(home_pose_deg=home)
    arm.execute_waypoints.return_value = held_grip
    arm.verify_gripper_hold.return_value = held_grip

    brain = MagicMock()
    brain.verify_drop.return_value = VerificationResponse(success=True, reason="Dropped cleanly.", spoken_reply="Cheers!")
    gk = MagicMock()
    gk.generate_item_joke.return_value = "Soft and fluffy!"

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": True, "max_retries": 0}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk,
    )

    # 1) Multi-marshmallow request (2 drops) -> finishes with butler sign-off while tracking drop counters
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Enjoy!", actions=[m1, m2])
    assert orch.handle_request("put 2 marshmallows in the cup") is True
    assert orch.last_request_marshmallow_drops == 2
    assert orch.marshmallow_drops_total == 2
    spoken1 = str(gk.speak.call_args.args[0]).lower()
    assert spoken1 == "will there be anything else, sir or madam?"
    exec_labels_2 = [wp.label for call in arm.execute_waypoints.call_args_list for wp in call.args[0]]
    assert exec_labels_2.count("RETURN_HOME") == 1
    assert exec_labels_2[-1] == "RETURN_HOME"

    # 2) Follow-up single marshmallow -> updates counters cleanly and finishes with butler sign-off
    gk.speak.reset_mock()
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Here you go!", actions=[m1])
    assert orch.handle_request("one more marshmallow") is True
    assert orch.last_request_marshmallow_drops == 1
    assert orch.marshmallow_drops_total == 3
    spoken2 = str(gk.speak.call_args.args[0]).lower()
    assert spoken2 == "will there be anything else, sir or madam?"
    assert "total in the cup" not in spoken2

    # 3) Partial failure: slot 1 drops, slot 2 fails post-lift hold -> matches bowl behavior (returns True & finishes cleanly)
    gk.speak.reset_mock()
    arm.execute_waypoints.side_effect = [
        held_grip,  # slot 1 to_pre
        held_grip,  # slot 1 pick_lift
        held_grip,  # slot 1 transit_home
        held_grip,  # slot 2 to_pre
        empty_grip,  # slot 2 pick_lift
        held_grip,  # slot 2 retry to_pre
        empty_grip,  # slot 2 retry pick_lift
    ]
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Done!", actions=[m1, m2])
    assert orch.handle_request("two more marshmallows") is True
    assert orch.last_request_marshmallow_drops == 1
    assert orch.marshmallow_drops_total == 4
    assert any(
        "will there be anything else, sir or madam?" in str(c.args[0]).lower()
        for c in gk.speak.call_args_list
    )
    assert not any("couldn't get a clean grip" in str(c.args[0]).lower() for c in gk.speak.call_args_list)

    # 4) Non-marshmallow item does not change marshmallow drop counts and also finishes with butler sign-off
    gk.speak.reset_mock()
    arm.execute_waypoints.side_effect = None
    arm.execute_waypoints.return_value = GripResult(contact_detected=True, final_pct=18.0, peak_load=300, peak_current_ma=80.0)
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="All set!", actions=[toy])
    assert orch.handle_request("put the block in the cup") is True
    assert orch.last_request_marshmallow_drops == 0
    assert orch.marshmallow_drops_total == 4
    assert str(gk.speak.call_args.args[0]).lower() == "will there be anything else, sir or madam?"


def test_more_than_five_marshmallows_declined_and_capped_to_five() -> None:
    """Requests or plans exceeding 5 marshmallows state the max-5 limit and deliver 5."""
    from src.brain.gemini_hydrogen import PickDropAction, VerificationResponse
    from src.hardware.arm import GripResult
    from src.main import _cap_marshmallow_request
    from src.skills.calibration import MatCalibration

    # 1) Text request normalization helper
    txt_8, cap_8 = _cap_marshmallow_request("put 8 marshmallows in the cup")
    assert cap_8 is True and "5 marshmallows" in txt_8
    txt_word, cap_word = _cap_marshmallow_request("can I have ten marshmallows")
    assert cap_word is True and "5 marshmallows" in txt_word
    txt_dozen, cap_dozen = _cap_marshmallow_request("a dozen marshmallows please")
    assert cap_dozen is True and "5 marshmallows" in txt_dozen
    txt_five, cap_five = _cap_marshmallow_request("five marshmallows please")
    assert cap_five is False and txt_five == "five marshmallows please"
    txt_lego, cap_lego = _cap_marshmallow_request("put 8 legos in the cup")
    assert cap_lego is False and txt_lego == "put 8 legos in the cup"

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    home = {
        j: 0.0
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    }
    ws = {
        **_sample_workspace_cfg(),
        "item_pick_z_m": {"marshmallow": 0.018},
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 0.0},
            "contact_detection": {
                "enabled": True,
                "item_types": ["marshmallow"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
        },
        "wrist_servo": {"enabled": False, "max_regrab_attempts": 0},
    }
    five_actions = [
        PickDropAction(
            item_type="marshmallow",
            pick_point=[20 + i * 15, 240],
            pick_box=[10 + i * 15, 230, 30 + i * 15, 250],
            grasp_p1=[20 + i * 15, 230],
            grasp_p2=[20 + i * 15, 250],
            estimated_height_mm=15,
            cup_point=[200, 100],
        )
        for i in range(5)
    ]
    seven_actions = [
        PickDropAction(
            item_type="marshmallow",
            pick_point=[20 + i * 12, 240],
            pick_box=[12 + i * 12, 230, 28 + i * 12, 250],
            grasp_p1=[20 + i * 12, 230],
            grasp_p2=[20 + i * 12, 250],
            estimated_height_mm=15,
            cup_point=[200, 100],
        )
        for i in range(7)
    ]

    cams = MagicMock()
    cams.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpeg"
    arm = MagicMock(home_pose_deg=home)
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)
    arm.execute_waypoints.return_value = held_grip
    arm.verify_gripper_hold.return_value = held_grip
    brain = MagicMock()
    brain.verify_drop.return_value = VerificationResponse(success=True, reason="All dropped.", spoken_reply="Cheers!")
    gk = MagicMock()
    gk.generate_item_joke.return_value = "Soft and fluffy!"

    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": True, "max_retries": 0}},
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk,
    )

    # 2) Explicit >5 request ("8 marshmallows") speaks limit notice, rewrites query to 5, drops 5
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Enjoy!", actions=five_actions)
    assert orch.handle_request("put 8 marshmallows in the cup", pre_speak="Right away!") is True
    assert "5 marshmallows" in brain.plan_task.call_args.args[1]
    assert "8 marshmallows" not in brain.plan_task.call_args.args[1]
    spoken_msgs = [str(c.args[0]) for c in gk.speak.call_args_list]
    assert any("sorry, the maximum is 5 marshmallows. i'm fetching five for you now." in m.lower() for m in spoken_msgs)
    assert not any(m == "Right away!" for m in spoken_msgs)
    assert orch.last_request_marshmallow_drops == 5
    assert orch.marshmallow_drops_total == 5
    assert spoken_msgs[-1].lower() == "will there be anything else, sir or madam?"

    eight_actions = [
        PickDropAction(
            item_type="marshmallow",
            pick_point=[20 + i * 10, 240],
            pick_box=[12 + i * 10, 230, 28 + i * 10, 250],
            grasp_p1=[20 + i * 10, 230],
            grasp_p2=[20 + i * 10, 250],
            estimated_height_mm=15,
            cup_point=[200, 100],
        )
        for i in range(8)
    ]

    # 3) Unnumbered explicit "all" request where Gemini returns 7 actions -> trimmed to 5 + speaks notice
    gk.speak.reset_mock()
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="All done!", actions=seven_actions)
    assert orch.handle_request("put all the marshmallows in the cup") is True
    spoken_msgs2 = [str(c.args[0]) for c in gk.speak.call_args_list]
    assert sum(1 for m in spoken_msgs2 if "maximum is 5 marshmallows" in m.lower() and "fetching" in m.lower()) == 1
    assert orch.last_request_marshmallow_drops == 5
    assert orch.marshmallow_drops_total == 10

    # 3b) Exact-5 request with 5+3 backups returned (8 total) -> drops 5 and NEVER says "maximum is 5"
    gk.speak.reset_mock()
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="All done!", actions=eight_actions)
    assert orch.handle_request("put 5 of the white marshmallows in the cup", pre_speak="Certainly!") is True
    spoken_exact5 = [str(c.args[0]) for c in gk.speak.call_args_list]
    assert not any("maximum is 5" in m.lower() for m in spoken_exact5)
    assert orch.last_request_marshmallow_drops == 5
    assert orch.marshmallow_drops_total == 15

    # 3c) Unnumbered plural (e.g. ASR "Bye, marshmallows.") with 5+3 backups -> drops 5 and NEVER says "maximum is 5"
    gk.speak.reset_mock()
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="All done!", actions=eight_actions)
    assert orch.handle_request("Bye, marshmallows.", pre_speak="Certainly!") is True
    spoken_unnum = [str(c.args[0]) for c in gk.speak.call_args_list]
    assert not any("maximum is 5" in m.lower() for m in spoken_unnum)
    assert orch.last_request_marshmallow_drops == 5
    assert orch.marshmallow_drops_total == 20

    # 4) Voice gatekeeper transcript preserves raw >5 count even if Gemma compacts request_text to "marshmallow"
    from src.main import handle_voice_transcript
    from src.voice.prompts import GatekeeperDecision

    gk.speak.reset_mock()
    gk.is_muted = False
    gk.evaluate_transcript.return_value = GatekeeperDecision(
        dispatch=True, reply="Right away!", request_text="marshmallow"
    )
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Enjoy!", actions=five_actions)
    assert handle_voice_transcript(orch, gk, "Mr S More put nine marshmallows in the cup") is True
    assert "5 marshmallows" in brain.plan_task.call_args.args[1]
    spoken_msgs3 = [str(c.args[0]) for c in gk.speak.call_args_list]
    assert any("sorry, the maximum is 5 marshmallows. i'm fetching five for you now." in m.lower() for m in spoken_msgs3)
    assert not any(m == "Right away!" for m in spoken_msgs3)

    # 5) Even if Gemini's spoken_reply claims "I dropped five marshmallows", only actual completed drops (2/5) are reported
    five_bowl_actions = [
        PickDropAction(
            item_type="marshmallow",
            pick_point=[50 + i * 5, 200],
            pick_box=[42 + i * 5, 192, 58 + i * 5, 208],
            grasp_p1=[50 + i * 5, 192],
            grasp_p2=[50 + i * 5, 208],
            estimated_height_mm=15,
            cup_point=[200, 100],
            bowl_box=[20, 160, 100, 240],
            bowl_rim_height_mm=80,
            item_center_z_mm=55,
        )
        for i in range(5)
    ]
    ws_bowl_2of5 = {
        **ws,
        "bowl_picking": {"fence_enabled": False, "side_measure_enabled": False},
        "wrist_servo": {"enabled": False, "max_regrab_attempts": 0},
    }
    empty_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=60, peak_current_ma=15.0)
    arm_p = MagicMock(home_pose_deg=home)
    # 5 bowl picks: #1 succeeds, #2 empty, #3 succeeds, #4 empty, #5 empty -> 2 drops total
    arm_p.execute_waypoints.side_effect = [
        None, held_grip, None,   # #1 to_pre, pick_lift, transit_home
        None, empty_grip,        # #2 to_pre, pick_lift (empty)
        None, held_grip, None,   # #3 to_pre, pick_lift, transit_home
        None, empty_grip,        # #4 to_pre, pick_lift (empty)
        None, empty_grip,        # #5 to_pre, pick_lift (empty)
    ]
    arm_p.verify_gripper_hold.side_effect = [held_grip, held_grip]
    brain_p = MagicMock()
    brain_p.plan_task.return_value = PlanResponse(
        feasible=True,
        spoken_reply="All done, I dropped five marshmallows into your cup!",
        actions=five_bowl_actions,
    )
    brain_p.verify_drop.return_value = VerificationResponse(
        success=True,
        reason="All clean.",
        spoken_reply="All done, I dropped five marshmallows into your cup!",
    )
    gk_p = MagicMock()
    gk_p.generate_item_joke.return_value = "Fluffy!"
    orch_p = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws_bowl_2of5, "brain": {"verify_drops": True, "max_retries": 0}},
        calibration=cal,
        brain=brain_p,
        cameras=cams,
        arm=arm_p,
        gatekeeper=gk_p,
    )
    assert orch_p.handle_request("put 5 marshmallows from the bowl in the cup") is True
    assert orch_p.last_request_marshmallow_drops == 2
    assert arm_p.move_home.call_count == 1  # Only returns home once after final #5 empty pick (never between #1..#4)
    final_msg = str(gk_p.speak.call_args.args[0]).lower()
    assert final_msg == "will there be anything else, sir or madam?"
    assert "dropped five" not in final_msg
    assert "five marshmallows" not in final_msg


def test_marshmallow_backup_candidates_lazy_ik_and_three_fail_recapture(monkeypatch) -> None:
    """Requests ask for +3 backup marshmallows, solve them lazily, stop at target, and recapture on 3 consecutive fails."""
    from src.brain.gemini_hydrogen import PickDropAction
    from src.hardware.arm import GripResult
    from src.skills.calibration import MatCalibration

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    home = {
        j: 0.0
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    }
    ws = {
        **_sample_workspace_cfg(),
        "item_pick_z_m": {"marshmallow": 0.018},
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "marshmallow_backup_candidates": 3,
        "max_consecutive_fails": 3,
        "bowl_picking": {"fence_enabled": False, "side_measure_enabled": False},
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 0.0},
            "contact_detection": {
                "enabled": True,
                "item_types": ["marshmallow"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
        },
        "wrist_servo": {"enabled": False, "max_regrab_attempts": 1},
    }
    cands = [
        PickDropAction(
            item_type="marshmallow",
            pick_point=[40 + i * 8, 220],
            pick_box=[32 + i * 8, 212, 48 + i * 8, 228],
            grasp_p1=[40 + i * 8, 212],
            grasp_p2=[40 + i * 8, 228],
            estimated_height_mm=15,
            cup_point=[200, 100],
            bowl_box=[20, 180, 120, 260],
            bowl_rim_height_mm=80,
            item_center_z_mm=55,
        )
        for i in range(6)
    ]
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)
    empty_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=60, peak_current_ma=15.0)

    # 1) Ask for 1 marshmallow -> Gemini query requests +3 backups (up to 4 total).
    #    #1 succeeds -> only 1 IK solved (backups #2..#4 remain lazy!), stops at 1 drop, never speaks max-5 warning.
    cams1 = MagicMock()
    cams1.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams1.encode_jpeg.return_value = b"jpeg"
    arm1 = MagicMock(home_pose_deg=home)
    arm1.execute_waypoints.side_effect = [None, held_grip, None]
    brain1 = MagicMock()
    brain1.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="All done!", actions=cands[:4])
    gk1 = MagicMock()
    gk1.generate_item_joke.return_value = "Sweet!"
    orch1 = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": False, "max_retries": 0}},
        calibration=cal,
        brain=brain1,
        cameras=cams1,
        arm=arm1,
        gatekeeper=gk1,
    )
    resolve_calls1 = {"n": 0}
    orig_resolve1 = orch1._resolve_action_plan

    def _spy_resolve1(*a, **kw):
        resolve_calls1["n"] += 1
        return orig_resolve1(*a, **kw)

    monkeypatch.setattr(orch1, "_resolve_action_plan", _spy_resolve1)
    assert orch1.handle_request("put 1 marshmallow in the cup") is True
    assert "up to 4 total" in brain1.plan_task.call_args.args[1]
    assert resolve_calls1["n"] == 1  # Backups #2..#4 were never IK-solved!
    assert orch1.last_request_marshmallow_drops == 1
    assert arm1.move_home.call_count == 0
    executed_1 = [wp.label for call in arm1.execute_waypoints.call_args_list for wp in call.args[0]]
    assert executed_1.count("RETURN_HOME") == 1
    assert not any("maximum is 5" in str(c.args[0]).lower() for c in gk1.speak.call_args_list)

    # 2) Miss #1 -> switches directly to lazy backup #2 (without homing or extra Gemini capture) and finishes after 1 drop!
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams2.encode_jpeg.return_value = b"jpeg"
    arm2 = MagicMock(home_pose_deg=home)
    arm2.execute_waypoints.side_effect = [
        None, empty_grip,       # primary #1 misses
        None, held_grip, None,  # lazy backup #2 succeeds -> drops -> RETURN_HOME
    ]
    brain2 = MagicMock()
    brain2.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="All done!", actions=cands[:4])
    orch2 = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": False, "max_retries": 0}},
        calibration=cal,
        brain=brain2,
        cameras=cams2,
        arm=arm2,
        gatekeeper=None,
    )
    assert orch2.handle_request("put a marshmallow in the cup") is True
    assert cams2.capture_overhead.call_count == 1  # No extra capture on 1 miss!
    assert arm2.move_home.call_count == 0
    assert orch2.last_request_marshmallow_drops == 1

    # 3) 3 consecutive misses on 2-marshmallow request (+3 backups -> 5 planned) -> homes arm & captures fresh overhead frame!
    cams3 = MagicMock()
    cams3.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams3.encode_jpeg.return_value = b"jpeg"
    arm3 = MagicMock(home_pose_deg=home)
    arm3.execute_waypoints.side_effect = [
        None, empty_grip,       # miss 1
        None, empty_grip,       # miss 2
        None, empty_grip,       # miss 3 -> triggers move_home + fresh capture!
        None, held_grip, None,  # refreshed #1 succeeds -> cup drop (no RETURN_HOME yet)
        None, held_grip, None,  # refreshed #2 succeeds -> cup drop -> RETURN_HOME
    ]
    brain3 = MagicMock()
    brain3.plan_task.side_effect = [
        PlanResponse(feasible=True, spoken_reply="Done!", actions=cands[:5]),
        PlanResponse(feasible=True, spoken_reply="Done!", actions=cands[:5]),
    ]
    orch3 = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": False, "max_retries": 0}},
        calibration=cal,
        brain=brain3,
        cameras=cams3,
        arm=arm3,
        gatekeeper=None,
    )
    assert orch3.handle_request("put 2 marshmallows in the cup") is True
    assert cams3.capture_overhead.call_count == 2
    assert brain3.plan_task.call_count == 2
    assert arm3.move_home.call_count == 1  # Homed once right after 3rd consecutive fail before recapture
    assert orch3.last_request_marshmallow_drops == 2

    # 4) Mat multi-pick with 0 backups ("put 3 marshmallows"): miss on #2 continues straight to #3 (no stale "put 3" retry),
    #    and final retry (if #3 also needs overhead re-acquire) asks Gemini for "1 marshmallow", not "3 marshmallows".
    cams4 = MagicMock()
    cams4.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams4.encode_jpeg.return_value = b"jpeg"
    arm4 = MagicMock(home_pose_deg=home)
    arm4.execute_waypoints.side_effect = [
        None, held_grip, None,   # mat #1 succeeds -> drops (stays out, no RETURN_HOME)
        None, empty_grip,        # mat #2 misses -> skips in-place retry & continues directly to #3!
        None, empty_grip,        # mat #3 misses -> last candidate retries once asking Gemini for 1 marshmallow
        None, held_grip, None,   # re-acquired replacement succeeds -> drops -> RETURN_HOME
    ]
    brain4 = MagicMock()
    brain4.plan_task.side_effect = [
        PlanResponse(feasible=True, spoken_reply="Done!", actions=cands[:3]),
        PlanResponse(feasible=True, spoken_reply="Got one!", actions=[cands[3]]),
    ]
    gk4 = MagicMock()
    gk4.generate_item_joke.return_value = "Sweet!"
    orch4 = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": False, "max_retries": 0}},
        calibration=cal,
        brain=brain4,
        cameras=cams4,
        arm=arm4,
        gatekeeper=gk4,
    )
    assert orch4.handle_request("put 3 marshmallows in the cup") is True
    assert orch4.last_request_marshmallow_drops == 2
    assert brain4.plan_task.call_count == 2
    assert brain4.plan_task.call_args_list[1].args[1] == "put 1 marshmallow in the cup"
    final4 = str(gk4.speak.call_args.args[0]).lower()
    assert final4 == "will there be anything else, sir or madam?"


def test_shortfall_replan_calls_gemini_again_and_speaks_retry_message() -> None:
    """When a full marshmallow plan finishes short of target, robot says 'Oh dear, please let me try again.' and replans once."""
    from src.brain.gemini_hydrogen import PickDropAction
    from src.hardware.arm import GripResult
    from src.skills.calibration import MatCalibration

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.5),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    home = {
        j: 0.0
        for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    }
    ws = {
        **_sample_workspace_cfg(),
        "item_pick_z_m": {"marshmallow": 0.018},
        "cup_rim_z_m": 0.088,
        "transit_z_m": 0.110,
        "cup_drop_z_m": 0.102,
        "marshmallow_backup_candidates": 3,
        "max_consecutive_fails": 3,
        "bowl_picking": {"fence_enabled": False, "side_measure_enabled": False},
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 0.0},
            "contact_detection": {
                "enabled": True,
                "item_types": ["marshmallow"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
        },
        "wrist_servo": {"enabled": False, "max_regrab_attempts": 1},
    }
    cands = [
        PickDropAction(
            item_type="marshmallow",
            pick_point=[40 + i * 8, 220],
            pick_box=[32 + i * 8, 212, 48 + i * 8, 228],
            grasp_p1=[40 + i * 8, 212],
            grasp_p2=[40 + i * 8, 228],
            estimated_height_mm=15,
            cup_point=[200, 100],
            bowl_box=[20, 180, 120, 260],
            bowl_rim_height_mm=80,
            item_center_z_mm=55,
        )
        for i in range(6)
    ]
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)
    empty_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=40, peak_current_ma=10.0)

    # 1) "3 marshmallows. please.": Plan 1 gets 2/3 drops -> says retry line -> Plan 2 gets 1 more -> 3 drops total!
    cams1 = MagicMock()
    cams1.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams1.encode_jpeg.return_value = b"jpeg"
    arm1 = MagicMock(home_pose_deg=home)
    arm1.execute_waypoints.side_effect = [
        None, held_grip, None,   # plan 1 #1 succeeds (stays out)
        None, empty_grip,        # plan 1 #2 misses -> continues to #3
        None, held_grip, None,   # plan 1 #3 succeeds -> RETURN_HOME -> 2/3 drops
        None, held_grip, None,   # plan 2 #1 succeeds -> RETURN_HOME -> stops at 1/1 remaining (even with backups!)
    ]
    brain1 = MagicMock()
    brain1.plan_task.side_effect = [
        PlanResponse(feasible=True, spoken_reply="Done!", actions=cands[:3]),
        PlanResponse(feasible=True, spoken_reply="Got it!", actions=cands[3:6]),
    ]
    gk1 = MagicMock()
    gk1.generate_item_joke.return_value = "Toasty!"
    orch1 = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": False, "max_retries": 1}},
        calibration=cal,
        brain=brain1,
        cameras=cams1,
        arm=arm1,
        gatekeeper=gk1,
    )
    assert orch1.handle_request("3 marshmallows. please.", pre_speak="Right away!") is True
    assert orch1.last_request_marshmallow_drops == 3
    assert brain1.plan_task.call_count == 2
    assert "put 1 marshmallow in the cup" in brain1.plan_task.call_args_list[1].args[1]
    assert gk1.generate_item_joke.call_count == 1  # No duplicate joke on second plan
    spoken1 = [str(c.args[0]).lower() for c in gk1.speak.call_args_list]
    assert "oh dear, please let me try again." in spoken1
    assert spoken1[-1] == "will there be anything else, sir or madam?"

    # 2) Replan returns feasible=False after 2/3 drops -> still spoke retry message & finishes cleanly reporting 2 drops
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams2.encode_jpeg.return_value = b"jpeg"
    arm2 = MagicMock(home_pose_deg=home)
    arm2.execute_waypoints.side_effect = [
        None, held_grip, None,
        None, empty_grip,
        None, held_grip, None,
    ]
    brain2 = MagicMock()
    brain2.plan_task.side_effect = [
        PlanResponse(feasible=True, spoken_reply="Done!", actions=cands[:3]),
        PlanResponse(feasible=False, spoken_reply="No more left!", actions=[]),
    ]
    gk2 = MagicMock()
    gk2.generate_item_joke.return_value = "Sweet!"
    orch2 = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"verify_drops": False, "max_retries": 1}},
        calibration=cal,
        brain=brain2,
        cameras=cams2,
        arm=arm2,
        gatekeeper=gk2,
    )
    assert orch2.handle_request("3 marshmallows. please.") is True
    assert orch2.last_request_marshmallow_drops == 2
    assert brain2.plan_task.call_count == 2
    spoken2 = [str(c.args[0]).lower() for c in gk2.speak.call_args_list]
    assert "oh dear, please let me try again." in spoken2
    assert spoken2[-1] == "will there be anything else, sir or madam?"


def test_call_plan_task_retries_once_on_contradictory_feasible_empty_actions() -> None:
    from unittest.mock import MagicMock

    import numpy as np

    from src.brain.gemini_hydrogen import PickDropAction, PlanResponse
    from src.main import DrinkAssistantOrchestrator
    from src.skills.calibration import MatCalibration

    schema = PlanResponse.model_json_schema()
    assert "actions" in schema.get("required", [])
    prop_keys = list((schema.get("properties") or {}).keys())
    assert prop_keys.index("actions") < prop_keys.index("spoken_reply")

    valid_act = PickDropAction(
        item_type="marshmallow",
        pick_point=[500, 500],
        pick_box=[480, 480, 520, 520],
        grasp_p1=[500, 480],
        grasp_p2=[500, 520],
        estimated_height_mm=15,
        cup_point=[300, 300],
        cup_height_mm=78,
    )
    brain = MagicMock()
    brain.plan_task.side_effect = [
        PlanResponse(feasible=True, actions=[], spoken_reply="All done, dropped the marshmallows in your cup!"),
        PlanResponse(feasible=True, actions=[valid_act], spoken_reply="All done!"),
    ]
    cal = MatCalibration(
        homography=np.eye(3, dtype=float),
        camera_position_m=(0.0, 0.0, 0.56),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    orch = DrinkAssistantOrchestrator(
        cfg={
            "kinematics": _sample_kin_cfg(),
            "workspace": {
                "gripper_profiles": {"open_pct": 75.0, "marshmallow": {"close_pct": 0.0}},
                "item_pick_z_m": {"marshmallow": 0.001},
            },
            "brain": {},
        },
        calibration=cal,
        brain=brain,
        cameras=MagicMock(),
        arm=MagicMock(home_pose_deg={}),
    )

    plan = orch._call_plan_task(b"jpg", "put 1 marshmallow in the cup")
    assert brain.plan_task.call_count == 2
    assert "feasible=true with actions=[]" in brain.plan_task.call_args_list[1].args[1]
    assert len(plan.actions) == 1


def test_prefer_90_deg_pick_over_20_deg_pick(monkeypatch: pytest.MonkeyPatch) -> None:
    """When both -90 deg and -20 deg picks exist, -90 deg is always preferred (single target, primary, and backup)."""
    from src.brain.gemini_hydrogen import PickDropAction
    from src.hardware.arm import GripResult
    from src.skills.ik_controller import SO101Kinematics, parse_joint_limits, resolve_cup_safe_plan

    kin_cfg = {
        "base_height_m": 0.1072,
        "shoulder_offset_x_m": 0.0264,
        "upper_arm_m": 0.116,
        "forearm_m": 0.135,
        "wrist_to_tip_m": 0.165,
        "upper_arm_dogleg_deg": 14.0,
        "workspace_radius_min_m": 0.12,
        "workspace_radius_max_m": 0.42,
        "min_z_m": -0.009,
    }
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 181.0,
        "wrist_flex": -100.0,
        "wrist_roll": 0.4,
        "gripper": 19.9,
    }
    arm_cfg = {
        "home_pose_deg": home,
        "joint_limits_deg": {
            "shoulder_pan": [-110.0, 110.0],
            "shoulder_lift": [-95.0, 95.0],
            "elbow_flex": [-100.0, 181.0],
            "wrist_flex": [-100.0, 110.0],
            "wrist_roll": [-150.0, 150.0],
            "gripper": [0.0, 100.0],
        },
    }
    ws = {
        "pre_grasp_offset_m": 0.052,
        "item_pick_z_m": {"marshmallow": 0.001, "sugar_cube": 0.003, "rigid_object": 0.004},
        "cup_rim_z_m": 0.078,
        "transit_z_m": 0.115,
        "cup_drop_z_m": 0.092,
        "use_estimated_cup_height": False,
        "cup_side_measure_enabled": False,
        "marshmallow_backup_candidates": 3,
        "max_consecutive_fails": 3,
        "cup_fencing": {"enabled": True},
        "pitched_reach": {
            "enabled": True,
            "fallback_pitch_deg": -20.0,
            "cup_fallback_pitch_deg": -20.0,
            "pure_z_descent": True,
            "z_step_m": 0.020,
            "min_wrist_z_m": 0.055,
            "approach_up_m": 0.050,
            "grip_pocket_inset_m": 0.0152,
            "fixed_jaw_clearance_m": 0.012,
            "pick_z_offset_m": 0.008,
            "open_clearance_m": 0.016,
        },
        "gripper_profiles": {
            "open_pct": 75.0,
            "marshmallow": {"close_pct": 10.0},
            "contact_detection": {
                "enabled": True,
                "item_types": ["marshmallow"],
                "toy_soft_profile": {"enabled": True, "load_threshold": 250, "load_delta": 40},
            },
        },
        "wrist_servo": {"enabled": False},
        "bowl_picking": {"fence_enabled": False, "side_measure_enabled": False},
    }

    # 1) Single-target overlap zone (reachable at both -90 deg and -20 deg) must pick at -90 deg.
    ik = SO101Kinematics(kin_cfg)
    limits = parse_joint_limits(arm_cfg)
    overlap_res = resolve_cup_safe_plan(
        ik=ik,
        pick_xyz=(0.200, 0.0, 0.001),
        cup_xyz=(0.180, 0.180, 0.078),
        item_type="marshmallow",
        workspace_cfg=ws,
        home_pose_deg=home,
        joint_limits_deg=limits,
        enforce_fence=False,
    )
    assert overlap_res.pick_pitch_deg == pytest.approx(-90.0)

    def _mk_m(y: int, x: int) -> PickDropAction:
        return PickDropAction(
            item_type="marshmallow",
            pick_point=[y, x],
            pick_box=[y - 8, x - 8, y + 8, x + 8],
            grasp_p1=[y - 8, x],
            grasp_p2=[y + 8, x],
            estimated_height_mm=15,
            cup_point=[220, 180],
        )

    outer_20_1 = _mk_m(20, 320)
    outer_20_2 = _mk_m(40, 320)
    outer_20_3 = _mk_m(60, 320)
    outer_20_4 = _mk_m(80, 320)
    inner_90_1 = _mk_m(20, 200)
    inner_90_2 = _mk_m(20, 165)

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.25, 0.0, 0.50),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    held_grip = GripResult(contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0)
    empty_grip = GripResult(contact_detected=False, final_pct=0.0, peak_load=60, peak_current_ma=15.0)

    # 2) Tier 0 keeps reachable -20 deg and -90 deg picks in Gemini order while lazy IK resolves only the first pick.
    cams1 = MagicMock()
    cams1.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams1.encode_jpeg.return_value = b"jpeg"
    arm1 = MagicMock(home_pose_deg=home)
    arm1.execute_waypoints.side_effect = [None, held_grip, None]
    brain1 = MagicMock()
    brain1.plan_task.return_value = PlanResponse(
        feasible=True,
        spoken_reply="All done!",
        actions=[outer_20_1, outer_20_2, outer_20_3, outer_20_4, inner_90_1],
    )
    orch1 = DrinkAssistantOrchestrator(
        cfg={"arm": arm_cfg, "kinematics": kin_cfg, "workspace": ws, "brain": {"verify_drops": False, "max_retries": 0}},
        calibration=cal,
        brain=brain1,
        cameras=cams1,
        arm=arm1,
        gatekeeper=None,
    )
    seen_targets1 = []
    orig_resolve1 = orch1._resolve_action_plan

    def _spy_resolve1(action, t, ws_arg, jl_arg):
        t_p, wps = orig_resolve1(action, t, ws_arg, jl_arg)
        seen_targets1.append((action.pick_point, t_p.pick_pitch_deg))
        return t_p, wps

    monkeypatch.setattr(orch1, "_resolve_action_plan", _spy_resolve1)
    assert orch1.handle_request("put 1 marshmallow in the cup") is True
    assert len(seen_targets1) == 1
    assert seen_targets1[0][0] == [20, 320]
    assert seen_targets1[0][1] == pytest.approx(-20.0)

    # 3) Backup ordering preserves Gemini order across -20 deg and -90 deg Tier-0 candidates, while unreachable candidates demote to Tier 3.
    cams2 = MagicMock()
    cams2.capture_overhead.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    cams2.encode_jpeg.return_value = b"jpeg"
    arm2 = MagicMock(home_pose_deg=home)
    arm2.execute_waypoints.side_effect = [
        None, empty_grip,       # outer_20_1 misses
        None, held_grip, None,  # inner_90_1 backup succeeds
    ]
    brain2 = MagicMock()
    brain2.plan_task.return_value = PlanResponse(
        feasible=True,
        spoken_reply="All done!",
        actions=[outer_20_1, inner_90_1, outer_20_2, inner_90_2],
    )
    orch2 = DrinkAssistantOrchestrator(
        cfg={"arm": arm_cfg, "kinematics": kin_cfg, "workspace": ws, "brain": {"verify_drops": False, "max_retries": 0}},
        calibration=cal,
        brain=brain2,
        cameras=cams2,
        arm=arm2,
        gatekeeper=None,
    )
    seen_targets2 = []
    orig_resolve2 = orch2._resolve_action_plan

    def _spy_resolve2(action, t, ws_arg, jl_arg):
        t_p, wps = orig_resolve2(action, t, ws_arg, jl_arg)
        seen_targets2.append((action.pick_point, t_p.pick_pitch_deg))
        return t_p, wps

    monkeypatch.setattr(orch2, "_resolve_action_plan", _spy_resolve2)
    assert orch2.handle_request("put 1 marshmallow in the cup") is True
    assert len(seen_targets2) == 2
    assert seen_targets2[0] == ([20, 320], pytest.approx(-20.0))
    assert seen_targets2[1] == ([20, 200], pytest.approx(-90.0))

    outer_unreachable = _mk_m(20, 480)
    demoted = orch2._prioritize_topdown_actions(
        [outer_unreachable, outer_20_1, inner_90_1],
        ws,
        limits,
    )
    assert [a.pick_point for a in demoted] == [[20, 320], [20, 200], [20, 480]]


def test_speech_end_flush_tracker_waits_for_silence_and_ignores_muted_or_noise() -> None:
    from src.voice.audio_pipeline import SpeechEndFlushTracker, pcm16_rms

    def _chunk(amp: int, n_samples: int = 1600) -> bytes:
        return np.full(n_samples, amp, dtype="<i2").tobytes()

    noise = _chunk(40)
    loud = _chunk(1200)
    assert pcm16_rms(b"") == 0.0
    assert pcm16_rms(loud) == pytest.approx(1200.0)

    tracker = SpeechEndFlushTracker(silence_s=1.0, min_speech_rms=250.0, max_speech_s=3.0)

    # 1) Ambient noise never triggers flush
    for _ in range(15):
        assert tracker.observe_chunk(noise) is False

    # 2) Single 100ms loud click (< 2 chunks) followed by silence never triggers flush
    assert tracker.observe_chunk(loud) is False
    for _ in range(15):
        assert tracker.observe_chunk(noise) is False

    # 3) Speech (3 chunks) -> 0.9s silence does NOT flush -> 1.0s silence flushes
    for _ in range(3):
        assert tracker.observe_chunk(loud) is False
    for _ in range(9):
        assert tracker.observe_chunk(noise) is False
    assert tracker.observe_chunk(noise) is True

    # 4) Mid-sentence 0.6s pause + resumed speech resets silence timer, then flushes 1.0s after 2nd phrase
    for _ in range(2):
        assert tracker.observe_chunk(loud) is False
    for _ in range(6):
        assert tracker.observe_chunk(noise) is False
    assert tracker.observe_chunk(loud) is False  # Resumes speech -> resets silence_s
    for _ in range(9):
        assert tracker.observe_chunk(noise) is False
    assert tracker.observe_chunk(noise) is True

    # 5) Muted audio suppresses & resets pending flush; reset() cancels pending flush on server done
    for _ in range(2):
        assert tracker.observe_chunk(loud) is False
    for _ in range(5):
        assert tracker.observe_chunk(noise) is False
    assert tracker.observe_chunk(loud, muted=True) is False
    for _ in range(12):
        assert tracker.observe_chunk(noise) is False  # Had been reset by muted=True

    # 6) Server speech marker triggers flush after 1.0s quiet even on soft audio
    tracker.mark_server_speech()
    for _ in range(9):
        assert tracker.observe_chunk(noise) is False
    assert tracker.observe_chunk(noise) is True

    # reset() clears pending state before silence finishes
    tracker.mark_server_speech()
    for _ in range(5):
        assert tracker.observe_chunk(noise) is False
    tracker.reset()
    for _ in range(12):
        assert tracker.observe_chunk(noise) is False

    # 7) max_speech_s safety cap flushes continuous loud audio
    flushed = any(tracker.observe_chunk(loud) for _ in range(32))
    assert flushed is True


def test_fast_match_transcript_handles_counted_plural_and_asr_homophones() -> None:
    """Speedup #4: singular, plural, counted, and ASR-misheard marshmallow phrases bypass Gemma cleanly."""
    cases = [
        ("Bye Marshmallows please.", "put 5 marshmallows in the cup"),
        ("Five marshmallows please", "put 5 marshmallows in the cup"),
        ("Put four marshmallows in the cup", "put 4 marshmallows in the cup"),
        ("Mr. S More, put 3 marshmallows from the bowl in my cup please", "put 3 marshmallows from the bowl in the cup"),
        ("Can you drop two more marshmallows in the cup?", "put 2 marshmallows in the cup"),
        ("Put all the marshmallows in the cup", "put all the marshmallows in the cup"),
        ("Some marshmallows please", "put marshmallows in the cup"),
        ("Mr. More marshmallow, please!", "put a marshmallow in the cup"),
        ("Mr S More put nine marshmallows in the cup", "put 9 marshmallows in the cup"),
    ]
    for phrase, expected_req in cases:
        dec = fast_match_transcript(phrase)
        assert dec is not None, f"Expected fast match for {phrase!r}"
        assert dec.dispatch is True
        assert dec.reply == "Right away!"
        assert dec.request_text == expected_req

    non_picks = [
        "Hey Mr. S More, tell me a marshmallow joke",
        "No marshmallows please",
        "Don't put marshmallows in the cup",
        "Put a marshmallow and a sugar cube in the cup",
        "Put the red lego in the cup",
        "Do you like marshmallows?",
    ]
    for phrase in non_picks:
        assert fast_match_transcript(phrase) is None, f"Unexpected fast match for {phrase!r}"

    orch = MagicMock()
    gk = MagicMock()
    gk.is_muted = False
    assert handle_voice_transcript(orch, gk, "Bye Marshmallows please.") is True
    gk.evaluate_transcript.assert_not_called()
    orch.handle_request.assert_called_once_with("put 5 marshmallows in the cup", pre_speak="Right away!")


def test_marshmallow_serving_portion_helping_ration_aliases() -> None:
    """'serving(s)', 'portion(s)', 'helping(s)', and 'ration(s)' resolve to marshmallows."""
    from src.main import _prepare_marshmallow_request, handle_voice_transcript
    from src.voice.gatekeeper import fast_match_transcript
    from src.voice.prompts import normalize_marshmallow_aliases

    fast_cases = [
        ("mr more 2 servings", "put 2 marshmallows in the cup"),
        ("Mr. S More, a helping please", "put a marshmallow in the cup"),
        ("Three portions from the bowl", "put 3 marshmallows from the bowl in the cup"),
        ("Mr More some rations", "put marshmallows in the cup"),
        ("2 servings of marshmallows", "put 2 marshmallows in the cup"),
        ("Mr More one ration", "put a marshmallow in the cup"),
    ]
    for phrase, expected_req in fast_cases:
        dec = fast_match_transcript(phrase)
        assert dec is not None, f"Expected fast match for {phrase!r}"
        assert dec.dispatch is True
        assert dec.reply == "Right away!"
        assert dec.request_text == expected_req

    non_matches = [
        "helping",
        "serving",
        "portion",
        "ration",
        "Mr More 2 servings of lego",
        "No servings please",
        "I am helping my friend",
    ]
    for phrase in non_matches:
        assert fast_match_transcript(phrase) is None, f"Unexpected fast match for {phrase!r}"

    orch = MagicMock()
    gk = MagicMock()
    gk.is_muted = False
    assert handle_voice_transcript(orch, gk, "mr more 2 servings") is True
    gk.evaluate_transcript.assert_not_called()
    orch.handle_request.assert_called_once_with("put 2 marshmallows in the cup", pre_speak="Right away!")

    clean_req, _plan_req, target_drops, was_capped = _prepare_marshmallow_request("7 portions")
    assert was_capped is True
    assert target_drops == 5
    assert "5 marshmallows" in clean_req.lower()

    assert normalize_marshmallow_aliases("2 servings of sugar cubes") == "2 servings of sugar cubes"
    assert normalize_marshmallow_aliases("2 servings") == "2 marshmallows"


def test_startup_overlaps_asr_init_and_premeasures_cup_and_bowl(tmp_path, monkeypatch) -> None:
    """Speedup #5: ASR starts in background while warming up, greeting, and silently pre-measuring cup/bowl."""
    from contextlib import contextmanager
    import queue
    import threading
    import cv2

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction
    from src.hardware.arm import GripResult
    from src.main import load_hardware_config, run_voice_loop

    cfg = load_hardware_config("config/hardware.yaml")
    cfg["workspace"]["wrist_servo"]["debug_dir"] = str(tmp_path)
    cfg["cameras"]["lens_cover_check"]["enabled"] = False
    assert cfg["workspace"].get("startup_premeasure") is True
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
    # In cal: x = 0.35 - 0.001*v, y = 0.25 - 0.001*u -> cup at (0.14, -0.11), bowl at (0.14, 0.12), mat pick at (0.20, 0.0)
    cup_box = [165, 315, 255, 405]
    bowl_box = [160, 80, 260, 180]
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    cv2.rectangle(frame, (315, 165), (405, 255), (190, 90, 20), -1)
    cv2.circle(frame, (360, 210), 20, (20, 20, 20), -1)
    cv2.rectangle(frame, (80, 160), (180, 260), (40, 40, 40), -1)

    prescan_act = PickDropAction(
        item_type="marshmallow",
        pick_point=[150, 250],
        pick_box=[142, 242, 158, 258],
        grasp_p1=[150, 242],
        grasp_p2=[150, 258],
        estimated_height_mm=15,
        cup_point=[210, 360],
        cup_box=cup_box,
        cup_height_mm=78,
    )
    prescan_plan = PlanResponse(
        feasible=True,
        spoken_reply="",
        actions=[prescan_act],
        obstacle_bowl_box=bowl_box,
        obstacle_bowl_rim_height_mm=80,
    )
    pick_act = prescan_act.model_copy(update={"bowl_box": bowl_box, "bowl_rim_height_mm": 60})
    pick_plan = PlanResponse(feasible=True, spoken_reply="Done!", actions=[pick_act])

    cams = MagicMock()
    cams.capture_overhead.return_value = frame
    cams.encode_jpeg.return_value = b"jpg"
    cams.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)

    brain = MagicMock()
    brain.plan_task.side_effect = [prescan_plan, pick_plan]
    brain.measure_cup.return_value = CupMeasureResponse(cup_height_mm=102, cup_diameter_mm=82, reason="mug")
    brain.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=60, bowl_diameter_mm=145, item_center_z_mm=20, fill_level="low", reason="bowl"
    )

    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 96.0,
        "wrist_flex": 63.0,
        "wrist_roll": 0.0,
        "gripper": 0.0,
    }
    arm = MagicMock(dry_run=False, home_pose_deg=home)
    arm.execute_waypoints.return_value = GripResult(
        contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0
    )

    timeline: list[tuple[str, bool]] = []
    spoken: list[str] = []

    class FakeGatekeeper:
        def __init__(self) -> None:
            self.is_muted = False

        @contextmanager
        def suppress_listening(self):
            self.is_muted = True
            timeline.append(("suppress_enter", self.is_muted))
            try:
                yield
            finally:
                self.is_muted = False
                timeline.append(("suppress_exit", self.is_muted))

        def warmup_tts(self) -> None:
            timeline.append(("warmup_tts", self.is_muted))

        def warmup_llm(self) -> None:
            timeline.append(("warmup_llm", self.is_muted))

        def speak(self, text: str) -> None:
            timeline.append(("speak", self.is_muted))
            spoken.append(text)

        def generate_item_joke(self, *_args, **_kwargs) -> str:
            return "Sweet!"

        def evaluate_transcript(self, *_args, **_kwargs):  # pragma: no cover - fast-match should bypass Gemma
            raise AssertionError("fast_match should bypass Gemma")

    gk = FakeGatekeeper()
    orch = DrinkAssistantOrchestrator(
        cfg=cfg,
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk,
        verify_drops=False,
        mode="toy",
    )

    def _wrap_measure_cup(*args, **kwargs):
        timeline.append(("measure_cup", gk.is_muted))
        return CupMeasureResponse(cup_height_mm=102, cup_diameter_mm=82, reason="mug")

    brain.measure_cup.side_effect = _wrap_measure_cup

    asr_stop_ref: list[threading.Event] = []
    asr_queue: queue.Queue[str] = queue.Queue()

    class FakeASR:
        def __init__(self, _cfg) -> None:
            pass

        def start_background(self, is_muted, stop_event=None):
            timeline.append(("asr_start_background", bool(is_muted())))
            stop = stop_event or threading.Event()
            asr_stop_ref.append(stop)
            asr_queue.put("Bye Marshmallows please.")
            thread = threading.Thread(target=lambda: None, daemon=True)
            thread.start()
            return asr_queue, thread, stop

    monkeypatch.setattr("src.main.WhisperASRClient", FakeASR)

    orig_handle_request = orch.handle_request
    handled_requests: list[str] = []

    def _handle_and_stop(req: str, *, pre_speak: str | None = None) -> bool:
        handled_requests.append(req)
        ok = orig_handle_request(req, pre_speak=pre_speak)
        if asr_stop_ref:
            asr_stop_ref[0].set()
        return ok

    orch.handle_request = _handle_and_stop  # type: ignore[method-assign]

    run_voice_loop(orch, gk, use_stdin=False)

    # 1) ASR background session started inside muted window BEFORE warmup, premeasure, and ready greeting
    suppress_exit_idx = timeline.index(("suppress_exit", False))
    startup_events = timeline[:suppress_exit_idx]
    startup_names = [name for name, _muted in startup_events]
    assert startup_names == [
        "suppress_enter",
        "asr_start_background",
        "warmup_tts",
        "warmup_llm",
        "measure_cup",
        "speak",
    ]
    for event_name, muted in startup_events:
        assert muted is True, f"Expected mic muted during {event_name}"

    # 2) Pre-measure populated BOTH cup and bowl caches silently, relaxed arm at home, and 1st request hit warm caches
    assert brain.measure_cup.call_count == 1
    assert brain.measure_bowl.call_count == 1
    assert arm.relax_at_home.call_count >= 1
    assert orch._measured_cup is not None and orch._measured_cup.height_mm == 102
    assert orch._measured_bowl is not None and orch._measured_bowl.rim_height_mm == 60
    assert handled_requests == ["put 5 marshmallows in the cup"]
    assert not any("measuring the" in msg.lower() for msg in spoken)
    assert any("ready to help" in msg.lower() for msg in spoken)
    assert asr_stop_ref and asr_stop_ref[0].is_set()


def test_handle_request_emits_stage_timing_summary_once(tmp_path, caplog) -> None:
    """Speedup #6: emit one [TIMING] summary log at Action 1 descent/grasp and clear _active_timing afterward."""
    import logging

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction
    from src.hardware.arm import GripResult
    from src.main import load_hardware_config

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
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    act1 = PickDropAction(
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
        bowl_rim_height_mm=60,
        item_center_z_mm=20,
    )
    act2 = act1.model_copy(
        update={
            "pick_point": [205, 135],
            "pick_box": [197, 127, 213, 143],
            "grasp_p1": [205, 127],
            "grasp_p2": [205, 143],
        }
    )

    cams = MagicMock()
    cams.capture_overhead.return_value = frame
    cams.capture_wrist.return_value = np.full((480, 640, 3), 120, dtype=np.uint8)
    cams.encode_jpeg.return_value = b"jpg"
    brain = MagicMock()
    brain.plan_task.return_value = PlanResponse(feasible=True, spoken_reply="Done!", actions=[act1, act2])
    brain.measure_cup.return_value = CupMeasureResponse(cup_height_mm=95, cup_diameter_mm=85, reason="mug")
    brain.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=60, bowl_diameter_mm=145, item_center_z_mm=20, fill_level="low", reason="bowl"
    )
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 96.0,
        "wrist_flex": 63.0,
        "wrist_roll": 0.0,
        "gripper": 0.0,
    }
    arm = MagicMock(dry_run=False, home_pose_deg=home)
    arm.execute_waypoints.return_value = GripResult(
        contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0
    )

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

    with caplog.at_level(logging.INFO):
        assert orch.handle_request("put 2 marshmallows in the cup") is True

    timing_logs = [rec.message for rec in caplog.records if "[TIMING] total=" in rec.message]
    assert len(timing_logs) == 1
    msg = timing_logs[0]
    for field in ("capture=", "plan=", "measure_move=", "measure_wait=", "ik=", "move="):
        assert field in msg, f"Missing {field} in timing log: {msg}"
    assert orch._active_timing is None


def test_pre_speak_tells_item_joke_concurrently_during_plan_task(tmp_path) -> None:
    """Item joke plays right after pre_speak ('Right away!') while plan_task runs in parallel."""
    from contextlib import contextmanager
    import threading

    from src.brain.gemini_hydrogen import BowlMeasureResponse, CupMeasureResponse, PickDropAction
    from src.hardware.arm import GripResult
    from src.main import MeasuredBowl, MeasuredCup, load_hardware_config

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
    frame = np.full((1000, 1000, 3), 210, dtype=np.uint8)
    act = PickDropAction(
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
        bowl_rim_height_mm=60,
        item_center_z_mm=20,
    )

    events: list[str] = []
    spoken: list[str] = []
    joke_spoken = threading.Event()

    class _FakeGatekeeper:
        @contextmanager
        def suppress_listening(self):
            yield

        def generate_item_joke(self, *_args, **_kwargs) -> str:
            return "Why did the marshmallow cross the road?"

        def speak(self, text: str) -> None:
            spoken.append(text)
            if text == "Right away!":
                events.append("ack_spoken")
            elif text == "Why did the marshmallow cross the road?":
                events.append("joke_spoken")
                joke_spoken.set()

    gk = _FakeGatekeeper()
    gk_spy = MagicMock(wraps=gk)

    cams = MagicMock()
    cams.capture_overhead.return_value = frame
    cams.encode_jpeg.return_value = b"jpg"
    brain = MagicMock()

    def _plan_after_joke(*_args, **_kwargs):
        assert joke_spoken.wait(timeout=3.0), "Joke did not speak while plan_task was running"
        events.append("plan_task_end")
        return PlanResponse(feasible=True, spoken_reply="Done!", actions=[act])

    brain.plan_task.side_effect = _plan_after_joke
    brain.measure_cup.return_value = CupMeasureResponse(cup_height_mm=95, cup_diameter_mm=85, reason="mug")
    brain.measure_bowl.return_value = BowlMeasureResponse(
        bowl_rim_height_mm=60, bowl_diameter_mm=145, item_center_z_mm=20, fill_level="low", reason="bowl"
    )
    home = {
        "shoulder_pan": -5.4,
        "shoulder_lift": -95.0,
        "elbow_flex": 96.0,
        "wrist_flex": 63.0,
        "wrist_roll": 0.0,
        "gripper": 0.0,
    }
    arm = MagicMock(dry_run=False, home_pose_deg=home)
    arm.execute_waypoints.return_value = GripResult(
        contact_detected=True, final_pct=20.0, peak_load=260, peak_current_ma=60.0
    )

    orch = DrinkAssistantOrchestrator(
        cfg=cfg,
        calibration=cal,
        brain=brain,
        cameras=cams,
        arm=arm,
        gatekeeper=gk_spy,
        verify_drops=False,
        mode="toy",
    )
    from src.main import MeasuredBowl, MeasuredCup

    orch._measured_cup = MeasuredCup(center_xy=(0.14, -0.11), height_mm=95, diameter_mm=85, radius_m=0.045)
    orch._measured_bowl = MeasuredBowl(
        center_xy=(0.14, 0.12), rim_height_mm=60, diameter_mm=145, radius_m=0.0725, item_center_z_mm=20
    )

    assert orch.handle_request("put 4 marshmallows in the cup", pre_speak="Right away!") is True
    assert gk_spy.generate_item_joke.call_count == 1
    assert spoken[:2] == ["Right away!", "Why did the marshmallow cross the road?"]
    assert events.index("ack_spoken") < events.index("joke_spoken") < events.index("plan_task_end")


def test_addresses_mr_smore_handles_smores_plural_variant() -> None:
    """Whisper plural/possessive transcripts ('Mr. S'mores', 'Mr. Smores') must trigger Gemma and fast-match."""
    assert addresses_mr_smore("Mr. S'mores, tell me a joke.") is True
    assert addresses_mr_smore("Mr. Smores, what is 2 plus 2?") is True
    assert should_evaluate_transcript("Mr. S'mores, tell me a joke.") is True
    assert fast_match_transcript("Mr. S'mores, tell me a joke.") is None
    dec = fast_match_transcript("Mr. S'mores, four marshmallows please.")
    assert dec is not None and dec.request_text == "put 4 marshmallows in the cup"
    assert addresses_mr_smore("So I went to the store") is False


def test_kid_jokes_csv_intercepts_direct_and_item_jokes_without_calling_gemma(monkeypatch) -> None:
    """Direct joke requests and pick-time item jokes come from data/kid_jokes.csv with zero Gemma calls."""
    import httpx
    from src.voice import KidJokeBank, VoiceGatekeeper, match_joke_request

    bank = KidJokeBank("data/kid_jokes.csv")
    assert len(bank) == 325
    assert set(bank.categories) == {
        "butler",
        "cup",
        "holiday_party",
        "hot_cocoa",
        "marshmallow",
        "robot",
        "vibecoding",
    }
    first_marsh = bank.next_joke("marshmallow")
    assert first_marsh is not None and not first_marsh.startswith("'") and not first_marsh.endswith("'")

    assert match_joke_request("Mr. Moore, tell me a marshmallow joke.") == (True, "marshmallow")
    assert match_joke_request("Mr. S'mores, tell me a joke.") == (True, None)
    assert match_joke_request("Hey Mr. S More, tell me a robot joke") == (True, "robot")
    assert match_joke_request("Mr. S More, tell me a holiday party joke") == (True, "holiday_party")
    assert match_joke_request("Mr. S More, tell me a vibe coding joke") == (True, "vibecoding")
    assert match_joke_request("Tell me a marshmallow joke") == (False, None)
    assert match_joke_request("Mr. S More, put a marshmallow in the cup and tell me a joke") == (False, None)
    assert match_joke_request("Mr. S More, what is 2 plus 2?") == (False, None)

    def _fail_http(*_args, **_kwargs):
        raise AssertionError("Gemma HTTP client must not be called for jokes")

    monkeypatch.setattr(httpx, "Client", _fail_http)

    gk = VoiceGatekeeper({
        "gemma_api_url": "http://127.0.0.1:9/v1/chat/completions",
        "gemma_model": "gemma-4-E2B_q4_0-it",
        "tts_api_url": "http://127.0.0.1:9/speak",
        "mute_padding_s": 0.0,
    })

    d1 = gk.evaluate_transcript("Mr. Moore, tell me a marshmallow joke.")
    d2 = gk.evaluate_transcript("Mr. Moore, tell me a marshmallow joke.")
    assert d1.dispatch is False and d1.request_text == "" and d1.reply in bank._by_category["marshmallow"]
    assert d2.dispatch is False and d2.request_text == "" and d2.reply in bank._by_category["marshmallow"]
    assert d1.reply != d2.reply

    d_any = gk.evaluate_transcript("Mr. S'mores, tell me a joke.")
    assert d_any.dispatch is False and d_any.request_text == "" and d_any.reply in bank._all

    marsh_item_joke = gk.generate_item_joke("put 2 marshmallows in the cup", item_type="marshmallow")
    assert marsh_item_joke in bank._by_category["marshmallow"]

    fox_joke = gk.generate_item_joke("put the fox in the cup", item_type="rigid_object")
    assert "fox" in fox_joke.lower()


def test_marshmallow_reach_block_speaks_out_of_reach_reply(tmp_path) -> None:
    """When marshmallow picks fail with a REACH block after alternates, butler asks to move them closer."""
    from src.brain.gemini_hydrogen import PickDropAction

    cal = MatCalibration(
        homography=np.diag([0.001, 0.001, 1.0]),
        camera_position_m=(0.03, 0.0, 0.57),
        image_width=1000,
        image_height=1000,
        reprojection_error_m=0.0,
    )
    unreachable_marsh = PlanResponse(
        feasible=True,
        spoken_reply="Here we go!",
        actions=[
            PickDropAction(
                item_type="marshmallow",
                pick_point=[450, 450],  # y=450, x=450 -> (0.45, 0.45) well past 0.32m reach
                pick_box=[440, 440, 460, 460],
                grasp_p1=[440, 450],
                grasp_p2=[460, 450],
                estimated_height_mm=15,
                cup_point=[200, 100],   # (0.10, 0.20) comfortably inside reach
                cup_box=[150, 50, 250, 150],
                cup_height_mm=90,
            )
        ],
    )
    mock_brain = MagicMock()
    mock_brain.plan_task.return_value = PlanResponse(feasible=False, spoken_reply="", actions=[])
    mock_gk = MagicMock()
    ws = {
        **_sample_workspace_cfg(),
        "max_alternate_picks": 1,
        "wrist_servo": {"enabled": False, "debug_dir": str(tmp_path)},
        "cup_fencing": {"enabled": False},
    }
    orch = DrinkAssistantOrchestrator(
        cfg={"kinematics": _sample_kin_cfg(), "workspace": ws, "brain": {"max_retries": 0}},
        calibration=cal,
        brain=mock_brain,
        cameras=MagicMock(),
        arm=MagicMock(home_pose_deg={"shoulder_pan": 0.0}),
        gatekeeper=mock_gk,
        verify_drops=False,
    )

    ok = orch._execute_plan(
        unreachable_marsh,
        request_text="put 1 marshmallow in the cup",
        frame=np.zeros((1000, 1000, 3), dtype=np.uint8),
    )
    assert ok is False
    mock_gk.speak.assert_called_once_with(
        "I do beg your pardon, but the marshmallows appear to be just beyond my reach. "
        "Might I trouble you to place them a little closer, and well clear of the cups?"
    )


def test_intro_question_returns_verbose_british_butler_reply_without_gemma(monkeypatch) -> None:
    """Addressed capability/intro and user how-to questions reply in British butler style."""
    import httpx
    from src.voice.prompts import (
        _BUTLER_HOW_TO_REPLY,
        _BUTLER_INTRO_REPLY,
        match_how_to_request,
        match_intro_request,
    )

    assert match_intro_request("Mr More what do you do?") is True
    assert match_intro_request("Mr. S'mores, what can you do?") is True
    assert match_intro_request("Mr. S More, who are you?") is True
    assert match_intro_request("Mr. S More, introduce yourself") is True
    assert match_intro_request("What do you do?") is False
    assert match_intro_request("Mr. S More, tell me a joke") is False

    assert match_how_to_request("Mr More what do I do?") is True
    assert match_how_to_request("Mr. S More, what should I do?") is True
    assert match_how_to_request("Mr. S More, where do I put my cup?") is True
    assert match_how_to_request("Mr. S More, how does this work?") is True
    assert match_how_to_request("What do I do?") is False
    assert match_how_to_request("Mr. S More, put a marshmallow in my cup") is False

    def _fail_http(*_args, **_kwargs):
        raise AssertionError("Gemma HTTP client must not be called for intro or how-to questions")

    monkeypatch.setattr(httpx, "Client", _fail_http)

    gk = VoiceGatekeeper({
        "gemma_api_url": "http://127.0.0.1:9/v1/chat/completions",
        "gemma_model": "gemma-4-E2B_q4_0-it",
        "tts_api_url": "http://127.0.0.1:9/speak",
        "mute_padding_s": 0.0,
    })
    dec = gk.evaluate_transcript("Mr More what do you do?")
    assert dec.dispatch is False
    assert dec.request_text == ""
    assert dec.reply == _BUTLER_INTRO_REPLY
    low = dec.reply.lower()
    assert "cup" in low and "marshmallow" in low and "small toys" in low

    how_to_dec = gk.evaluate_transcript("Mr More what do I do?")
    assert how_to_dec.dispatch is False
    assert how_to_dec.request_text == ""
    assert how_to_dec.reply == _BUTLER_HOW_TO_REPLY
    how_to_low = how_to_dec.reply.lower()
    assert "dear" in how_to_low
    assert "cup" in how_to_low
    assert "marshmallow" in how_to_low
    assert "small toys" in how_to_low
