"""Local Gemma gatekeeper runtime, Kokoro TTS playback, and anti-loop mic muting."""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import httpx

from src.voice.prompts import (
    _BUTLER_HOW_TO_REPLY,
    _BUTLER_INTRO_REPLY,
    GatekeeperDecision,
    KidJokeBank,
    addresses_mr_smore,
    build_gatekeeper_messages,
    extract_joke_subject,
    fallback_item_joke,
    fast_match_transcript,
    match_how_to_request,
    match_intro_request,
    match_joke_request,
    parse_gatekeeper_json,
    should_evaluate_transcript,
)

logger = logging.getLogger(__name__)

__all__ = [
    "GatekeeperDecision",
    "KidJokeBank",
    "VoiceGatekeeper",
    "addresses_mr_smore",
    "build_tts_payload",
    "ensure_playback_unmuted",
    "extract_joke_subject",
    "fast_match_transcript",
    "match_joke_request",
    "parse_gatekeeper_json",
    "should_evaluate_transcript",
]


def ensure_playback_unmuted(playback_device: str, default_volume_pct: int = 85) -> bool:
    """Unmute ALSA PCM playback if the configured card starts muted or at 0% volume."""
    match = re.search(r"CARD=([^,:]+)", playback_device or "")
    if not match:
        return False
    card = match.group(1).strip()
    try:
        probe = subprocess.run(
            ["amixer", "-c", card, "sget", "PCM"],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            return False
        if "[off]" not in probe.stdout and "[0%]" not in probe.stdout:
            return False
        res = subprocess.run(
            ["amixer", "-q", "-c", card, "sset", "PCM", f"{int(default_volume_pct)}%", "unmute"],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            logger.info("Unmuted ALSA card '%s' PCM to %d%%", card, int(default_volume_pct))
            return True
    except OSError:
        return False
    return False


def build_tts_payload(
    tts_api_url: str,
    text: str,
    voice: str = "af_heart",
    speed: float = 1.0,
    lang: str = "en-us",
) -> dict[str, Any]:
    """Format request JSON for Kokoro `/speak` or OpenAI-style `/audio/speech`."""
    if tts_api_url.rstrip("/").endswith("/speak"):
        return {
            "text": text,
            "voice": voice,
            "speed": speed,
            "lang": lang,
        }
    return {"input": text, "response_format": "wav"}


class VoiceGatekeeper:
    """Coordinates local Gemma gatekeeping, local TTS, and mic mute locking."""

    def __init__(self, voice_cfg: dict[str, Any], *, on_speak: Any = None) -> None:
        self.gemma_api_url = str(voice_cfg["gemma_api_url"])
        self.gemma_model = str(voice_cfg["gemma_model"])
        self.tts_api_url = str(voice_cfg["tts_api_url"])
        self.tts_voice = str(voice_cfg.get("tts_voice", "af_heart"))
        self.tts_speed = float(voice_cfg.get("tts_speed", 1.0))
        self.tts_lang = str(voice_cfg.get("tts_lang", "en-us"))
        self.playback_device = str(voice_cfg.get("playback_device", "")).strip()
        self.mute_padding_s = float(voice_cfg.get("mute_padding_s", 0.5))
        self.on_speak = on_speak
        self._mute_event = threading.Event()
        self._mute_lock = threading.Lock()
        self._mute_depth = 0
        self._manual_mute = False
        self._speaker_muted = False
        self._joke_idx = 0
        self.joke_bank = KidJokeBank(voice_cfg.get("jokes_csv_path", "data/kid_jokes.csv"))
        self._audio_unmute_checked = False

    @property
    def is_muted(self) -> bool:
        return self._mute_event.is_set()

    @property
    def manual_muted(self) -> bool:
        with self._mute_lock:
            return self._manual_mute

    def set_manual_muted(self, muted: bool) -> bool:
        """Enable or disable persistent manual mic mute (survives suppress_listening)."""
        with self._mute_lock:
            self._manual_mute = bool(muted)
            if self._manual_mute or self._mute_depth > 0:
                self._mute_event.set()
            else:
                self._mute_event.clear()
            return self._manual_mute

    @property
    def speaker_muted(self) -> bool:
        with self._mute_lock:
            return self._speaker_muted

    def set_speaker_muted(self, muted: bool) -> bool:
        """Enable or disable speaker audio output (transcripts still log cleanly)."""
        with self._mute_lock:
            self._speaker_muted = bool(muted)
            return self._speaker_muted

    @contextmanager
    def suppress_listening(self) -> Iterator[None]:
        """Mute voice intake while TTS speaks or servos move (re-entrant & thread-safe)."""
        with self._mute_lock:
            self._mute_depth += 1
            self._mute_event.set()
        try:
            yield
        finally:
            should_pad = False
            with self._mute_lock:
                self._mute_depth = max(0, self._mute_depth - 1)
                should_pad = self._mute_depth == 0 and not self._manual_mute
            if should_pad:
                if self.mute_padding_s > 0:
                    import time

                    time.sleep(self.mute_padding_s)
                with self._mute_lock:
                    if self._mute_depth == 0 and not self._manual_mute:
                        self._mute_event.clear()

    def get_csv_joke(self, category: str | None = None) -> str:
        """Return a joke from `data/kid_jokes.csv` (or curated fallback if CSV is missing)."""
        joke = self.joke_bank.next_joke(category=category)
        if joke:
            return joke
        joke = fallback_item_joke("marshmallow", self._joke_idx)
        self._joke_idx += 1
        return joke

    def generate_item_joke(
        self,
        item_name: str,
        item_type: str = "marshmallow",
        timeout_s: float = 10.0,
    ) -> str:
        """Return an instant kid joke matching the item being retrieved from CSV or fallback."""
        del timeout_s
        subject = extract_joke_subject(item_name, item_type=item_type)
        joke = self.joke_bank.find_subject_joke(subject)
        if joke:
            return joke
        if item_type in ("marshmallow", "sugar_cube"):
            joke = self.joke_bank.next_joke("marshmallow")
            if joke:
                return joke
        joke = fallback_item_joke(subject, self._joke_idx)
        self._joke_idx += 1
        return joke

    def generate_marshmallow_joke(self, timeout_s: float = 10.0) -> str:
        """Backward-compatible wrapper returning a marshmallow joke."""
        return self.generate_item_joke("marshmallow", item_type="marshmallow", timeout_s=timeout_s)

    def evaluate_transcript(
        self,
        transcript: str,
        mode: str = "toy",
        timeout_s: float = 30.0,
    ) -> GatekeeperDecision:
        """Intercept direct CSV jokes locally; otherwise gate chatter vs. requests with Gemma."""
        del mode
        text = transcript.strip()
        if not should_evaluate_transcript(text):
            return GatekeeperDecision(dispatch=False, reply="", request_text="")
        is_joke, joke_category = match_joke_request(text)
        if is_joke:
            return GatekeeperDecision(
                dispatch=False,
                reply=self.get_csv_joke(joke_category),
                request_text="",
            )
        if match_intro_request(text):
            return GatekeeperDecision(
                dispatch=False,
                reply=_BUTLER_INTRO_REPLY,
                request_text="",
            )
        if match_how_to_request(text):
            return GatekeeperDecision(
                dispatch=False,
                reply=_BUTLER_HOW_TO_REPLY,
                request_text="",
            )

        payload = {
            "model": self.gemma_model,
            "messages": build_gatekeeper_messages(text),
            "temperature": 0.25,
            "max_tokens": 90,
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(self.gemma_api_url, json=payload)
            if resp.status_code in (400, 422):
                payload.pop("response_format", None)
                resp = client.post(self.gemma_api_url, json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        decision = parse_gatekeeper_json(content)
        if not decision.dispatch and not addresses_mr_smore(text):
            return GatekeeperDecision(dispatch=False, reply="", request_text="")
        return decision

    def warmup_llm(self, timeout_s: float = 60.0) -> None:
        """Best-effort warmup call so llamacpp-npu-runner loads Gemma and caches the system prompt onto HTP0."""
        payload = {
            "model": self.gemma_model,
            "messages": build_gatekeeper_messages("ok"),
            "max_tokens": 1,
            "temperature": 0.25,
        }
        try:
            logger.info("Warming up local Gemma gatekeeper (%s)...", self.gemma_model)
            with httpx.Client(timeout=timeout_s) as client:
                client.post(self.gemma_api_url, json=payload)
        except Exception as exc:
            logger.debug("Gemma warmup skipped (%s)", exc)

    def warmup_tts(self, timeout_s: float = 10.0) -> None:
        """Best-effort warmup call for Kokoro TTS and speaker unmute guard."""
        if not self._audio_unmute_checked:
            self._audio_unmute_checked = True
            ensure_playback_unmuted(self.playback_device)
        if not self.tts_api_url.rstrip("/").endswith("/speak"):
            return
        warmup_url = f"{self.tts_api_url.rstrip('/')[:-len('/speak')]}/warmup"
        try:
            with httpx.Client(timeout=timeout_s) as client:
                client.post(warmup_url)
        except Exception as exc:
            logger.debug("Kokoro warmup skipped (%s)", exc)

    def speak(self, text: str, timeout_s: float = 20.0) -> None:
        """Synthesize text via the local Kokoro/Piper TTS container and play over USB speaker."""
        message = text.strip()
        if not message:
            return
        if self.on_speak is not None:
            try:
                self.on_speak(message)
            except Exception:
                pass
        if self.speaker_muted:
            return
        if not self._audio_unmute_checked:
            self._audio_unmute_checked = True
            ensure_playback_unmuted(self.playback_device)

        payload = build_tts_payload(
            self.tts_api_url,
            message,
            voice=self.tts_voice,
            speed=self.tts_speed,
            lang=self.tts_lang,
        )
        aplay_cmd = ["aplay", "-q"]
        if self.playback_device:
            aplay_cmd.extend(["-D", self.playback_device])

        with self.suppress_listening():
            try:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(self.tts_api_url, json=payload)
                    resp.raise_for_status()
                    wav_bytes = resp.content

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(wav_bytes)
                    tmp_path = Path(tmp.name)

                try:
                    proc = subprocess.run([*aplay_cmd, str(tmp_path)], check=False, capture_output=True, text=True)
                    if proc.returncode != 0:
                        logger.warning(
                            "aplay failed (code=%s) on %s: %s",
                            proc.returncode,
                            self.playback_device or "default",
                            (proc.stderr or "").strip(),
                        )
                finally:
                    tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Local TTS playback failed (%s); message was: %s", exc, message)
