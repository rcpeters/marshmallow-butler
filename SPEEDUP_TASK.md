# Speedup Task List — Time to First Pick (`SO-101` / `Mr. S More`)

Previous execution speedups (`#1–#6` + continuous `50 Hz` vertical streaming) cut steady-state picking roughly in half: in the run below, all **5/5 bowl drops** finished in **`38.6 s`** (`~6.3–7.4 s` per drop once moving). The remaining bottleneck is **getting to the first pick**: **`24.5 s`** from transcript (`18:44:30.15`) to `APPROACH_CLEAR` (`18:44:54.66`), plus up to **`10 s`** waiting on the ASR flush timer and **`11.3 s`** at startup.

## Baseline Voice Benchmark (`2026-12-06 18:43:58 -> 18:45:42`)

Request: `"Bye Marshmallows please."` (5/5 bowl drops succeeded; cold cache for cup & bowl inspection).

| Phase | Timestamps | Duration | What Happened |
|---|---|---:|---|
| **Startup** | `18:43:58.7 -> 18:44:10.1` | **11.3 s** | Arm home + lens check (`4.4 s`), Kokoro+Gemma warmup (`0.2 s`), blocking greeting TTS (`2.4 s`), ASR `/transcriptions/create` (`4.4 s`) |
| **ASR flush wait** | `18:44:10.1 -> 18:44:30.2` | **0–10 s** | `WhisperASRClient._flush_loop` polls `/transcriptions/flush` every **`10.0 s`**; transcript emitted right after `18:44:30.15` flush |
| **Gemma gatekeeper** | `18:44:30.2 -> 18:44:31.8` | **1.7 s** | Plural/misheard phrase `"Bye Marshmallows please."` missed `fast_match_transcript()` -> called local Gemma |
| **Pre-speak + Gemini `plan_task`** | `18:44:31.8 -> 18:44:42.6` | **10.8 s** | `"Certainly!"` (`0.9 s` TTS) already overlapped `plan_task`; Gemini (`low` thinking, `800px`, 8 actions) took `~10.7 s` |
| **Blocking inspect TTS** | `18:44:42.6 -> 18:44:48.1` | **5.4 s** | Synchronous `_speak("One moment, I'm measuring the cup and bowl.")` blocked the arm (`2.5 s` Kokoro synth + `2.9 s` playback & mute pad) |
| **Cup & bowl side inspect** | `18:44:48.1 -> 18:44:54.4` | **6.3 s** | `CUP_INSPECT` (`1.2 s`) + `BOWL_INSPECT` + `move_home()` overlapped with parallel `measure_cup` (`4.6 s`) + `measure_bowl` (`5.1 s`) |
| **Action 1 approach + nudge** | `18:44:54.4 -> 18:44:58.4` | **4.0 s** | IK sort/solve (`0.2 s`) + `APPROACH_CLEAR` (`1.0 s`) + `PRE_GRASP` (`1.4 s`) + 2 `-90°` bowl wrist nudges (`1.4 s`) |
| **Drops 1–5 (execution)** | `18:44:54.7 -> 18:45:33.3` | **38.6 s** | 5/5 bowl picks & drops succeeded cleanly (`~6.3–7.4 s` per drop after Pick 1) |

### Key Totals
- **Startup -> Ready to listen:** **`11.3 s`**
- **Transcript -> First arm motion (`CUP_INSPECT`):** **`17.9 s`**
- **Transcript -> First descent (`DESCEND_STEP_1`):** **`28.3 s`**

---

## ASR & Speech Concurrency Findings

1. **Is ASR blocking?**
   - **During planning/execution: No.** `WhisperASRClient` runs in a background thread (`WhisperASRRunner`), so `18:44:40` / `18:44:50` / `18:45:00` / `18:45:10` / `18:45:20` / `18:45:30` `/flush` ticks do **not** stall planning or servo motion.
   - **Before the task starts: Yes, effectively `0–10 s` per utterance.** In [audio_pipeline.py](src/voice/audio_pipeline.py), `_flush_loop()` sleeps a fixed `await asyncio.sleep(10.0)` regardless of when you actually finished speaking. That is why `"Bye Marshmallows please."` only came out right after the `18:44:30.15` 10-second flush tick.
2. **Can he talk while starting the task?**
   - **Already supported in two places, missed in three others:**
     - **Already parallel:** `"Certainly!"` (`PreSpeakAck` in [main.py](src/main.py)) already speaks in a background thread while `capture_overhead()` + `plan_task()` run, and item jokes (`ItemJoke`) speak in a background thread while `PRE_GRASP` runs.
     - **Still blocking synchronously (easy wins):**
       1. `"One moment, I'm measuring the cup and bowl."` in `_maybe_measure_cup_and_bowl()` ([main.py](src/main.py)) blocks the arm completely for **`5.4 s`** before `CUP_INSPECT` even starts (`18:44:42.6 -> 18:44:48.1`).
       2. Startup `"At your service. Mr. S More here, ready to help."` in `run_voice_loop()` blocks **`2.4 s`** before `WhisperASRClient` even starts `/transcriptions/create` (`4.4 s`).
       3. `_MAX_MARSHMALLOWS_REPLY` (`"Sorry, the maximum is 5..."`) blocks before `_execute_plan` begins.

---

## Ranked Speedup Tasks (Focus: Time to First Pick)

- [ ] **#1 — Replace the fixed `10 s` ASR `/flush` timer with local VAD-triggered flush** *(est. `3–9 s` saved per spoken request)*
  - **Where:** `WhisperASRClient._run_session` ([src/voice/audio_pipeline.py](src/voice/audio_pipeline.py))
  - **Change:** Track short-term RMS energy in `_mic_reader`; once unmuted speech is detected and followed by `~0.6–0.8 s` of silence, trigger `_flush_session(session_id)` immediately (and skip periodic flushes while muted).

- [ ] **#2 — Speak `"One moment, I'm measuring..."` asynchronously during inspection** *(est. `~5.4 s` saved on cold-cache first request)*
  - **Where:** `DrinkAssistantOrchestrator._maybe_measure_cup_and_bowl` ([src/main.py](src/main.py))
  - **Change:** Speak the measurement notice in a daemon thread under `gatekeeper.suppress_listening()` while `CUP_INSPECT` and `BOWL_INSPECT` execute concurrently, joining before wrist/drop execution (same pattern as `PreSpeakAck`).

- [ ] **#3 — Speed up Gemini `plan_task`, `measure_cup`, and `measure_bowl`** *(est. `~4–6 s` saved)*
  - **Where:** `brain` section ([config/hardware.yaml](config/hardware.yaml)) and `GeminiHydrogenBrain` ([src/brain/gemini_hydrogen.py](src/brain/gemini_hydrogen.py))
  - **Change:** Test `brain.thinking_level: "minimal"`, lower `plan_image_max_width` (`800 -> 640`), trim `marshmallow_backup_candidates` (`3 -> 2` for fewer output tokens), and use `minimal` thinking for `measure_cup` / `measure_bowl`.

- [ ] **#4 — Expand `fast_match_transcript()` for plural/counted marshmallow phrases** *(est. `~1.7 s` saved)*
  - **Where:** `fast_match_transcript` ([src/voice/prompts.py](src/voice/prompts.py))
  - **Change:** Instantly match common plural/counted marshmallow triggers (and Whisper mishears like `"bye marshmallows please"` -> `"put 5 marshmallows in the cup"`) in Python (`0 ms`) instead of calling Gemma (`1.7 s`).

- [ ] **#5 — Overlap startup greeting + ASR init & optional idle cup/bowl pre-scan** *(est. `~4–6 s` faster ready-to-listen, or `~6.3 s` saved on first request)*
  - **Where:** `run_voice_loop` & `DrinkAssistantOrchestrator` ([src/main.py](src/main.py))
  - **Change:** Open the Whisper ASR session concurrently while Kokoro/Gemma warm up and speak the startup greeting; optionally pre-measure any visible cup/bowl during idle startup so the first voice command hits a warm cache (`0 s` inspection).

- [ ] **#6 — Skip `move_home()` at the end of `BOWL_INSPECT` when proceeding straight to Action 1** *(est. `~1.5–2.0 s` saved when side measures return fast)*
  - **Where:** `_maybe_measure_cup_and_bowl` / `_execute_plan` ([src/main.py](src/main.py))
  - **Change:** Wait briefly at `BOWL_INSPECT` (or transit straight from `BOWL_INSPECT` to `PRE_GRASP` once measurements finish) instead of folding all the way home (`1.8 s`) and unfolding back out to the bowl (`1.0 s`).

- [ ] **#7 — Skip `-90°` wrist XY centering nudge on bowl picks** *(est. `~1.4–2.0 s` saved on Attempt 1)*
  - **Where:** `DrinkAssistantOrchestrator._execute_action_with_wrist` ([src/main.py](src/main.py))
  - **Change:** Bowl drops #2–#5 (`-80..-85°`) succeeded 4/4 without wrist nudging. Skip `run_nudge` when `t.is_bowl_pick` is `True` (keeping `POCKET_CHECK` intact) so Attempt 1 goes straight to `DESCEND`.
