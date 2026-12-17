# Mr. S More — Marshmallow Butler ☕🤖

A tabletop robotics project powered by an **Arduino VENTUNO Q** and a **LeRobot SO-101** arm. Ask **Mr. S More** out loud for a marshmallow, sugar cube, or small desk toy/object (Lego, die, duck, etc.), and he filters out room small talk, spots the item and cup, cracks an instant kid-friendly joke from `data/kid_jokes.csv` in a British butler voice while planning and picking it up, and drops it cleanly over the rim.

[![Watch a video](https://img.youtube.com/vi/1OIz3m-Z878/default.jpg)](https://youtube.com/shorts/1OIz3m-Z878)

---

## How the Stack Flows

```mermaid
flowchart LR
    M["reSpeaker Mic"] --> W["Whisper ASR\n(Edge NPU)"]
    W --> F{"Small-Talk Filter\n& Fast Path"}
    F -- "Room chatter" --> I["Stay Silent"]
    F -- "Address Mr. S More\nor Ask / Request Item" --> G["Gemma 4 E2B & CSV Jokes\n(Edge NPU / Instant Bank)"]
    F -- "'More marshmallow'\nfast path" --> O["Robot Orchestrator"]
    G -- "Chat / Q&A / Joke" --> K["Kokoro TTS\n(British Butler)"]
    G -- "Valid Pick" --> O
    O -- "Ack + Item Joke" --> K --> S["USB Speaker"]
    O -- "Overhead Photo" --> H["Gemini 4 Hydrogen\n(Cloud Vision + Plan)"]
    H -- "3D Coordinates\n& Width / Height" --> A["SO-101 IK & Arm\n(Tactile Grip)"]
```

- **Local Edge Voice:** Whisper ASR + Gemma 4 E2B + Kokoro TTS run locally on the VENTUNO Q, while direct and item jokes are served instantaneously from `data/kid_jokes.csv` (item jokes play concurrently right after `"Right away!"` while Gemini plans).
- **Cloud Spatial Brain:** **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) is called only on demand when planning picks or measuring the cup/bowl.
- **Unified Tabletop Picking:** Handles marshmallows, sugar cubes, and small lightweight tabletop objects/toys out of the box—both directly on the mat and inside a supply bowl—with no mode switch needed.

---

## Quick Start

- **[CALIBRATION.md](CALIBRATION.md):** Step-by-step zero-to-production calibration checklist (servo wrap audit, `measure_base_height.py`, 6-marker mat, `--xyz` micro-jog, and `-90°`/`-20°` wrist servo)
- **[CAMERASETUP.md](CAMERASETUP.md):** Practical overhead/wrist camera placement, `15°` tilt height/FOV guidelines, lighting, and `by-id` pinning

```bash
cp .env.example .env   # Add GEMINI_API_KEY and verify pinned by-id / ALSA CARD= devices
docker compose build robot-controller
docker compose up -d llamacpp-models-runner
docker compose up -d audio-analytics-runner
docker compose up -d kokoro-tts
docker compose run --rm --service-ports robot-tools python3 -m src.main --mode voice
```

- Use `--mode cli` for typed commands (or `--stdin` in voice mode to pipe transcripts).
- **Live Web Monitor (`http://<robot-host>:8080`, e.g. `http://ventuno-1-rcpeters:8080`):** Opened automatically alongside `src.main` (enabled when running with `--service-ports`) showing a 3-line butler hearing/speech log, live overhead & wrist webcam feeds with toggleable plan/HUD overlays, a text command box (with quick-tap presets and `Mic` & `Speaker` mute toggles in voice mode), auto-refreshing debug images from `data/`, automatic page reload after server restarts, and a toggleable **Winter-Holiday Mode** (festive evergreen/gold frame, snowy bottom drift, and falling snowflakes). Use `--web-monitor-port` to change the port, `--no-web-monitor` to disable, or `python3 -m src.web_monitor` to run standalone.

---

## Deep Docs & Guides

- **[PICKUPOVERVIEW.md](PICKUPOVERVIEW.md):** End-to-end walkthrough of mat and tall supply-bowl pick-and-drop (overhead planning, ArUco auto-recalibration, 3D cup/bowl fencing, wrist centering/hold checks, and cup release)
- **[VOICEFLOW.md](VOICEFLOW.md):** User prompt routing, wake-name variations, fast-path/CSV joke triggers, and complete butler reply reference
- **[PLAN.md](PLAN.md):** Detailed system architecture, full container/hardware flowchart, two-angle `-90°` / `-20°` IK flow, schemas, and phased setup
- **[UTILITIES.md](UTILITIES.md):** Servo/arm calibration, `--pid` EEPROM tuning, `--xyz` micro-jog, gripper tactile tuning, ArUco mat alignment, and device pinning
- **[config/hardware.yaml](config/hardware.yaml):** Link geometry, home pose, gripper profiles, and voice/ALSA settings
- **[requirements.txt](requirements.txt):** Python runtime and test dependencies
