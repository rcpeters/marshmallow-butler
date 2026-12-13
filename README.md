# Mr. S More — Marshmallow Butler ☕🤖

A tabletop robotics project powered by an **Arduino VENTUNO Q** and a **LeRobot SO-101** arm. Ask **Mr. S More** out loud for a marshmallow (or switch to **Toy Mode** for small desk toys), and he filters out room small talk, spots the item and cup, cracks an item-specific joke in a British butler voice while picking it up, drops it cleanly over the rim, and checks his work.

[![Watch a video](https://img.youtube.com/vi/PHbg4TAIscQ/default.jpg)](https://youtu.be/PHbg4TAIscQ)

---

## How the Stack Flows

```mermaid
flowchart LR
    M["reSpeaker Mic"] --> W["Whisper ASR\n(Edge NPU)"]
    W --> F{"Small-Talk Filter\n& Fast Path"}
    F -- "Room chatter" --> I["Stay Silent"]
    F -- "Address Mr. S More\nor Ask / Mode Switch" --> G["Gemma 4 E2B\n(Edge NPU)"]
    F -- "'More marshmallow'\nor 'toy mode'" --> O["Robot Orchestrator"]
    G -- "Chat / Joke" --> K["Kokoro TTS\n(British Butler)"]
    G -- "Valid Pick" --> O
    O -- "Ack + Item Joke" --> K --> S["USB Speaker"]
    O -- "Overhead Photo" --> H["Gemini 4 Hydrogen\n(Cloud Vision + Plan)"]
    H -- "3D Coordinates\n& Width / Height" --> A["SO-101 IK & Arm\n(Tactile Grip)"]
```

- **Local Edge Voice:** Whisper ASR + Gemma 4 E2B + Kokoro TTS run locally on the VENTUNO Q.
- **Cloud Spatial Brain:** **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) is called only on demand when picking or verifying.
- **Cocoa vs. Toy Mode:** Food treats only by default; say *"switch to toy mode"* (or pass `--toy-mode`) for plushies, Legos, and small tabletop items.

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

- Use `--toy-mode` to start in Toy Mode or `--mode cli` for typed commands.
- **Live Web Monitor (`http://<robot-host>:8080`, e.g. `http://ventuno-1-rcpeters:8080`):** Opened automatically alongside `src.main` (enabled when running with `--service-ports`) showing a 6-line butler hearing/speech log, live overhead & wrist webcam feeds with toggleable plan/HUD overlays, and auto-refreshing debug images from `data/` (use `--web-monitor-port` to change the port, `--no-web-monitor` to disable, or `python3 -m src.web_monitor` to run standalone).

---

## Deep Docs & Guides

- **[PICKUPOVERVIEW.md](PICKUPOVERVIEW.md):** Brief 5-stage walkthrough of a marshmallow pick-and-drop (overhead planning, 3D mapping, cup fencing, wrist centering, and cup release)
- **[PLAN.md](PLAN.md):** Detailed system architecture, full container/hardware flowchart, two-angle `-90°` / `-20°` IK flow, schemas, and phased setup
- **[UTILITIES.md](UTILITIES.md):** Servo/arm calibration, `--pid` EEPROM tuning, `--xyz` micro-jog, gripper tactile tuning, ArUco mat alignment, and device pinning
- **[config/hardware.yaml](config/hardware.yaml):** Link geometry, home pose, gripper profiles, and voice/ALSA settings
- **[requirements.txt](requirements.txt):** Python runtime and test dependencies
