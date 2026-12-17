# SO-101 + Arduino VENTUNO Q + Gemini Robotics — Project Plan & Setup Guide

> **Status:** Milestone 1 Implemented & Verified on Hardware — **Mr. S More** (Unified Treat & Tabletop Toy Butler + Live Web Monitor)  
> **Primary Goal:** Let people ask **Mr. S More** out loud for a **marshmallow**, **sugar cube**, or small tabletop object (mat or tall supply bowl) and have the **SO-101** pick it up, crack an instant kid-friendly joke while planning, and drop it cleanly into a **cup — with zero training**.  
> **Hardware:** Arduino VENTUNO Q + SO-101 Follower (+ optional Leader) Arm + 2× USB Webcams + `reSpeaker XVF3800` Mic + USB Speaker  
> **AI Stack:** **Local Edge Voice Front-End** (`docker-compose.yml` running NPU-optimized Whisper ASR `audio-analytics:1.0.5`, **Gemma 4 E2B** `llamacpp-npu-runner:0.13.2`, & Kokoro TTS `bm_george`) -> **Milestone 1 Cloud Spatial Brain** (**Gemini 4 Hydrogen**, `gemini-4-hydrogen`, + SO-101 IK) | **Milestone 2 (Optional Hybrid Upgrade):** Local LeRobot VLA on the VENTUNO Q's 40-TOPS Hexagon NPU.

---

## 1. Milestone 1 — Zero-Shot Sugar Cube & Marshmallow Assistant

### User Experience Flow (Local Voice Front-End + Cloud Spatial Brain)
1. **Startup, Lens Check & Always-On Listening (Edge Containers):** On startup, `llamacpp-models-runner` (`gemma-4-E2B_q4_0-it`), `kokoro-tts` (`bm_george`, `en-gb`), and `WebMonitorServer` (`:8080`) start cleanly, overhead/wrist lens-cover checks verify clear lenses (with `max_dark_std: 6.5` + wrist V4L2 `exposure_dynamic_framerate: 1` low-light auto-exposure, plus automatic overhead ArUco homography refresh via `aruco.auto_recalibrate: true`), and `startup_premeasure: true` overlaps Whisper ASR initialization (`audio-analytics-runner`, `whisper-small-quantized` on `plughw:CARD=Array,DEV=0`) with silent cup/bowl side measurement before **Mr. S More** greets the room.
2. **Deterministic Gate + Local Gemma + CSV Jokes:**
   - Background small talk is ignored (`reply=""`) unless the speaker addresses **Mr. S More** (or ASR variants like `"Mr. S'more"`, `"Mr. S'mores"`, `"Mr. More"`) or asks for an item.
   - Explicit marshmallow phrases (*"More marshmallow"*, *"Mr S More marshmallow"*) match via a `<1 ms` fast path; direct voice joke requests (*"Mr. S More, tell me a joke"*) serve instantaneously from `data/kid_jokes.csv`; natural sentences, greetings, and Q&A route to local **Gemma 4 E2B**.
   - On dispatch, a concise confirmation (*"Right away!"*) followed immediately by a kid-friendly item joke from `data/kid_jokes.csv` plays via **Kokoro TTS** (`plughw:CARD=Device,DEV=0`) **concurrently** while `plan_task` runs. *(Mic intake stays muted with re-entrant reference counting while TTS speaks and servos move.)*
3. **Visual Reasoning & Planning (Cloud):** The **overhead webcam** captures the workspace (checking `detect_lens_cover` and refreshing ArUco homography via `refresh_calibration_from_frame`) and sends the image + request to **Gemini 4 Hydrogen** (`gemini-4-hydrogen`, via `google-genai`):
   - Plans unified tabletop picks across treats (`marshmallow`, `sugar_cube`) and small desk objects (`rigid_object`), preferring loose mat treats first and using a visible supply bowl (`bowl_box`, `bowl_rim_height_mm`, `item_center_z_mm`) when requested or when mat treats are absent. Speaks aloud if the cup or item isn't visible or is too wide/out of reach.
   - Returns structured JSON (`PlanResponse`): `item_type` (`sugar_cube`, `marshmallow`, `rigid_object`), `pick_point`, `pick_box`, `grasp_p1`/`grasp_p2`, `estimated_height_mm`, `cup_point`, `cup_box` (cup + handle footprint), and `cup_height_mm` (plus bowl fields when present). Prompts prefer items clear of cup/bowl walls (`>= ~10 cm` from rim) and ignore items crossed out with a red `X`.
4. **Motion, 3D Cup/Bowl Fencing, Wrist Vision & Tactile Grip (Edge):**
   - Using **6-marker (`ID 1–6`, `4+` occlusion-tolerant) lens-undistorted (`lens_k1`) ArUco homography** + dynamic height parallax, the VENTUNO Q solves **two-angle (`-90°` primary / `-20°` outer fallback) trajectories** for mat picking (keeping reachable `-90°` and `-20°` picks together in Tier 0 during candidate sorting, plus steep `-85°..-55°` rescue for bowls and `-85°..-35°` rescue for tall close-in mugs). Both `-90°` and `-20°` mat picks apply `fixed_jaw_clearance_m` (`+Y_grip`), outer `-20°` picks add `grip_pocket_inset_m` (`+R`) + `pick_z_offset_m` (`+8 mm`), non-marshmallows (`rigid_object`, `sugar_cube`) add `item_pick_radial_offset_m` (`+3 mm` `+R`), and all picks descend/lift along pure **`±Z` `10 mm` (`z_step_m: 0.010`) continuous S-curve Cartesian steps**.
   - **3D Cup & Bowl Fencing (`src/skills/cup_fence.py`):** Before any servo moves, every cosine-interpolated transition (`HOME -> pick -> cup`, direct drop-to-next-pick sweeps, final `RETURN_HOME`, and runtime wrist-servo nudges) is sampled against both the cup cylinder (`cup_margin_xy_m: 12 mm`, `cup_margin_z_m: 15 mm`) and any visible supply bowl (solid keep-out obstacle on mat picks; tight `bowl_margin_xy_m: 2 mm` / `wall_thickness_m: 4 mm` hollow-mouth rim fence on bowl picks). `SO101Kinematics.solve_link_geometry` checks `upper_arm`, `forearm`, and `gripper` capsules plus the dorsal `wrist_camera` sphere (`along=0.045 m, up=0.035 m, r=0.032 m`), injecting `CUP_DETOUR_*` / `HOME_DETOUR_*` detours or crossing out fenced/unreachable items (`X:FENCE` / `X:REACH`, `data/last_plan_debug.png`) to re-query Gemini (up to `max_alternate_picks: 2`).
   - At `PRE_GRASP`, **marshmallows** (`nudge_item_types: ["marshmallow"]`) run up to 2 fence-guarded bright-mode wrist-camera centering nudges (both `-90°` and `-20°` via `pitched_20.enabled: true`), followed at `LIFT_CLEAR` (or clear-mat `POCKET_CHECK` for bowl picks) by `wrist_only` closed-jaw pocket verification (`recheck_after_lift: false`). **Non-marshmallows** skip wrist centering and closed-pocket aborts (`non_marshmallow_grip_check_logic: "none"`).
   - **One-Time Side Measurement (`CUP_INSPECT` / `BOWL_INSPECT`):** When a cup or bowl is uncached (or moved `> 4.5 cm` / visually swapped), silent wrist-camera side measurement caches exact `cup_height_mm`/`cup_diameter_mm` and `bowl_rim_height_mm`/`bowl_diameter_mm` (pipelining `measure_cup` behind Action 1 when possible).
   - **Gripper Control:** Hard items (`rigid_object`, `sugar_cube`) and soft items/marshmallows (`toy_soft_profile`) use STS3215 load/current/stall tactile contact sensing during `GRASP`.
5. **Verification, Web Monitor & Spoken Wrap-Up:** Post-drop overhead verification defaults off (`brain.verify_drops: false`; enable in YAML or omit `--no-verify`), multi-pick batches reuse misses/backups with `max_consecutive_fails: 3` overhead recapture + one-time shortfall replanning, and completed requests sign off with *"Will there be anything else, sir or madam?"*. All camera feeds, live plan/HUD overlays, 3-line transcript logs, and `data/` debug images stream to the `:8080` Web Monitor (with auto-reload on restarts and toggleable Winter-Holiday mode).

### Physical & Workspace Design Tips (Important for Sugar Cubes & Marshmallows!)
- **Workspace Reach Sweet Spot:** Keep the sugar cubes, marshmallows, and cup zone within a **15–28 cm radius** directly in front of the SO-101 Follower base (SO-101 max reach is ~500 mm; staying well inside ~300 mm keeps 6-DOF IK smooth and well within joint/torque limits).
- **Flat Tray / Dark-Green Radial Mat vs. Deep Bowl:** For zero-shot IK, place sugar cubes and marshmallows in a **single layer on the printed `90` / `90/20` / `20` (`#162619` / `#1d2d1f` / `#233224`) `10 cm × 30°` workspace mat** (`data/WORKSPACE_PRINT.pdf`, with `#462020` `< 12 cm`, `> 42 cm`, and `-X` margins) so white treats have crisp contrast for both **Gemini 4 Hydrogen** and local OpenCV wrist vision. Deep, crowded bowls are much harder for pure IK (and a great reason to add a Milestone 2 VLA policy later).
- **Gripper Size, Compliance & Torque Tuning:**
  - Standard SO-101 parallel grippers open up to ~84 mm (plenty for 12–18 mm sugar cubes and 15–35 mm marshmallows). If your kit has angled lever jaws rather than parallel fingers, **mini marshmallows (~15 mm)** or a 3D-printed **compliant TPU/parallel finger mod** are far less likely to pop out on squeeze.
  - Add thin **food-safe silicone grip pads / sleeves** (or rubber fingertip tape) to PLA gripper jaws so sugar cubes don't slip and marshmallows don't stick or tear.
  - Use **item-specific grip profiles** via Feetech STS3215 goal position + torque limits:
    - `sugar_cube` (~12–18 mm, rigid): narrower close target, moderate torque limit.
    - `marshmallow` (~15–35 mm, soft): wider close target, low torque limit so it doesn't squish.
  - *(Hygiene & hot-drink note: if people drink from the cup, use washable food-grade silicone finger covers or wrapped items, and set the drop height **above** any liquid line so the gripper never touches coffee/cocoa.)*
- **Cup Rim Clearance & 3D Cup Fencing (`cup_box`, `cup_height_mm`, `workspace.cup_fencing`):** Gemini estimates `cup_height_mm` and `cup_box` per request (falling back to `workspace.cup_rim_z_m` and `default_cup_radius_m`), releasing **`14 mm`** (`cup_drop_clearance_m: 0.014`) above the rim after transiting **`>= 35 mm`** (`cup_transit_clearance_m: 0.035`) above it. Meanwhile, `src/skills/cup_fence.py` validates sampled cosine splines for all arm links and the dorsal wrist-camera sphere, inserting pan/lift detours (`CUP_DETOUR_*` / `HOME_DETOUR_*`) and switching to another clear treat via red-`X` replanning when an item sits too close to the mug.
- **2D-to-3D Without a Depth Camera (Parallax Correction):**
  - Print the **6-marker ArUco mat** (`data/WORKSPACE_PRINT.pdf`, `DICT_4X4_50` IDs `1–6`, `4+` visible occlusion-tolerant fit) aligned to `(0, 0)` at Motor 1 pan horn.
  - Mount the **overhead webcam high and roughly centered** (~55–75 cm above the mat) aimed down/~15° forward across the `+X` zones.
  - Compute planar homography `H` (`pixel -> table (x, y)` at `z = 0`). For elevated points (item pick height `z_item` and cup opening `z_cup`), apply simple pinhole parallax scaling using the camera's height `Z_cam` and optical center `(X_cam, Y_cam)` so tall cups still map accurately to their true opening center.

---

## 2. Model Landscape: Gemini 4 Hydrogen vs. Gemini Robotics-ER 2 vs. Gemini Robotics 2.5

| Model | Type | Role in This Project | Availability |
| :--- | :--- | :--- | :--- |
| **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) | Fast Agentic & Spatial Reasoning Model | **Milestone 1 Core Brain (Recommended):** Incorporates and outperforms Gemini Robotics-ER 2 on spatial reasoning (ERQA, multi-view correspondence, 3D trajectory reasoning) at higher speed and lower cost. Drives robot bring-up, planning, visual feedback, and direct control loops. | **Public** via Gemini API / Interactions API (`google-genai`) & Google Antigravity. |
| **Gemini Robotics-ER 2** (`gemini-robotics-er-2-preview`) | Earlier Embodied Reasoning (**VLM**) | Predecessor spatial reasoning model—largely superseded by **Gemini 4 Hydrogen** for general robotics workflows. | **Public Developer Preview** via Gemini API. |
| **LeRobot Local Policy** (**ACT** / **SmolVLA**) | Edge **VLA** / Imitation Policy | **Milestone 2 Optional Upgrade:** If you later want learned dexterous skills (e.g., scooping from a deep jar or crowded bowl), record demos with your **Leader + Follower** pair and run locally on the VENTUNO Q's **40-TOPS Hexagon NPU** via ONNX/QNN. | **Open-source** (`huggingface/lerobot`), offline edge inference. |
| **Gemini Robotics 2.5** | Foundation **VLA** | End-to-end low-level VLA motor controller. Drop-in replacement for the skill executor if partner/trusted-tester API access opens up. | **Restricted** (enterprise hardware partners / waitlist; no public API yet). |

> **Workflow Accelerator & Access Note:** Google's **Antigravity Robotics Plugin** (`antigravity-plugins-official/plugin/robotics`, available to Google AI Pro / Ultra subscribers) pairs directly with `gemini-4-hydrogen` to streamline SO-101 bring-up, 3D perception, collision-free motion planning, visual servoing, and MuJoCo sim2real testing before deploying the runtime to the Arduino VENTUNO Q. Standalone Python scripts on the VENTUNO Q only need `google-genai` + a Gemini API key.
>
> **Important Modality & Latency Note for `gemini-4-hydrogen`:**
> - **Voice & Audio Flow:** `gemini-4-hydrogen` accepts audio/images/text in standard turns (no Live API / native audio output). Because our local Docker Compose voice containers (reusing App Lab's Whisper `asr`, local Gemma `llm`, and Kokoro/Piper `tts` images/models) handle speech locally on the VENTUNO Q, `gemini-4-hydrogen` receives clean parsed text + camera frames and stays focused purely on vision + spatial planning.
> - **Thinking Latency:** `gemini-4-hydrogen` supports `thinking_level` (`low`, `medium`, `high` [default], `xhigh`). Use `low` or `medium` for snappy pick-and-drop & verification turns so people aren't left waiting on extra reasoning tokens.
> - **On-Demand API Lifecycle (Zero Idle Streaming):** We do **not** stream video frames continuously to the cloud. While idle, zero API calls are made (only the local Whisper/Gemma stack listens). Each confirmed request triggers only **2–3 discrete single-frame turns**: (1) Plan & Locate from one stationary overhead snapshot, (optional) wrist fine-centering snapshot, and (2) Post-Drop Visual Verification after the arm clears the view.

---

## 3. System Architecture

```mermaid
flowchart TB
    USER["Person at Table\n'Mr. S More, marshmallow please'"]

    subgraph Cloud["Cloud Spatial Brain (On-Demand Gemini API)"]
        H4["Gemini 4 Hydrogen\n(Scene Check, pick_box / grasp_p1-p2,\nHeight Est. & Post-Drop Verify)"]
    end

    subgraph VQ["Arduino VENTUNO Q (Docker Compose — ventuno-net)"]
        subgraph VOICE["Local Edge Voice Containers"]
            ASR["audio-analytics-runner :8085\n(Whisper small quantized via WS /stream)"]
            GEMMA["llamacpp-models-runner :9999\n(Gemma 4 E2B Q4_0 on Hexagon NPU)"]
            TTS["kokoro-tts :9100\n(bm_george en-gb WAV /speak)"]
        end

        subgraph CTRL["robot-controller / robot-tools (Python 3.12 ARM64)"]
            MIC["AlsaMicCapture\n(arecord 16kHz S16_LE)"]
            GATE["VoiceGatekeeper\n(Small-Talk Filter, Fast Path,\nCSV Jokes & Re-Entrant Mute)"]
            JOKES["data/kid_jokes.csv\n(Instant Kid Joke Bank)"]
            ORCH["DrinkAssistantOrchestrator\n(Pre-Measure, Concurrent Joke,\nFenced Pick/Drop & Recovery)"]
            IK["Calibration & IK Planner\n(Auto ArUco Homography, Parallax,\nBowl/Cup Fences & -90/-20 Offsets)"]
            ARM["SafeSO101Arm + FeetechBus\n(Joint Clamps + STS3215\nLoad/Stall Contact & Idle Torque Off)"]
            CAM["DualCameraRig\n(OpenCV V4L2 MJPG + Low-Light Ctrl)"]
            WEB["WebMonitorServer :8080\n(MJPEG Streams, Overlays,\n3-Line Log & Holiday Mode)"]
        end
    end

    subgraph HW["Physical Hardware (Persistent by-id & ALSA CARD= Paths)"]
        RESPEAKER["reSpeaker XVF3800 Mic\n(plughw:CARD=Array,DEV=0)"]
        SPK["USB Speaker\n(plughw:CARD=Device,DEV=0)"]
        CAM1["Overhead Webcam\n(1280x720 MJPG)"]
        CAM2["Wrist Webcam\n(640x480 MJPG)"]
        FOLLOWER["SO-101 Follower Arm\n(1 Mbps USB-TTL /dev/serial/by-id)"]
    end

    USER --> RESPEAKER --> MIC
    MIC --> ASR
    ASR -- "transcript.text.done" --> GATE
    GATE -- "small talk ignored" --> SILENT["Silent (0 ms LLM)"]
    GATE -- "chat / Q&A" --> GEMMA --> TTS
    JOKES --> GATE
    JOKES --> ORCH
    GATE -- "direct joke" --> TTS
    GATE -- "fast path or Gemma dispatch" --> ORCH
    ORCH -- "pre-speak + item joke" --> TTS --> SPK --> USER
    CAM1 & CAM2 --> CAM --> ORCH
    CAM --> WEB
    ORCH -- "plan/HUD + transcripts" --> WEB
    ORCH <-- "google-genai HTTPS" --> H4
    ORCH --> IK --> ARM
    ARM <-- "1 Mbps STS3215 bus" --> FOLLOWER
```

### Runtime Deployment Topology (100% Standalone on VENTUNO Q — No PC Needed)
- **Dev Time vs. Runtime:** **Antigravity IDE + Robotics plugin + MuJoCo** run on your **computer** while developing and simulating. Once deployed, the **VENTUNO Q runs completely standalone** (making live HTTPS API calls to `gemini-4-hydrogen` over Wi-Fi/2.5GbE using `google-genai`—no laptop or MuJoCo needed on the board).
- **Standard Docker Compose + App Lab Optimized Models (Single Environment):**
  - **Minimal Host OS Footprint:** Keep the VENTUNO Q's Ubuntu 24.04 host clean (only `udev` rules, `v4l-utils`, Docker Engine/Compose, and `arduino-router`). All Python dependencies (`lerobot[feetech]`, `google-genai`, `opencv-contrib-python`, IK) live inside the **`robot-controller` Docker image**—so Phase 2 calibration, Phase 3 camera checks, and Phase 4 runtime all use the exact same environment.
  - **Persistent State via Bind Mounts:** Mount `./config` and `./.cache/lerobot:/root/.cache/huggingface/lerobot` into `robot-controller` so motor calibration and ArUco mat calibration saved during Phases 2–3 persist automatically for Phase 4.
  - **Seed Once via App Lab:** Run the official App Lab *"Local AI Voice Assistant"* once on the VENTUNO Q. This pulls the pre-built `aarch64` `ghcr.io/arduino/app-bricks/...` images, downloads the NPU-quantized Whisper/Gemma/TTS models, and writes App Lab's generated compose file (typically under `.cache/app-compose.yaml`) containing the exact Qualcomm **FastRPC** devices (e.g., `/dev/fastrpc-cdsp`), DSP/firmware mounts (`/usr/lib/dsp`, `/lib/firmware`), and `ADSP_LIBRARY_PATH` environment variables.
  - **Own `docker-compose.yml` for Everything:** Copy those pre-wired voice/NPU services into this repo's `docker-compose.yml` and pair them with `robot-controller` (`devices:` passing `/dev/video*` and the SO-101 serial ports directly—no App Lab container serial workaround or host `arm_server.py` needed!).
  - **Serial Device Caveat in Docker:** Docker's `devices:` resolves device major/minor numbers at container start—avoid mapping unstable symlinks if unplugging/replugging, or pass `/dev/ttyACM*` explicitly for locked-down runs (use temporary privileged/host-`/dev` mode only during interactive `lerobot-find-port` cable-swap steps) and restart the controller container if a cable is replugged. Add `restart: unless-stopped` so the whole robot boots cleanly headless.

---

## 4. Hardware Inventory, Specs & Wiring Plan

### 4.1 Compute: Arduino VENTUNO Q
- **AI Brain (MPU):** Qualcomm Dragonwing™ IQ8 (QCS8275) octa-core Kryo CPU, Adreno 623 GPU, **Hexagon NPU (40 dense TOPS)**, Spectra 692 ISP, **Ubuntu 24.04 LTS** (`aarch64` / ARM64, Python 3.12.3 pre-installed).
- **Action Brain (MCU):** STMicroelectronics **STM32H5F5** (Arm Cortex-M33 @ 250 MHz, 4 MB Flash, 1.5 MB RAM) running Arduino Core on Zephyr RTOS.
- **Memory & Storage:** 16 GB LPDDR5 RAM, 64 GB eMMC onboard + M.2 M-key slot (2230 PCIe 4.0 ×4 NVMe — *data/models only, not a boot drive*).
- **Ports:** **2× USB 3.0 Type-A**, **1× USB-C** (host/device, DP Alt Mode, USB-PD), HDMI Type-A, 2.5 GbE RJ45, Wi-Fi 6 / BT 5.3, 3× MIPI-CSI, CAN-FD, Qwiic, UNO shield & 40-pin RPi HAT headers.
- **Power (Critical Gotcha):**
  > ⚠️ **Standard 5V USB ports will NOT boot the VENTUNO Q.** Its USB-PD controller (CYPD6129) requires a PD profile above 5V (9–20V, e.g., the official **65W USB-C PD supply**), or **7–24 VDC (≥ 3 A)** via the 5.5×2.1 mm barrel jack / screw terminal (the 65W kit includes a USB-C-to-barrel adapter). If you plug the USB-C port into a host PC for data/App Lab, power the board via the barrel jack or screw terminal. Peak SoM draw is ~23–25W under full AI load.

### 4.2 USB Port, Audio & Bandwidth Topology (Important!)
With **2× USB webcams + SO-101 Follower (+ optional Leader) + USB Mic & Speaker**, you have **5–6 USB peripherals** and **2× USB 3.0 Type-A ports** on the VENTUNO Q:

- **Use a Powered USB 3.0 Hub** so the VENTUNO Q's USB rails don't brown out.
- **Recommended USB layout:**
  - **VENTUNO Q Power:** Prefer the **12–24V barrel jack** (or screw terminal) so USB-C stays free.
  - **USB 3.0 Port A (Direct):** **Overhead Webcam** (high-resolution snapshot/stream isolation).
  - **USB 3.0 Port B (Powered USB 3.0 Hub):** **Wrist Webcam** + **SO-101 Follower USB-TTL** + **USB Speakerphone** (or separate USB Mic + USB Speaker; *a conference speakerphone with hardware AEC is ideal*) + **SO-101 Leader USB-TTL** (needed during calibration & Milestone 2 recording; can be unplugged during pure Milestone 1 voice demos).
- **Audio Hardware Note:** The bare VENTUNO Q has an onboard MAX98091 codec routed to the **JMISC** expansion header (not standard 3.5 mm jacks unless using an audio carrier), so **USB audio** (mic + speaker or speakerphone) is the cleanest plug-and-play choice.
- **UVC Bandwidth Tip:** Capture both webcams in **MJPEG** (`MJPG`) mode (`640×480 @ 30 FPS` live, or `1280×720` on-demand snapshot for Gemini pointing) instead of raw `YUYV`.

### 4.3 SO-101 Leader & Follower Arms
- **Follower Arm:** 6× Feetech STS3215 servos, all **1/345** gear ratio.
- **Leader Arm:** 6× Feetech STS3215 servos with mixed gear ratios (`1/191`, `1/345`, `1/191`, `1/147`, `1/147`, `1/147`).
- **Power Supply Status:** ✅ Separate, labeled power supplies on hand for **Leader** and **Follower** (always verify each label matches the arm plug before powering on; never power servos from VENTUNO Q USB).
- **Mounting:** Clamp the Follower arm rigidly to the same table/mat that holds the ArUco calibration markers so calibration never drifts.

### 4.4 Hardware Checklist
- [x] Arduino VENTUNO Q
- [x] SO-101 Leader Arm + SO-101 Follower Arm (with Feetech USB-TTL adapters & PSUs)
- [x] 2× USB Webcams (1× Overhead/Mat view, 1× Wrist view)
- [x] Powered USB Hub + USB Audio (`reSpeaker XVF3800` mic + USB speaker)
- [x] Rigid desk clamp / baseplate + printed dark-green/maroon mat (`90`/`90-20`/`20` zones + `#462020` margins) + 6 ArUco markers (`ID 1–6`)
- [x] Overhead camera stand + wrist cam mount
- [x] Compliant TPU grippers on SO-101 Follower
- [ ] Optional: Inline power switch / physical E-Stop button + M.2 2230 NVMe SSD (for Milestone 2 datasets)

---

## 5. Phased Setup & Bring-Up Runbook

### Phase 1 — Arduino VENTUNO Q Bring-Up & Container Build
1. Power the VENTUNO Q (65W USB-C PD or 7–24V barrel/terminal) and complete initial **Ubuntu 24.04** setup via **Arduino App Lab** (SBC mode with HDMI/keyboard/mouse, or PC-connected mode over USB-C while powered via barrel jack).
2. Verify system health and Docker over SSH:
   ```bash
   uname -a && lscpu && free -h && df -h
   systemctl status arduino-router
   docker --version && docker compose version
   ```
3. Add your user to `dialout`, `video`, `audio`, and `docker`, and install minimal host inspection tools (`v4l-utils`):
   ```bash
   sudo usermod -aG dialout,video,audio,docker $USER
   sudo apt-get update && sudo apt-get install -y v4l-utils
   # Log out and back in for group membership to take effect
   ```
4. Build the lean `robot-controller` ARM64 Docker image (`python:3.12-slim` + `feetech-servo-sdk` + `google-genai` + `opencv-contrib-python-headless` + NumPy IK—keeping the image ~500 MB instead of pulling 10+ GB of PyTorch/LeRobot deps for Milestone 1):
   ```bash
   cp -n .env.example .env
   docker compose build robot-controller
   ```
   *(If upgrading to Milestone 2 local VLA training/recording later, add LeRobot on top when needed.)*

---

### Phase 2 — SO-101 Motor IDs, Port Mapping & Calibration (Inside Container)
> **Tip:** Phases 2–3 use the `robot-tools` service (`profiles: ["tools"]` in `docker-compose.yml`), which mounts `/dev:/dev` with `privileged: true` so `docker compose run` works cleanly without `--privileged` or `--device` CLI flags (and without starting voice containers).

1. Identify USB serial ports (hot-plugged USB nodes appear live inside `robot-tools`):
   ```bash
   docker compose run --rm robot-tools python3 scripts/find_port.py
   ```
2. **Assign Motor IDs (Required for newly built kits):** Out-of-the-box STS3215 servos all share factory ID `1`. Unless your vendor pre-programmed them, run `scripts/setup_motors.py` inside `robot-tools` for your Follower arm (external servo PSU + USB connected, plugging servos one-by-one as prompted):
   ```bash
   docker compose run --rm robot-tools \
     python3 scripts/setup_motors.py --port /dev/ttyACM0
   ```
3. **Pin a stable port name (so `/dev/ttyACM0` doesn't turn into `ttyACM1` after a reboot):**
   - **Option A (Easiest — check built-in `/dev/serial/by-id/` first):** Run `ls -l /dev/serial/by-id/` on the VENTUNO Q host. If your Follower adapter shows a unique path there (e.g. `/dev/serial/by-id/usb-...-if00`), you can skip `udev` rules completely—just put that path in `.env` (`SO101_FOLLOWER_PORT=...`) and `docker-compose.yml` `devices:`.
   - **Option B (Custom `/dev/so101_follower` symlink via `udev`):**
     1. Inspect your adapter's IDs on the VENTUNO Q host (replace `ttyACM0` with the port from Step 1):
        ```bash
        udevadm info -q property -n /dev/ttyACM0 | grep -E "ID_VENDOR_ID|ID_MODEL_ID|ID_SERIAL_SHORT"
        ```
     2. Create `/etc/udev/rules.d/99-so101.rules` substituting your printed `ID_VENDOR_ID`, `ID_MODEL_ID`, and `ID_SERIAL_SHORT`:
        ```bash
        echo 'SUBSYSTEM=="tty", ENV{ID_VENDOR_ID}=="1a86", ENV{ID_MODEL_ID}=="55d3", ENV{ID_SERIAL_SHORT}=="YOUR_SERIAL", SYMLINK+="so101_follower", MODE="0666"' | sudo tee /etc/udev/rules.d/99-so101.rules
        ```
     3. Reload `udev` and verify the `/dev/so101_follower` symlink appears:
        ```bash
        sudo udevadm control --reload-rules && sudo udevadm trigger --subsystem-match=tty
        ls -l /dev/so101_follower
        ```
     *(In `docker-compose.yml` `devices:`, map the pinned path—e.g. `/dev/so101_follower:/dev/so101_follower`—and restart `robot-controller` if you unplug/replug the USB cable.)*
4. Calibrate the Follower arm inside `robot-tools` (saved to `./config/arm_calibration.yaml` via the mounted `./config` volume):
   ```bash
   docker compose run --rm robot-tools \
     python3 scripts/calibrate_arm.py --port /dev/so101_follower
   ```

---

### Phase 3 — Dual Webcam Setup & ArUco Mat Calibration (Inside Container)
1. List cameras & verify MJPEG modes on the host:
   ```bash
   v4l2-ctl --list-devices
   v4l2-ctl -d /dev/video0 --list-formats-ext
   ```
2. Pin stable camera paths via `/dev/v4l/by-id/` (or mapped `/dev/video*` nodes) in `config/hardware.yaml` and uncomment the verified `devices:` entries in `docker-compose.yml`.
3. Generate and print the 6-marker mat (`scripts/generate_workspace_print.py --rows 3 --update-config`, `DICT_4X4_50` IDs `1–6`), align Motor 1 pan horn on `(0, 0)`, and run calibration inside `robot-tools` (saves `config/calibration.yaml` via the mounted `./config` volume):
   ```bash
   docker compose run --rm robot-tools python3 scripts/calibrate_mat.py
   ```
   *(See [CALIBRATION.md](CALIBRATION.md) for the full `measure_base_height.py`, `--xyz` micro-jog, and `-90°` / `-20°` wrist calibration checklist.)*
4. **Verify accuracy before live grasping:** Run a dry-run script in `robot-tools` where Gemini points to an item and the arm moves to `5 cm` **above** it (`z = 0.05 m`) without descending—visually confirm alignment within ~5 mm!
   ```bash
   docker compose run --rm robot-tools python3 scripts/test_gemini_point.py --move-pregrasp
   ```

---

### Phase 4 — Milestone 1: Local Voice Gatekeeper + `Gemini 4 Hydrogen` Execution Loop
1. Configure `.env` (never commit to git), including `GEMINI_API_KEY` plus persistent `/dev/serial/by-id/...`, `/dev/v4l/by-id/...`, and ALSA `plughw:CARD=...,DEV=0` devices.
2. **Start the Pre-Wired Voice Stack (`docker-compose.yml`):**
   - `docker-compose.yml` already includes the VENTUNO Q NPU/audio services (`llamacpp-models-runner` serving `gemma-4-E2B_q4_0-it`, `audio-analytics-runner` serving `whisper-small-quantized`, and `kokoro-tts` speaking `bm_george` `en-gb`).
   - Run Arduino App Lab's voice assistant once on a fresh board if the base images/models aren't pulled yet, then launch with:
     ```bash
     docker compose up -d llamacpp-models-runner audio-analytics-runner kokoro-tts
     docker compose run --rm --service-ports robot-tools python3 -m src.main --mode voice
     ```
   - **Mr. S More Gatekeeping, CSV Jokes & Anti-Loop Muting:** `should_evaluate_transcript` + local Gemma ignore room small talk unless addressed as **Mr. S More** or requesting an item; `fast_match_transcript` bypasses Gemma for common marshmallow phrases; `KidJokeBank` serves direct and concurrent item jokes from `data/kid_jokes.csv`; `suppress_listening()` uses re-entrant depth tracking so mic intake stays muted during speech and servo motion.
   - **Live Web Monitor (`:8080`):** Started automatically alongside `src.main` (`src/web_monitor.py`) with live Overhead/Wrist MJPEG streams, toggleable plan/HUD overlays, 3-line `Butler Hearing & Speech` log, auto-refreshing `data/` debug images, server-restart auto-reload, and toggleable Winter-Holiday mode.
3. **Structured Gemini 4 Hydrogen (`gemini-4-hydrogen`) On-Demand Spatial Plan Contract (Called Only on Dispatch):**
   - **Call 1 (Plan & Locate):** Capture one stationary overhead frame (downscaled `max_width=800` JPEG for Gemini; full `1280×720` kept for calibration/debug) + `request_text` while confirmation TTS (*"Right away!"*) + concurrent CSV item joke play.
   - Set `thinking_level` to `"low"`, `media_resolution` to `"medium"` (and `"low"` / `max_width=640` for measurement/verification), disable unused `automatic_function_calling`, and use structured JSON output (`PlanResponse`):
     ```json
     {
       "feasible": true,
       "spoken_reply": "All set — enjoy!",
       "actions": [
         {
           "item_type": "marshmallow",
           "pick_point": [540, 312],
           "pick_box": [510, 290, 570, 334],
           "grasp_p1": [540, 290],
           "grasp_p2": [540, 334],
           "estimated_height_mm": 18,
           "cup_point": [420, 680],
           "cup_box": [355, 610, 485, 740],
           "cup_height_mm": 85
         }
       ]
     }
     ```
     *(Every action passes 3D link + wrist-camera cup/bowl-fence validation before servo motion; fenced/unreachable picks trigger up to 2 red-`X` alternate re-queries on the same overhead frame, and if no clear treat fits, Mr. S More speaks the reason aloud via Kokoro TTS and keeps listening.)*
4. **Cup-Safe Pick-and-Drop Sequence (per action, with concurrent CSV joke):**
   - Optional `CUP_DETOUR_*` / `BOWL_DETOUR_*` -> `PRE_GRASP` (fence-guarded bright-mode wrist centering for marshmallows; overhead + fixed-jaw/`+3 mm` `+R` offset for non-marshmallows) -> continuous `10 mm` Cartesian `-Z` `DESCEND_STEP_* -> DESCEND_TO_ITEM` -> `GRASP` (STS3215 load/stall tactile stop for `rigid_object`, `sugar_cube`, and marshmallows via `toy_soft_profile`) -> `10 mm` Cartesian `+Z` `LIFT_VERTICAL` -> `LIFT_CLEAR` (plus clear-mat `POCKET_CHECK` / `wrist_only` check for marshmallows; skipped for non-marshmallows) -> optional `CUP_DETOUR_*` -> `TRANSIT_OVER_CUP` (`-90°`, `-20°`, or steep `-85°..-35°` inner-cup rescue) -> `DESCEND_TO_CUP_DROP` (`+14 mm` above rim) -> `RELEASE_IN_CUP` -> `RETRACT_ABOVE_CUP` -> direct fence-checked sweep to next pick, or `RETURN_HOME` once all picks finish.
5. **Visual Verification & Spoken Wrap-Up:** Post-drop Gemini verification defaults off (`brain.verify_drops: false`), and completed requests finish via Kokoro TTS with *"Will there be anything else, sir or madam?"*.

---

### Phase 5 — Milestone 2 (Optional Upgrade): Hybrid LeRobot VLA on Hexagon NPU
Once Milestone 1 works reliably, you can add learned policies for harder scenarios (e.g., picking from a deep jar or crowded bowl):
1. Record 30–50 demos per skill using your Leader + Follower + 2× webcams (`lerobot-record`).
2. Train **ACT** or **SmolVLA** on a GPU PC/cloud.
3. Export PyTorch -> **ONNX** -> compile/quantize via **Qualcomm QNN SDK** and run with ONNX Runtime `QNNExecutionProvider` on the VENTUNO Q Hexagon NPU.
4. Let **Gemini 4 Hydrogen** dynamically choose between zero-shot IK (clean tabletop) and a local VLA skill (cluttered bowl/jar).

---

### Phase 6 — Optional STM32H5F5 Safety & UX Polish
Install `pip install arduino-router-bridge` (`from arduino.router_bridge import Bridge`) and flash a sketch to the STM32H5F5 via **Arduino App Lab** using `Arduino_RouterBridge` for:
- Physical **E-Stop** button (cuts servo torque / power immediately)
- **Status LED ring / indicator** (Listening / Thinking / Picking / Dropping / Error)
- **Push-to-talk button** wired to STM32 GPIO that triggers audio capture over Bridge RPC!

---

## 6. Project Directory Structure

```text
so101-ventuno-q/
├── README.md                 # Project overview & quick-run commands
├── PICKUPOVERVIEW.md         # End-to-end walkthrough of mat & tall supply-bowl pick-and-drop
├── VOICEFLOW.md              # User prompt triggers, routing flowchart & complete butler reply reference
├── CALIBRATION.md            # Step-by-step zero-to-production arm, mat & wrist calibration guide
├── CAMERASETUP.md            # Ideal overhead/wrist camera mounting, FOV height, lighting & pinning
├── PLAN.md                   # Architecture & phased bring-up plan
├── SPEEDUP_TASK.md           # Latency benchmark & ranked speedup tracker (transcript -> first grasp)
├── UTILITIES.md              # Servo, PID, XYZ jog, gripper, camera & audio diagnostics guide
├── TODO.md                   # Deferred enhancements & completed hardware follow-ups
├── arduinoBrick/
│   └── mr-smores-ventuno-backend/ # Optional Arduino App Lab LLM backend config (`arduino:llm` on :9999)
├── docker-compose.yml        # Local voice NPU containers + robot-controller + robot-tools
├── Dockerfile                # Lean ARM64 Python 3.12 image + BuildKit pip cache
├── requirements.txt          # Python runtime & test dependencies
├── pyproject.toml            # Pytest configuration
├── .dockerignore
├── .env.example              # GEMINI_API_KEY, by-id ports, ALSA CARD= & voice URL template
├── .gitignore
├── config/
│   ├── hardware.yaml         # Serial ports, camera/V4L2 paths, ALSA/voice, gripper, dual wrist_servo & IK profiles
│   ├── arm_calibration.yaml  # Saved SO-101 Follower joint midpoints & tick bounds (generated)
│   └── calibration.yaml      # Saved ArUco homography & camera height (generated)
├── data/
│   ├── WORKSPACE_PRINT.pdf   # Printable 9-sheet 8.5x11 mat (90/90-20/20 green zones + #462020 margins, 1:1 foot, 10cm ticks & 6 markers)
│   ├── WORKSPACE_PRINT_457x762.pdf # Compact 457x762mm (3x3 10"x6") mat preset with 0mm rear base clearance
│   └── kid_jokes.csv         # Categorized kid-friendly joke bank used for instant butler & item jokes
├── src/
│   ├── config.py             # Hardware YAML loader + comment-preserving YAML numeric updater
│   ├── web_monitor.py        # Non-interfering HTTP dashboard (:8080 streams, overlays, 3-line log, holiday mode)
│   ├── voice/
│   │   ├── audio_pipeline.py # ALSA capture (`arecord`) & Whisper WebSocket client
│   │   ├── prompts.py        # Mr. S More prompts, small-talk guard, fast-path & KidJokeBank helpers
│   │   └── gatekeeper.py     # Gemma NPU client, Kokoro TTS + ALSA unmute guard & re-entrant mic mute lock
│   ├── hardware/
│   │   ├── feetech_bus.py    # Pure-Python Feetech STS3215 serial bus driver (load/current/torque + EEPROM PID)
│   │   ├── arm.py            # Safety-clamped SO-101 controller + close_gripper_until_contact() + idle torque relax
│   │   └── cameras.py        # Dual USB webcam MJPEG reader, preview cache, V4L2 low-light ctrls & lens-cover guard
│   ├── brain/
│   │   └── gemini_hydrogen.py # Gemini 4 Hydrogen client (plan_task, measure_cup, measure_bowl & verify_drop)
│   ├── skills/
│   │   ├── calibration.py    # 6-marker ArUco homography (4+ fit, auto-recalibrate, lens_k1 undistort) & parallax
│   │   ├── cup_fence.py      # 3D multi-link + wrist-camera cup & bowl SDF validation + automatic detour synthesis
│   │   ├── ik_controller.py  # SO-101 IK/FK (+ solve_link_geometry), radial sag/reach comp, Cartesian Z steps & cup-safe plans
│   │   ├── pick_planner.py   # Action target resolution, -90/-20 fixed-jaw & radial offsets, fence overlays & red-X masks
│   │   └── wrist_vision.py   # Dual-angle wrist_servo centering (marshmallow bright-treat guard) & pocket verification
│   └── main.py               # Orchestrator bridging Mr. S More -> Gemini 4 Hydrogen -> Wrist Vision -> SO-101 & Web Monitor
├── scripts/
│   ├── find_port.py          # Interactive USB serial port finder
│   ├── setup_motors.py       # Assign STS3215 motor IDs (1..6) & 1 Mbps baudrate
│   ├── calibrate_arm.py      # Interactive SO-101 Follower midpoint & range calibration
│   ├── calibrate_mat.py      # Interactive 6-marker ArUco & dual-pitch wrist-servo calibration helper
│   ├── generate_workspace_print.py # Generate WORKSPACE_PRINT.pdf (`--rows 2|3`) or `--preset 457x762` compact mat
│   ├── check_joints.py       # Torque-off audit, --pid EEPROM tuner, --live, --capture-home, --calibrate-gripper, --test-grip, --xyz
│   ├── measure_base_height.py # Torque-OFF sample -> home -> under-torque 1mm Z trim for base_height_m
│   ├── locate_marshmallow.py  # Print base-frame (x, y, z) where Gemini locates item (no arm motion)
│   ├── test_bowl_probe.py    # Dry-run / bench tester for in-bowl step-down probing thresholds
│   ├── test_gemini_point.py  # Smoke-test Gemini pointing & overlay points on webcam frame
│   └── sync_to_robot.ps1     # Windows -> VENTUNO Q single-transfer SSH/tar file sync helper
└── tests/
    ├── test_calibration_ik.py # ArUco calibration, auto-recalibrate, parallax, IK/FK, cup/bowl fencing & mat PDF tests
    ├── test_hardware.py       # Feetech servo, EEPROM PID parser/writer, gripper, tactile profile & YAML tests
    ├── test_voice.py          # Mr. S More gating, KidJokeBank, Whisper/Kokoro protocols, Tier 0 sort & mute tests
    ├── test_web_monitor.py    # WebMonitorServer MJPEG routes, debug polling, 3-line transcript, overlays & holiday mode tests
    └── test_wrist_vision.py   # Dual-pitch wrist servo, low-light lens check, V4L2 ctrls, bowl & pocket verification tests
```

---

## 7. Decisions Log

| # | Decision | Status | Value |
| :-: | :--- | :-: | :--- |
| 1 | **Primary Demo (Milestone 1)** | ✅ Locked | Zero-shot **Sugar Cube / Marshmallow -> Cup** assistant (no training required) |
| 2 | **AI Control Stack** | ✅ Locked | **M1:** **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) + Antigravity Robotics plugin (perception, collision-free planning, visual servoing, MuJoCo sim2real) on VENTUNO Q; **M2 (optional):** Local LeRobot VLA on NPU |
| 3 | **SO-101 Arms** | ✅ Locked | **Leader + Follower pair** |
| 4 | **Cameras** | ✅ Locked | **2× USB Webcams** (1× overhead mat view + 1× wrist view) |
| 5 | **User Input Interface** | ✅ Locked | **Local Voice Stack** (App Lab NPU containers: Whisper ASR + local Gemma gatekeeper + Kokoro/Piper TTS) triggering Gemini 4 Hydrogen |
| 6 | **Servo Power Supplies** | ✅ Confirmed | Separate, labeled PSUs for **Leader** and **Follower** arms |
| 7 | **Runtime Packaging** | ✅ Locked | **Single Docker Compose workflow (`docker-compose.yml`)** for Phases 2–4: App Lab's `ghcr.io/arduino/app-bricks/` NPU voice containers + lean `feetech-servo-sdk` `robot-controller` container (persistent `./config` mounts + direct `devices:` passthrough) |

---

## 8. References

- **Gemini 4 Hydrogen for Robotics (Google Developers Blog):** https://developers.googleblog.com/gemini-hydrogen-for-robotics/
- **Arduino VENTUNO Q Documentation & Local AI Voice Assistant:** https://docs.arduino.cc/hardware/ventuno-q/
- **Hugging Face LeRobot (SO-101 Docs & CLI):** https://github.com/huggingface/lerobot
- **SmolVLA (Compact VLA in LeRobot):** https://huggingface.co/blog/smolvla
- **Gemini Robotics-ER + SO-101 Reference:** https://github.com/Ekumen-OS/GeminiRobotics-SO101
- **Google Gemini Robotics Pointing Sample:** https://github.com/google-gemini/robotics-pointing-sample
- **Google Gen AI Python SDK (`google-genai`):** https://github.com/googleapis/python-genai
