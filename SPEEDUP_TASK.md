# Speedup Task List — Transcript to First Grasp (`SO-101` / `Mr. S More`)

Previous speedups (`#1–#6` in v1 plus startup cup/bowl pre-measurement, `#1` pipelined cup measure, `#4` low-res cup/bowl measure, `#6` `[TIMING]` logging, and tall-rectangle pocket ROI) eliminated the 10 s ASR flush stall, Gemma gatekeeper delay (`0 ms` fast-match), synchronous measurement speech, synchronous `CUP_INSPECT` wait (`3.41 s -> 0.00 s` warm cache hit), false-empty pocket retries, and the post-inspect `move_home()` fold. In the latest benchmark (`2 marshmallows` on `2026-12-17`), getting from transcript (`22:01:05.01`) to `GRASP_MARSHMALLOW` (`22:01:17.50`) dropped from **`17.67 s` -> `12.49 s`** (`-5.18 s` / `-29%`), with **`81%` (`10.09 s`)** now spent in Gemini `plan_task` alone.

## Latest Voice Benchmark (`2026-12-17 22:01:05.009 -> 22:01:30.621`)

Request: `"2 marshmallows"` -> fast-matched `'put 2 marshmallows in the cup'` (both cup & bowl cached; 5 planned actions = 2 primary + 3 backups; `-80.0°` pitched bowl picks -> `-20.0°` cup drops).

| Phase | Timestamps | Duration | Share | What Happened |
|---|---|---:|---:|---|
| **1. Overhead capture + ArUco auto-cal (`capture=0.15s`)** | `22:01:05.009 -> 22:01:05.145` | **0.14 s** | **1.1%** | Fast-match (`0 ms`); `"Right away!"` + CSV joke overlapped concurrently; `6/6` ArUco markers solved (`drift=0.5mm`, `reproj=0.29mm`, `k1=-0.235`) |
| **2. Gemini `plan_task` (`plan=10.09s`)** | `22:01:05.145 -> 22:01:15.249` | **10.10 s** | **80.9%** | `gemini-4-hydrogen` (`low` thinking, `800px` medium-res, `5` actions: 2 primary + 3 backups) |
| **3. Cup & bowl cache hits (`measure=0.00s`)** | `22:01:15.249 -> 22:01:15.287` | **0.04 s** | **0.3%** | Cup cache hit (`height=95mm, diam=82mm, shift=7.7mm <= 45mm`), bowl cache hit (`rim=60mm, diam=155mm, shift=0.3mm <= 45mm`) |
| **4. Phase A IK (Actions 1–2, `ik=0.18s`)** | `22:01:15.287 -> 22:01:15.470` | **0.18 s** | **1.4%** | Fence-checked IK solved upfront (`pick_pitch=-80.0°`, `cup_pitch=-20.0°`, `wrist_roll=0.0°`) |
| **5. `PRE_GRASP` move (`move=1.42s`)** | `22:01:15.470 -> 22:01:16.888` | **1.42 s** | **11.4%** | Torque re-enable + `PRE_GRASP` (skipped wrist XY nudge for `-80.0°` pitched bowl pick) |
| **6. `DESCEND` (`0.61 s`)** | `22:01:16.888 -> 22:01:17.495` | **0.61 s** | **4.9%** | Continuous 8-knot descent (`0.60 s`) to `GRASP_MARSHMALLOW` |

Exact runtime telemetry:
`[TIMING] total=11.88s | capture=0.15s plan=10.09s measure_move=0.00s measure_wait=0.00s ik=0.18s move=1.42s`

### Key Totals & Diagnosis (`2026-12-17`)
- **Transcript -> `PRE_GRASP`:** **`10.46 s`** (was `15.66 s`)
- **Transcript -> `DESCEND_STEP_1`:** **`11.88 s`** (was `17.06 s`)
- **Transcript -> `GRASP_MARSHMALLOW`:** **`12.49 s`** (was `17.67 s`)
- **Full 2-marshmallow cycle (`Transcript` -> `RETURN_HOME` complete):** **`25.61 s`** (`Action 1` `6.54 s` with `POCKET_CHECK fill=1.00`; `Action 2` `6.79 s` with `POCKET_CHECK fill=0.59`; `RETURN_HOME` `1.82 s`; zero retries).
- **Primary Bottleneck:** `plan_task` (`10.09 s`) is now **`81%`** of transcript-to-grasp time; all non-Gemini work before `GRASP_MARSHMALLOW` totals just **`2.40 s`**.

## Previous Baseline Voice Benchmark (`2026-12-07 00:57:21.176 -> 00:57:38.847`)

Request: `"Four marshmallows please."` -> fast-matched `'put 4 marshmallows in the cup'` (bowl cached, cup measured on demand, 7 planned actions -> 4 primary + backups).

| Phase | Timestamps | Duration | Share | What Happened |
|---|---|---:|---:|---|
| **1. Overhead capture + `plan_task`** | `00:57:21.176 -> 00:57:31.474` | **10.30 s** | **58%** | Fast-match (`0 ms`); `"Right away!"` TTS overlapped cleanly (`1.24 s`); `plan_task` (`low` thinking, `800px` medium-res, `7` full actions) took `~10.3 s` |
| **2. Post-plan sort + `CUP_INSPECT` IK** | `00:57:31.474 -> 00:57:31.968` | **0.49 s** | **3%** | Bowl cache hit (`shift=1.9mm`), cup cache miss, `solve_cup_view_waypoints`, torque re-enable |
| **3. `CUP_INSPECT` move + wrist grab** | `00:57:31.968 -> 00:57:33.189` | **1.22 s** | **7%** | Arm moves to `CUP_INSPECT`, captures wrist image, holds pose (`move_home()` skipped) |
| **4. Idle wait for `measure_cup`** | `00:57:33.189 -> 00:57:36.596` | **3.41 s** | **19%** | Arm freezes at `CUP_INSPECT` waiting for Gemini `measure_cup` (two `800px` medium-res JPEGs + 37-word `reason`) |
| **5. Phase A IK (Actions 1–4)** | `00:57:36.607 -> 00:57:36.835` | **0.23 s** | **1%** | Fence-checked IK solved upfront for all 4 primary bowl actions before starting motion |
| **6. `PRE_GRASP` + `DESCEND` (`0.61 s`)** | `00:57:36.835 -> 00:57:38.847` | **2.01 s** | **11%** | `PRE_GRASP` (`1.40 s` move from `CUP_INSPECT`), skipped `-60°` wrist nudge, `DESCEND` (`0.61 s`) to `GRASP_MARSHMALLOW` |

### Key Totals & Diagnosis
- **Transcript -> `PRE_GRASP`:** **`15.66 s`**
- **Transcript -> `DESCEND_STEP_1`:** **`17.06 s`**
- **Transcript -> `GRASP_MARSHMALLOW`:** **`17.67 s`**
- **Primary Bottlenecks:** `plan_task` (**`10.30 s`**) and synchronous idle stall at `CUP_INSPECT` waiting on `measure_cup` (**`3.41 s`**) account for **`13.71 s` (`77%`)** of the entire delay before Action 1 grasps.

---

## Ranked Speedup Tasks (Focus: Transcript -> First Grasp)

- [x] **#1 — Pipeline `measure_cup` behind Action 1's pick** *(est. `~3.4 s` saved whenever cup is new/moved — eliminates `100%` of the `CUP_INSPECT` stall)*
  - **Where:** `_maybe_measure_cup_and_bowl`, `_execute_plan`, `_execute_action_with_wrist` ([src/main.py](src/main.py))
  - **Change:** After `CUP_INSPECT` captures the wrist frame and submits `cup_future` to the background pool, immediately start Action 1's pick stage (`PRE_GRASP -> DESCEND -> GRASP -> LIFT_CLEAR -> POCKET_CHECK`) using the conservative tall-cup safety fence (`max(est_cup_rim_z, cup_inspect_min_height_m=145mm)`). Join `cup_future.result()` right before `TRANSIT_OVER_CUP` and rebuild only the cup-drop stage with exact measured `cup_height_mm` and `safe_r`. Because Pick #1 takes `~3.5–4.0 s`, `measure_cup` (`3.4 s`) finishes hidden behind arm motion with zero fence weakening.

- [ ] **#2 — Cut `plan_task` latency via compact schema + lower resolution/backups/thinking** *(est. `~4–6 s` saved on EVERY request)*
  - **Where:** `PlanResponse` / `PickDropAction` / `GeminiHydrogenBrain` ([src/brain/gemini_hydrogen.py](src/brain/gemini_hydrogen.py)) and `brain` / `workspace` ([config/hardware.yaml](config/hardware.yaml))
  - **Change:**
    - [x] `2.1` Hoist shared scene fields (`cup_point`, `cup_box`, `cup_height_mm`, `bowl_box`, `bowl_rim_height_mm`, `item_center_z_mm`) to top-level defaults on `PlanResponse` (keeping optional per-action overrides) so `7` actions don't repeat identical cup/bowl JSON 7×.
    - [x] `2.2` Make `grasp_p1`/`grasp_p2` optional for round symmetric `marshmallow` picks (already `roll=0.0deg` with width from `pick_box`). **Verified on `ventuno-1-rcpeters` (`scripts/bench_plan_thinking.py`, `data/ab_overhead.jpg`, `5` actions = `2` primary + `3` backups):** `plan_task` median dropped from `10.09 s` -> **`6.35 s`** (`6.29s / 6.35s / 7.90s`, **`-3.74 s` / `-37%`**, `3/3` `-90.0°` IK/fence OK).
    - [ ] `2.3` Trim `marshmallow_backup_candidates` (`3 -> 1` or `2`, especially on `3–5` marshmallow requests so asking for `4` emits `5` actions instead of `7`).
    - [x] `2.4` Lower `plan_image_max_width` (`800 -> 640`), `plan_jpeg_quality` (`78 -> 72`), and benchmark `media_resolution: "low"` and `thinking_level: "minimal"` / `thinking_budget=0` on `gemini-4-hydrogen` / `gemini-4-helium`. **Benchmarked (`2026-12-17` & `2026-12-18`):** `gemini-4-hydrogen` rejects `ThinkingLevel.MINIMAL` (`400 INVALID_ARGUMENT`) and hits a `~465–535` thought-token floor. Switching `brain.model` to **`gemini-4-helium`** with **`thinking_level: "minimal"`** (and `verify_thinking_level: "minimal"`, keeping `media_resolution: "medium"`) cut `plan_task` median from **`6.30 s` -> `3.80 s`** (`2.73–4.17 s`, `3/3` `-90°` IK/fence OK, `3.9 mm` pick delta vs `gemini-4-hydrogen:low`).

- [ ] **#3 — Idle overhead scene pre-plan cache with pixel-diff invalidation** *(est. `~8–10 s` saved when tabletop is stationary — `< 2 s` to first pick)*
  - **Where:** `DrinkAssistantOrchestrator` ([src/main.py](src/main.py)) & `DualCameraRig` ([src/hardware/cameras.py](src/hardware/cameras.py))
  - **Change:** When idle at home (after startup pre-measure or once the mat settles for `~1.5 s` after a human moves a cup/bowl), run a silent background `plan_task` and store `(mat_roi_thumb, cached_plan)`. On a voice command, grab a fresh overhead frame (`~0.1 s`); if the mat ROI hasn't changed beyond a strict pixel/edge diff threshold and the cached plan covers the requested item/count, reuse it immediately (`0 s` Gemini wait) and fall back to live `plan_task` whenever anything moved.

- [x] **#4 — Speed up `measure_cup` / `measure_bowl` & log exact cup cache-miss reason** *(est. `~1.5–2.0 s` saved on cold-cup/bowl calls)*
  - **Where:** `GeminiHydrogenBrain.measure_cup` / `measure_bowl` ([src/brain/gemini_hydrogen.py](src/brain/gemini_hydrogen.py)) & `_maybe_measure_cup_and_bowl` ([src/main.py](src/main.py))
  - **Change:** Send `640px` `verify`-quality JPEGs with `media_resolution="low"` (instead of two `800px` `medium`-res images), remove or cap `reason` to `<= 8 words` (eliminating the ~45-token explanation paragraph), and log why cup cache missed (`none` vs `shift=Xmm > 45mm` vs visual histogram score) so false cache misses can be fixed immediately.

- [ ] **#5 — Lazy IK for Actions 2..N + adaptive joint-velocity duration on `PRE_GRASP` & `CUP_INSPECT`** *(est. `~0.6–0.9 s` saved before `DESCEND`)*
  - **Where:** `_execute_plan` ([src/main.py](src/main.py)) and waypoint durations ([src/skills/ik_controller.py](src/skills/ik_controller.py), [src/hardware/arm.py](src/hardware/arm.py))
  - **Change:** Solve full cup/bowl-fenced IK for Action 1 only before starting motion (saving `~0.17 s` vs solving Actions 1–4 upfront; solve Actions 2..N lazily or in a background thread while Action 1 moves), and scale `PRE_GRASP` (`1.40 s` fixed) and `CUP_INSPECT` (`1.10 s` fixed) durations proportionally to max joint delta (`clamp(max_delta_deg / max_deg_per_s, 0.55, 1.35)`).

- [x] **#6 — Add per-stage timing breakdown log (`capture`, `plan`, `measure_wait`, `ik`, `move`)** *(est. `0 s` direct, high visibility)*
  - **Where:** `_handle_request_flow` / `_execute_plan` ([src/main.py](src/main.py))
  - **Change:** Emit one structured `[TIMING]` summary line right when `GRASP_MARSHMALLOW` begins so each optimization's real millisecond impact is immediately visible on the robot.

---

## Expected Impact Summary
- **Pre-`#2` baseline (`#1 + #4 + #6`, `gemini-4-hydrogen:low`, warm cup/bowl):** **`12.49 s`** from transcript to `GRASP_MARSHMALLOW` (down from `17.67 s`).
- **Post-`#2.1/#2.2` (`gemini-4-hydrogen:low`, `6.30–6.35 s` `plan_task`):** **`~8.75 s`** on warm cup/bowl (`-3.74 s`).
- **Switched to `gemini-4-helium:minimal` (`3.80 s` median `plan_task` + `2.40 s` local work):** **`~6.2 s`** expected on warm cup/bowl (finishes right inside the concurrent marshmallow joke window).
- **With `#2.3 + #5` (fewer backups + lazy IK & adaptive move durations):** **`~4.5–5.2 s`** (`moved` or `warm` cup) from transcript to `GRASP_MARSHMALLOW`.
- **With `#3` (stationary tabletop pre-plan cache hit):** **`~2.4 s`** (under `2.5 s`) from transcript to `GRASP_MARSHMALLOW`.

---

## Additional Non-Gemini Latency Wins (Done)
- [x] **Local CSV joke bank (`data/kid_jokes.csv`):** Instant category-matched direct jokes (zero Gemma latency) and immediate concurrent item jokes played right after `"Right away!"` while `plan_task` runs.
- [x] **Startup ASR + cup/bowl pre-measure overlap (`workspace.startup_premeasure: true`):** Caches stationary cup and bowl dimensions silently in parallel with Whisper ASR initialization before voice listening starts.
- [x] **Low-light wrist capture retry fix (`is_frame_blank_or_washed_out` `std_luma < 6.5`):** Eliminates unnecessary 1.5 s blank-frame retry stalls on dim shadowed wrist frames (paired with V4L2 `exposure_dynamic_framerate: 1`).
- [x] **Overhead ArUco auto-calibration on clear lens checks (`aruco.auto_recalibrate: true`):** Solves 6/6 markers (`~0.14 s`, folded into `capture=0.15s`) so camera nudges stay calibrated (`drift=0.5mm`) with zero separate pre-run calibration command.
- [x] **Recentered tall-rectangle wrist pocket ROI (`pocket_uv: [309, 356]`, `pocket_half_size_px: [26, 36]`):** Centers inside the held jaw gap, eliminating false-empty pocket retries (`fill=1.00` and `fill=0.59` on first try).
- [x] **Daylight empty-gap rejection & 100-frame pocket history (`pocket_history_max: 100`):** Raises `min_fill_l` above unobstructed dark mat lightness (`mat_l + 24`, `chroma <= 14`) to eliminate daylight empty-gap false positives, and archives the last 100 checks to `data/pocket_history/`.
