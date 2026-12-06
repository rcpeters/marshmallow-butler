# Speedup Task List & Benchmark Breakdown (`SO-101` / `Mr. S More`)

## Baseline Benchmark (`2026-12-06 05:01:32 -> 05:03:44`)

Request: `"put four marshmallow in the cup"` (`4/4` drops succeeded across 5 pick attempts; cold cache for cup & bowl inspection).

- **Startup (`Connected` -> `Arm at home`):** `05:01:32.5 -> 05:01:37.7` (**`5.1 s`**)
- **Total request duration (`05:01:37.7 -> 05:03:44.6`):** **`127.0 s` (`2m 07s`)**

| Phase | Timestamps | Duration | Share | What Happened |
|---|---|---:|---:|---|
| **Initial plan** | `01:37.7 -> 01:48.3` | **10.7 s** | 8.4% | Overhead capture (12 warmup frames) + Gemini `plan_task` #1 |
| **Cup & bowl inspect** *(one-time)* | `01:48.3 -> 02:06.2` | **17.9 s** | 14.1% | `CUP_INSPECT` (`2.5 s`) + `BOWL_INSPECT` (`~3 s`) + sequential `measure_cup` (`~8 s`) + `measure_bowl` (`4.5 s`) |
| **2× FENCE replans** | `02:06.2 -> 02:20.0` | **13.7 s** | 10.8% | Action 1/7 blocked by cup fence (`-4.3 mm`), replan #2 blocked (`-32.6 mm`), replan #3 picked bowl |
| **Attempt 1 (Bowl — MISS)** | `02:20.2 -> 02:31.4` | **11.2 s** | 8.8% | `PRE_GRASP` (`1.7 s`), 10-step `DESCEND` (`2.6 s`), `GRASP` (`1.0 s`), 11-step `LIFT` (`3.7 s`), `POCKET_CHECK` (`2.1 s`, empty) |
| **Attempt 2 (Bowl — Drop #1)** | `02:31.4 -> 02:49.8` | **18.4 s** | 14.5% | `APPROACH`+`PRE_GRASP`+failed wrist nudge (`4.1 s`), `DESCEND` (`2.7 s`), `GRASP` (`0.5 s`), `LIFT`+torque re-check (`4.3 s`), `POCKET_CHECK` (`2.1 s`, `fill=0.25`), cup transit+drop+retract (`4.8 s`) |
| **Attempt 3 (Bowl — Drop #2)** | `02:49.8 -> 03:05.6` | **15.9 s** | 12.5% | `PRE_GRASP` (`1.8 s`), `DESCEND` (`2.6 s`), `GRASP` (`0.7 s`), `LIFT`+torque re-check (`4.0 s`), `POCKET_CHECK` (`2.1 s`, `fill=0.99`), cup transit+drop+retract (`4.5 s`) |
| **Attempt 4 (Bowl — Drop #3)** | `03:05.6 -> 03:22.9` | **17.2 s** | 13.5% | `CUP_DETOUR`+`PRE_GRASP` (`2.8 s`), `DESCEND` (`2.7 s`), `GRASP` (`0.7 s`), `LIFT`+torque re-check (`4.1 s`), `POCKET_CHECK` (`2.1 s`, `fill=0.41`), cup transit+drop+retract (`4.6 s`) |
| **Attempt 5 (Bowl — Drop #4 + Home)** | `03:22.9 -> 03:44.6` | **21.8 s** | 17.2% | `DETOUR`+`APPROACH`+`PRE_GRASP`+failed wrist nudge (`5.2 s`), `DESCEND` (`2.6 s`), `GRASP` (`1.0 s`), `LIFT` (`3.9 s`), `POCKET_CHECK` (`2.0 s`, `fill=0.18`), cup transit+drop+retract (`4.7 s`), `RETURN_HOME` (`2.3 s`) |

### Cost Buckets
- **Gemini API calls (5 total):** `~34 s` (`10.7 s` plan + `~10 s` cup/bowl measures + `13.7 s` fence replans)
- **Vertical 10-step `DESCEND` + 10-step `LIFT` (`5× ~5.2 s`):** `~26 s`
- **Cup transit, drop, retract & detours (`4 drops` + `RETURN_HOME`):** `~24 s`
- **`POCKET_CHECK` moves + wrist captures (`5× 2.05 s`):** `~10.3 s`
- **`PRE_GRASP` / `APPROACH` / `LIFT_CLEAR` + 2 wasted `-90°` bowl wrist captures:** `~19 s`
- **Gripper close + redundant post-lift torque re-checks:** `~7 s`

---

## Ranked Speedup Tasks

- [x] **#1 — Try all local `plan.actions` candidates before calling Gemini on a `FENCE`/`REACH`/`WIDE` block** *(est. `~13.7 s` saved)*
  - **Where:** `DrinkAssistantOrchestrator._execute_plan` ([src/main.py](src/main.py))
  - **Change:** Check remaining candidates already returned in `plan.actions` locally (`~0.04 s` each) instead of firing a fresh Gemini alternate-pick call the moment Action 1 fails. Only invoke `_request_alternate_pick` after exhausting local candidates without filling the requested count.

- [x] **#2 — Coarsen & speed up vertical Z stepping (`DESCEND` & `LIFT_VERTICAL`)** *(est. `~10–14 s` saved)*
  - **Where:** `workspace.pitched_reach.z_step_m` ([config/hardware.yaml](config/hardware.yaml)), `SafeSO101Arm.move_to_joints` ([src/hardware/arm.py](src/hardware/arm.py)), `_build_vertical_z_steps` ([src/skills/ik_controller.py](src/skills/ik_controller.py))
  - **Change:** Increase `z_step_m` from `0.008` to `0.020` (`3–4` vertical steps instead of `10`), lower `move_to_joints` min step clamp from `0.20 s` to `0.10 s`, and tighten `DESCEND`/`LIFT` target durations (`0.70 s` / `0.65 s`).

- [x] **#3 — Parallelize `measure_cup` & `measure_bowl` and overlap with arm motion** *(est. `~6–8 s` saved on cold runs)*
  - **Where:** `_maybe_measure_cup_and_bowl` ([src/main.py](src/main.py))
  - **Change:** Dispatch `measure_cup` in a background thread immediately after capturing `CUP_INSPECT` while the arm moves to `BOWL_INSPECT`, and dispatch `measure_bowl` while the arm returns toward home / planning.

- [x] **#4 — Keep camera handles open (`DualCameraRig` persistent capture / background grabber)** *(est. `~5–8 s` saved)*
  - **Where:** `DualCameraRig` ([src/hardware/cameras.py](src/hardware/cameras.py))
  - **Change:** Avoid cold-opening V4L2 + discarding 5–12 warmup frames (`~0.5–1.0 s`) on every overhead/wrist snapshot; flush 1–2 buffered frames on an open handle for `< 50 ms` captures.

- [x] **#5 — Skip `verify_gripper_hold` torque re-check for marshmallows when `verify_pocket: true`** *(est. `~3 s` saved)*
  - **Where:** `DrinkAssistantOrchestrator._execute_plan` ([src/main.py](src/main.py))
  - **Change:** Soft marshmallows trigger false-empty on `verify_gripper_hold` even when held (`fill=0.25–0.99` in `POCKET_CHECK`). Skip the redundant `~0.9 s` post-lift squeeze when visual pocket verification is enabled.

- [x] **#6 — Streamline cup drops & `POCKET_CHECK` positioning** *(est. `~6–10 s` saved)*
  - **Where:** `resolve_cup_safe_plan` ([src/skills/ik_controller.py](src/skills/ik_controller.py)) and `_resolve_pocket_check_waypoints` ([src/main.py](src/main.py))
  - **Change:** Release cleanly from `cup_drop_z` without 3 intermediate descent steps, trim `RELEASE_IN_CUP` duration, and inspect `POCKET_CHECK` along the pick-to-cup transit arc.

- [ ] **#7 — Skip `-90°` wrist centering on packed bowls (unless `fill_level == "low"` / sparse)** *(est. `~2 s` saved)*
  - **Where:** `DrinkAssistantOrchestrator._execute_plan` ([src/main.py](src/main.py))
  - **Change:** Packed white marshmallow beds lack isolated dark-mat contrast (`no_target_blob`), so skip the `~1 s` `-90°` wrist capture inside dense bowls while keeping `POCKET_CHECK`.
