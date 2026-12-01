# Cup Fencing — Collision-Avoidance Design (`SO-101 + Wrist Camera`)

> **Status:** Implemented and verified (`47 passed in 2.37s` on `ventuno-1-rcpeters`).  
> **Goal:** Prevent **every moving part of the SO-101 arm** — including the **gripper jaws**, **wrist camera housing/cable**, **forearm**, and **upper arm** — from colliding with the cup during approach, pick, transit, drop, retract, and `RETURN_HOME`.

---

## 1. Current Collision Gaps Found in Codebase

1. **Tip-only endpoint checks (`src/skills/ik_controller.py`, `src/hardware/arm.py`):**
   - `transit_z = max(transit_z_m, cup_rim_z + 0.035)` is only enforced at static waypoints. Transitions (`HOME -> PRE_GRASP`, `LIFT_CLEAR -> TRANSIT_OVER_CUP`, `RETRACT_ABOVE_CUP -> RETURN_HOME`, and wrist-servo nudges in `src/main.py`) execute **6-DOF cosine joint interpolation** (`move_to_joints`) with no collision check on the swept path.
2. **`RETURN_HOME` and `HOME -> pick` swing through the cup:**
   - Folding toward `home_pose_deg` (`[-5.4, -95.0, 181.0, -100.0, ...]`) pulls `shoulder_lift`, `elbow_flex`, and `shoulder_pan` simultaneously downward and inward across the workspace.
3. **No cup footprint / handle width yet (`src/brain/gemini_hydrogen.py`):**
   - `PickDropAction` returns `cup_point` and `cup_height_mm`, but not `cup_box`. Narrow espresso cups vs. wide mugs with handles cannot be distinguished.
4. **Wrist camera & forearm protrusion missing from FK (`solve_fk`):**
   - `solve_fk` computes only the closed jaw tip. The **wrist camera mount**, Motor 4 (`wrist_flex`), and forearm link sit `20–55 mm` behind/above the jaw centerline and extend lower or wider than `z_tip` during `-90°`/`-20°` moves.

---

## 2. Agreed Design Decisions (`/grill-me`)

| Branch | Agreed Decision |
| :--- | :--- |
| **A. Cup Keep-Out Model** | Dynamic `cup_box` from Gemini + safety margin (`~25 mm` radial / `~25 mm` height), with `workspace.cup_fencing.default_cup_radius_m` (`0.050 m`) fallback when `cup_box` is absent. |
| **B. Arm + Camera Envelope** | Multi-link 3D capsules (`upper_arm`, `forearm`, `wrist_to_tip`) + configurable wrist-camera offset sphere in `config/hardware.yaml` (`along_wrist_m`, `up_from_wrist_m`, `radius_m`). |
| **C. Motion Enforcement** | Sample every cosine-interpolated joint segment (`HOME -> ... -> RETURN_HOME` plus runtime wrist-servo nudges) against the cup fence and auto-inject high overfly or lateral pan/radial detour waypoints. |
| **D. Blocked Targets** | Reject any fenced pick cleanly before moving using a polite `spoken_reply` asking the user to slide the item a couple centimeters away from the cup. |
| **E. Defaults & Telemetry** | Start with conservative margins (`~25 mm` cup radial margin, `~40 mm` wrist-camera sphere), draw the keep-out fence ring on `data/last_plan_debug.png`, and log minimum cup clearance (`mm`) in both live runs and dry-runs. |

---

## 3. Proposed Technical Design

### 3.1 Cup Keep-Out Cylinder (`PickDropAction` + `pick_planner.py`)
- Add optional `cup_box: list[int] | None` (`[ymin, xmin, ymax, xmax]`, 0–1000) to `PickDropAction` and update `_PLAN_PROMPT_COCOA` / `_PLAN_PROMPT_TOY` to enclose the cup rim, body, and handle.
- In `compute_action_targets`:
  - Map `cup_box` at `z_target_m = cup_rim_z` via `estimate_box_dimensions_m` -> `cup_radius_m = min(max_cup_radius_m, max(min_cup_radius_m, 0.5 * cup_outer_span_m))`, falling back to `default_cup_radius_m` (`0.050 m`) if `cup_box` is `None`.
  - Define keep-out cylinder centered at `(cx, cy)`:
    - **`R_fence = cup_radius_m + cup_margin_xy_m`** (default margin `0.025 m` -> e.g. `~70–85 mm` total keep-out radius depending on cup/handle).
    - **`H_fence = cup_rim_z + cup_margin_z_m`** (default margin `0.025 m`, rising automatically if `cup_height_mm` reports a tall `120–160 mm` tumbler).

### 3.2 Full-Link FK + Wrist Camera Envelope (`SO101Kinematics`)
Add `solve_link_geometry(joints_deg)` returning world 3D points `[P_shoulder, P_elbow, P_wrist, P_tip, P_cam]` from `(pan_rad, theta1, theta2, theta3)`:
- **Forearm capsule (`P_elbow -> P_wrist`):** radius `forearm_radius_m` (`~0.024 m`).
- **Gripper / Jaw capsule (`P_wrist -> P_tip`):** radius `gripper_radius_m` (`~0.032 m` when open, `~0.022 m` closed).
- **Upper arm capsule (`P_shoulder -> P_elbow`):** radius `upper_arm_radius_m` (`~0.025 m`, relevant when folding/unfolding past a close cup).
- **Wrist camera sphere (`P_cam`):**
  ```text
  P_cam = P_wrist + cam_along * d_hat + cam_up * n_hat
  where d_hat = (cos(theta3)*cos(pan), cos(theta3)*sin(pan), sin(theta3))
        n_hat = (-sin(theta3)*cos(pan), -sin(theta3)*sin(pan), cos(theta3))
  ```
  Conservative default: `along_wrist_m: 0.045`, `up_from_wrist_m: 0.035`, `radius_m: 0.040` (tunable in `config/hardware.yaml`).

### 3.3 Sampled Cosine-Spline Validation & Drop-Zone Exception
For every consecutive waypoint pair `(q0, q1)` in the full sequence `[home, *waypoints]` (including runtime wrist-servo nudges `(t_cur -> nx, ny)` and `pick_lift` rebuilds in `src/main.py`):
- Sample `N = 20–30` points along `q(t) = q0 + (q1 - q0) * 0.5 * (1 - cos(pi * t))`.
- Compute minimum horizontal & vertical signed clearance from every capsule/camera sphere to `(cx, cy, R_fence, H_fence)`:
  - **Outside drop stage (`HOME -> ... -> LIFT_CLEAR` and `RETRACT_ABOVE_CUP -> RETURN_HOME`):** Every capsule/sphere must satisfy `dist_xy > R_fence + r_env` OR `z_min > H_fence + r_env`.
  - **During cup drop (`TRANSIT_OVER_CUP -> DESCEND_TO_CUP_DROP -> RELEASE_IN_CUP -> RETRACT_ABOVE_CUP`):** Jaw tips/item may enter **above** the open mouth (`z_min >= cup_rim_z + drop_rim_clearance_m`), while forearm, wrist motor, and `P_cam` must still stay above `cup_rim_z + cam_rim_clearance_m` (never dipping over/into the mug wall).

### 3.4 Automatic Safe Detours (`HOME`, Approach, & `RETURN_HOME`)
Whenever a transition violates the cup fence:
1. **High Overfly Waypoint:** Insert an intermediate waypoint at `(mid_x, mid_y, z_high >= H_fence + r_cam + 0.015)` (upright `-90°` or `-20°` within joint limits) so the arm rises over the cup before panning.
2. **Lateral Pan / Radial Standoff Detour (`RETURN_HOME` & cross-cup sweeps):**
   - Especially for **`RETRACT_ABOVE_CUP -> RETURN_HOME`**: folding directly from over the cup pulls `shoulder_lift`/`elbow_flex` inward through the cup cylinder!
   - Insert a **safe fold-staging waypoint** outside the cup's pan sector (`|pan - cup_pan| >= Δφ_safe`) or pulled radially inward/outward clear of `R_fence` at safe height before folding down to `home_pose_deg`.
3. **If no detour clears every spline sample** (e.g., marshmallow physically resting inside/against `R_fence` so vertical descent or open jaws clip the cup):
   - Raise a `CupFenceViolation` cleanly in `_execute_plan` **before moving the arm**, draw the fence violation on `data/last_plan_debug.png`, and speak:
     *"That marshmallow is right next to the cup — could you nudge it a couple centimeters away so I don't bump the cup?"*

### 3.5 Config Block (`config/hardware.yaml` draft)
```yaml
workspace:
  cup_fencing:
    enabled: true
    default_cup_radius_m: 0.050
    min_cup_radius_m: 0.035
    max_cup_radius_m: 0.085
    cup_margin_xy_m: 0.025
    cup_margin_z_m: 0.025
    upper_arm_radius_m: 0.024
    forearm_radius_m: 0.024
    gripper_closed_radius_m: 0.022
    gripper_open_radius_m: 0.034
    wrist_camera_along_m: 0.045
    wrist_camera_up_m: 0.035
    wrist_camera_radius_m: 0.040
    spline_samples_per_segment: 24
```

### 3.6 Debug Overlay & Verification Plan
- **Debug image (`annotate_action_overlay` -> `data/last_plan_debug.png`):** Draw Gemini `cup_box`, red projected `R_fence` ring around the cup, detour badge (`DETOUR` / `BLOCKED`), and log `Cup fence min clearance: +XX.X mm`.
- **Dry-run & pytest verification (`tests/test_calibration_ik.py` + `tests/test_wrist_vision.py`):**
  - Cosine interpolation test proving direct `RETRACT_ABOVE_CUP -> RETURN_HOME` triggers detour injection when the cup lies along the fold path.
  - Tall tumbler (`cup_height_mm: 140`) + wide mug (`cup_box` with handle) fence tests ensuring wrist camera sphere & forearm stay clear.
  - Too-close marshmallow test verifying pre-move refusal (`feasible`/spoken message) with zero servo motion.
  - Runtime wrist-servo nudge test verifying an inward nudge cannot step a jaw/camera inside `R_fence`.
