# Marshmallow Pick-and-Drop Overview

A brief end-to-end summary of what happens from a spoken/CLI request to dropping a marshmallow into the cup.

## 1. Overhead Capture & AI Planning
1. With the arm folded at `home_pose_deg` behind Marker 1, the **1280×720 overhead camera** captures a still frame.
2. `gemini-4-hydrogen` (`src/brain/gemini_hydrogen.py`) locates the target marshmallow (`pick_point`, `pick_box`, grasp axis, `estimated_height_mm`) and cup (`cup_point`, `cup_box`, `cup_height_mm`), preferring treats clear of the cup walls and handle.

## 2. 3D Target Mapping & Reach Strategy
1. `MatCalibration.pixel_to_base_xyz` (`src/skills/calibration.py`) removes wide-angle barrel distortion (`lens_k1`), applies the 6-marker ArUco homography, and adjusts for camera height parallax (`item_point_z_m` and cup rim height).
2. `pick_planner.py` computes snug open/close gripper percentages from the marshmallow width and applies signed **radial sag / reach compensation** around `sag_ref_r_m` (`0.20 m`).
3. `ik_controller.py` chooses a strictly **-90° top-down** pick inside the inner `90` / `90/20` green zones (`r <= ~27 cm`, `#162619` / `#1d2d1f`) or a **-20° pitched** pick in the outer `20` zone (`~28–42 cm`, `#233224`, where it adds `grip_pocket_inset_m` `+R` and `fixed_jaw_clearance_m` `+Y` offsets). Cup drops use `-90°`, `-20°`, or a steep `-85°..-35°` rescue angle for tall close-in mugs.

## 3. 3D Cup Fencing & Alternate-Pick Fallback
1. Before moving any servo, `cup_fence.py` samples every cosine-interpolated segment (`HOME -> pick -> cup -> RETURN_HOME`) and verifies 3D capsule clearance for the upper arm, forearm, jaws, and dorsal wrist camera against the cup cylinder.
2. Whenever a sweep clips the fence, it automatically injects a high-overfly or pan detour (`CUP_DETOUR_*` / `HOME_DETOUR_*`).
3. If a chosen marshmallow itself violates the fence or IK reach, `main.py` crosses it out with a red `X` on the same overhead frame and re-asks Gemini for another clear treat (up to 2 tries), saving `data/last_plan_debug.png`.

## 4. Approach, Centering & Vertical Pick
1. The arm moves to `PRE_GRASP` (`~5 cm` directly above the marshmallow).
2. On **`-90°`** picks, the **640×480 wrist camera** runs up to 2 local Lab-contrast nudges (`wrist_vision.py`, guarded against entering the cup fence) to center the marshmallow inside the jaw pocket while clearing the non-moving jaw. *(`-20°` outer picks skip wrist servoing and descend directly from calibrated overhead coordinates.)*
3. The arm descends purely along `-Z` in `8 mm` Cartesian steps (`DESCEND_STEP_*`), closes the gripper (`GRASP_MARSHMALLOW`) using STS3215 tactile load/lag contact detection (`arm.py: close_gripper_until_contact` with `toy_soft_profile` + `squeeze_extra_pct`), and lifts straight back up (`LIFT_VERTICAL*` -> `LIFT_CLEAR`).

## 5. Grip Check, Cup Release & Return Home
1. At `LIFT_CLEAR`, `arm.py` (`verify_gripper_hold`) runs a post-lift torque/lag re-check, and `main.py` (`_check_pick_held`) checks the wrist camera closed-jaw pocket (`wrist_pocket_debug.jpg`, combined with tactile via `grip_check_logic`: `"or"` by default or `"and"`, falling back to torque-only when `--no-wrist-servo` is set).
2. If jaws appear empty, the arm returns home once to re-acquire from overhead and retry; if the retry still misses, it aborts the cup drop, returns home, and speaks an apology.
3. Otherwise it carries the marshmallow along any fenced detour to `TRANSIT_OVER_CUP` (`>= 3.5 cm` above the rim), lowers to **`1.4 cm` (`0.014 m`) above the cup rim** (`DESCEND_TO_CUP_DROP`), opens jaws (`RELEASE_IN_CUP`), retracts above the cup, and safely folds back to `RETURN_HOME`.

## 6. Tall Supply Bowl Picking
1. **Priority & Perception (`gemini_hydrogen.py`):** Gemini prefers loose treats sitting directly on the flat mat first, and uses a supply bowl when no clear mat treats exist or the user asks for the bowl. When picking from a bowl, Gemini prefers a treat near the middle of the densest cluster on the top layer, well clear of the inner walls, and outputs `bowl_box`, `bowl_rim_height_mm`, and `item_top_z_mm`.
2. **One-Time Side-View Bowl Measurement (`main.py`, `ik_controller.py`):** When a bowl is seen for the first time (or moved `> 4.5 cm`), the butler announces *"One moment, I'm measuring the bowl."*, moves to a fence-safe angled standoff pose (`BOWL_INSPECT`), captures a side wrist-camera frame (`data/bowl_measure_debug.jpg`), and asks Gemini (`measure_bowl`) to measure `bowl_rim_height_mm`, `bowl_diameter_mm`, and `item_top_z_mm` from both views. On subsequent requests while the bowl stays put, it skips the side-glance, takes **1 overhead picture**, and passes the cached rim height & diameter in `bowl_context`.
3. **Height Parallax & Pick Depth (`pick_planner.py`):** Overhead pixel projection uses `item_top_z_mm` for accurate parallax, and targets **`z_pick = max(8 mm, item_top_z - 12 mm)`** (+ radial sag compensation).
4. **Lift-and-Check Bowl Probe & Rock-Bottom Guard (`arm.py`, `main.py`):** During bowl descent, `move_to_joints_guarded` monitors `shoulder_pan`, `shoulder_lift`, `elbow_flex`, and `wrist_flex` against a **settled DOWN baseline** (eliminating UP-vs-DOWN gear backlash) for **signed load delta** (`>= 185/1000` with `>= 22t` lag in motion or at settle), **hard load ceiling** (`>= 600/1000`), and **stall lag** (`>= 30 ticks`). At the bottom of the plunge, the gripper closes (`~3.0 cm` bowl opening, `20.8%`), **keeps its jaws closed**, and lifts to `LIFT_CLEAR` where `_check_pick_held()` checks the **wrist camera pocket `OR` torque** (`grip_check_logic`) so caught soft marshmallows are never dropped on weak gripper torque alone. Only when `LIFT_CLEAR` confirms empty jaws does it open above the rim and descend **`-6 mm`** deeper (up to 10 steps, updating cached pile top height on success). If the arm-torque guard hits the bowl floor, it lifts clear, returns home, and says *"Oh dear, I've hit rock bottom."*
5. **Rim Clearance & Steep Pitch Rescue (`ik_controller.py`):** `PRE_GRASP` hovers above `bowl_rim_z + 2.5 cm`, `DESCEND_STEP_*` / `LIFT_VERTICAL*` move purely along `±Z` inside the bowl mouth, and `LIFT_CLEAR` / `TRANSIT_OVER_CUP` clear `max(bowl_rim_z, cup_rim_z) + 3.5 cm`. Bowl picks try **`-90°`** first, fall back to a **steep `-85°..-55°` rescue** if the tall rim exceeds `-90°` reach, and refuse flat **`-20°`** (politely asking to slide the bowl closer instead of hitting the wall).
6. **Tight 3D Hollow-Mouth Bowl Fence (`cup_fence.py`):** Independent of the wider cup fence, `bowl_picking` uses a tight near-dead-on rim (`+2 mm` outer margin, `4 mm` wall, `18 mm` open jaw radius). Approach, transit, and return-home sweeps treat the bowl as a solid keep-out cylinder (injecting detours if needed), while `DESCEND -> GRASP -> LIFT_VERTICAL` checks hollow-mouth inner wall clearance (crossing out treats tucked against the wall with a red `X` for alternate-pick replanning).
7. **Wrist Camera Behavior (`main.py`):** Bowl picks skip `PRE_GRASP` wrist XY centering nudges (avoiding false locks on crowded marshmallows or bowl rims), while keeping the `LIFT_CLEAR` wrist pocket + post-lift torque hold check.
