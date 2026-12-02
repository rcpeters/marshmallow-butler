# Marshmallow Pick-and-Drop Overview

A brief end-to-end summary of what happens from a spoken/CLI request to dropping a marshmallow into the cup.

## 1. Overhead Capture & AI Planning
1. With the arm folded at `home_pose_deg` behind Marker 1, the **1280×720 overhead camera** captures a still frame.
2. `gemini-4-hydrogen` (`src/brain/gemini_hydrogen.py`) locates the target marshmallow (`pick_point`, `pick_box`, grasp axis, `estimated_height_mm`) and cup (`cup_point`, `cup_box`, `cup_height_mm`), preferring treats clear of the cup walls and handle.

## 2. 3D Target Mapping & Reach Strategy
1. `MatCalibration.pixel_to_base_xyz` (`src/skills/calibration.py`) removes wide-angle barrel distortion (`lens_k1`), applies the 6-marker ArUco homography, and adjusts for camera height parallax (`item_point_z_m` and cup rim height).
2. `pick_planner.py` computes snug open/close gripper percentages from the marshmallow width and applies signed **radial sag / reach compensation** around `sag_ref_r_m` (`0.20 m`).
3. `ik_controller.py` chooses a strictly **-90° top-down** pick inside the inner Green/Coral Red zones (`r <= ~27 cm`) or a **-20° pitched** pick in the outer Pink zone (`~28–42 cm`, where it adds `grip_pocket_inset_m` `+R` and `fixed_jaw_clearance_m` `+Y` offsets). Cup drops use `-90°`, `-20°`, or a steep `-85°..-35°` rescue angle for tall close-in mugs.

## 3. 3D Cup Fencing & Alternate-Pick Fallback
1. Before moving any servo, `cup_fence.py` samples every cosine-interpolated segment (`HOME -> pick -> cup -> RETURN_HOME`) and verifies 3D capsule clearance for the upper arm, forearm, jaws, and dorsal wrist camera against the cup cylinder.
2. Whenever a sweep clips the fence, it automatically injects a high-overfly or pan detour (`CUP_DETOUR_*` / `HOME_DETOUR_*`).
3. If a chosen marshmallow itself violates the fence or IK reach, `main.py` crosses it out with a red `X` on the same overhead frame and re-asks Gemini for another clear treat (up to 2 tries), saving `data/last_plan_debug.png`.

## 4. Approach, Centering & Vertical Pick
1. The arm moves to `PRE_GRASP` (`~5 cm` directly above the marshmallow).
2. On **`-90°`** picks, the **640×480 wrist camera** runs up to 2 local Lab-contrast nudges (`wrist_vision.py`, guarded against entering the cup fence) to center the marshmallow inside the jaw pocket while clearing the non-moving jaw. *(`-20°` outer picks skip wrist servoing and descend directly from calibrated overhead coordinates.)*
3. The arm descends purely along `-Z` in `8 mm` Cartesian steps (`DESCEND_STEP_*`), closes the gripper (`GRASP_MARSHMALLOW`), and lifts straight back up (`LIFT_VERTICAL*` -> `LIFT_CLEAR`).

## 5. Pocket Check, Cup Release & Return Home
1. At upright `LIFT_CLEAR`, the wrist camera checks the closed-jaw pocket (`wrist_pocket_debug.jpg`). If jaws appear empty, the arm returns home once to re-acquire from overhead and retry.
2. Otherwise it carries the marshmallow along any fenced detour to `TRANSIT_OVER_CUP` (`>= 3.5 cm` above the rim), lowers to **`1.4 cm` (`0.014 m`) above the cup rim** (`DESCEND_TO_CUP_DROP`), opens jaws (`RELEASE_IN_CUP`), retracts above the cup, and safely folds back to `RETURN_HOME`.
