# Project TODOs

## Deferred Features & Tasks
- [ ] **Wrist-View Gemini Re-Aim (Cluttered / Toy Mode Scenes):** Add an optional second Gemini call at `PRE_GRASP` (`capture_wrist()`, `640×480` JPEG, `MEDIA_RESOLUTION_LOW`) for multi-color toys or cluttered backgrounds where local OpenCV blob thresholding cannot isolate the target between the jaws.
- [x] **Regenerate `WORKSPACE_PRINT.pdf` (`3x3`, Green/Red/Pink + Grey surround):** Updated [scripts/generate_workspace_print.py](scripts/generate_workspace_print.py) with `10 cm × 30°` polar ticks, `ID 1–6` markers, Green (`-90°` safe), Red (`-90°` pick), Pink (`-20°` pitched pick), and neutral grey (`0.82`) `< 12 cm`, `> 42 cm`, and `-X` areas matched to calibrated kinematics.
- [ ] **Mid-Height Second Wrist Trim Pass (`1/2 PRE_GRASP` Z):** Calibrate a second `(pinch_uv, mm_per_px)` at half the `PRE_GRASP` hover height (`~3.3 cm`) so pass 2 of `_wrist_nudge_pick_xy` can trim closer to the tabletop with reduced forward-tilt height parallax before final descent.
