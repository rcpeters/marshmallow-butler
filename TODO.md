# Project TODOs

## Deferred Features & Tasks
- [ ] **Wrist-View Gemini Re-Aim (Cluttered / Toy Mode Scenes):** Add an optional second Gemini call at `PRE_GRASP` (`capture_wrist()`, `640×480` JPEG, `MEDIA_RESOLUTION_LOW`) for multi-color toys or cluttered backgrounds where local OpenCV blob thresholding cannot isolate the target between the jaws.
- [ ] **Regenerate `WORKSPACE_PRINT.pdf` Later:** Re-run `scripts/generate_workspace_print.py` once `base_height_m`, `shoulder_offset_x_m`, and `cup_rim_z_m` / `transit_z_m` reach arcs are finalized so the printed Red/Pink zone boundaries match the final arm mount geometry.
- [ ] **Mid-Height Second Wrist Trim Pass (`1/2 PRE_GRASP` Z):** Calibrate a second `(pinch_uv, mm_per_px)` at half the `PRE_GRASP` hover height (`~3.3 cm`) so pass 2 of `_wrist_nudge_pick_xy` can trim closer to the tabletop with reduced forward-tilt height parallax before final descent.
