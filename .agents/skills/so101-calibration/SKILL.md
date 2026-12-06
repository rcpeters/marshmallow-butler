---
name: so101-calibration
description: Use when tuning SO-101 kinematics, radial sag/reach compensation, -90/-20 pick Z depth or XY offset, wrist-camera servoing (pinch_uv, pocket_uv, pitched_20), or STS3215 tactile gripper profiles in config/hardware.yaml.
---

# SO-101 Calibration & Pick Tuning Runbook

Reference docs: [CALIBRATION.md](../../../CALIBRATION.md) and [PICKUPOVERVIEW.md](../../../PICKUPOVERVIEW.md). Config: [hardware.yaml](../../../config/hardware.yaml).

## 1. Radial Sag, Reach & Pan Tuning (`check_joints.py --xyz`)

Run interactive XYZ jogging on the robot (`j` jumps/resets `OrigXYZ`):

```powershell
ssh arduino@ventuno-1-rcpeters "cd ~/so101-ventuno-q && docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz"
```

Telemetry lines report `OrigXYZ`, `CurrXYZ`, `Delta` (`dx`, `dy`, `dz`, `dr`), `CmdComp`, and `Enc FK`:
- **`base_height_m` / `shoulder_offset_x_m`**: calibrate at `-90 deg` near reference radius `sag_ref_r_m` (`0.20 m`).
- **`radial_sag_inner_m_per_m`**: Z sag slope inside `sag_ref_r_m` (e.g. `r = 0.125 m`).
- **`radial_sag_m_per_m` & `radial_reach_comp_m_per_m`**: Z and R sag slopes beyond `sag_ref_r_m` (`0.25–0.40 m`, `-20 deg` outer zone).
- **`joint_offsets_deg.shoulder_pan`**: neutral yaw trim if lateral `dy` tracks consistently with radius.

## 2. Pick Z Height & Pitched `-20 deg` Offsets

In `workspace`:
- With `toy_mode.use_estimated_height: true`, pick Z is computed in `resolve_toy_pick_heights()` ([src/skills/calibration.py](../../../src/skills/calibration.py)) from `estimated_height_mm`, `bite_fraction`, `tip_grab_offset_m`, and `min_pick_z_m` (not raw `item_pick_z_m` alone).
- Adjust `toy_mode.tip_grab_offset_m` and `toy_mode.min_pick_z_m` for `-90 deg` mat depth (while `kinematics.min_z_m` remains the hard floor guard).
- For `-20 deg` flat picks (`pitched_reach`), `pick_planner.py` adds `pick_z_offset_m` above the `-90 deg` Z, extends radially by `grip_pocket_inset_m` (capped at `max_grip_pocket_inset_m`), and shifts laterally by `fixed_jaw_clearance_m`.

## 3. Wrist Camera & Tactile Gripper Calibration

- **Wrist servo (`-90 deg` & `-20 deg`)**: `wrist_servo.pinch_uv` / `pocket_uv` (`-90 deg`) and `wrist_servo.pitched_20` (`enabled`, `pinch_uv`, `u_axis_to_grip`, `v_axis_to_grip`) are tuned via `scripts/calibrate_mat.py --calibrate-wrist --pitch <-90|-20>` or directly from `data/wrist_servo_debug.jpg` and `data/wrist_pocket_debug.jpg`.
- **Gripper width & soft tactile profile**: run `--calibrate-gripper` to update `max_jaw_width_m` / `min_jaw_width_m`, and test marshmallow pinch load via `--test-grip` (`contact_detection.toy_soft_profile.load_threshold` / `load_delta`).
- Note: [tests/test_hardware.py](../../../tests/test_hardware.py) (`test_bowl_probe_debug_script_dry_run_catch_and_rock_bottom`) reads live `config/hardware.yaml`; always sync changes and run `pytest -v` in `robot-tools` before committing.
