# SO-101 Calibration Checklist (Starting from Zero)

Follow these steps in order from a blank/uncalibrated setup using the **6-marker `10 cm × 30°` radial mat** and the **two-angle (`-90°` / `-20°`) strategy**. All commands run from the repo root (`~/so101-ventuno-q`) on your VENTUNO Q.

---

## Step 0 — Hardware, Ports & Cameras Pre-Check

- [ ] **0.1 Verify SO-101 serial port & servo power**
  ```bash
  docker compose run --rm robot-tools python3 scripts/find_port.py
  ```
  Confirm `arm.port` in [config/hardware.yaml](config/hardware.yaml) matches (default `/dev/so101_follower` via `SO101_FOLLOWER_PORT`).
- [ ] **0.2 Program motor IDs `1–6` *(only needed on brand-new/unconfigured servos)***
  ```bash
  docker compose run --rm robot-tools python3 scripts/setup_motors.py --port /dev/ttyACM0
  ```
- [ ] **0.3 Verify overhead & wrist camera devices**
  ```bash
  v4l2-ctl --list-devices
  ```
  Confirm `cameras.overhead.device` (`/dev/video0`) and `cameras.wrist.device` (`/dev/video2`) match `USB Camera` and `Innomaker-U20CAM-1080p-S1` respectively (neither is covered or unplugged).

---

## Step 1 — Print & Mount the New `10 cm × 30°` Workspace Mat

- [ ] **1.1 Generate the mat PDF and sync ArUco marker coordinates (`1–6`) to config**
  ```bash
  docker compose run --rm --no-deps robot-tools python3 scripts/generate_workspace_print.py --rows 3 --update-config
  # Or for the compact 457x762 mm workspace mat (0 mm rear base clearance):
  docker compose run --rm --no-deps robot-tools python3 scripts/generate_workspace_print.py --preset 457x762 --update-config
  ```
  This creates `data/WORKSPACE_PRINT.pdf` (`3x3 = 9` Landscape 8.5×11 sheets) or `data/WORKSPACE_PRINT_457x762.pdf` (`3x3` 10"×6" sheets) with ArUco IDs `1–6` and labeled `10 cm × 30°` polar ticks.
- [ ] **1.2 Print at `100%` (Actual Size — no "Fit to Page") and tape seams**
  - Verify the **`10.0 cm SCALE CHECK`** ruler on sheet `R3C2` measures **exact `10.0 cm`**.
  - Tape outside the `90` / `90/20` / `20` reach zones (over the `#462020` out-of-bounds margins) with matte tape so overhead/wrist cameras don't see glare.
- [ ] **1.3 Align SO-101 base footprint to `(0, 0)`**
  - Align the robot base onto the **1:1 CAD foot outline** with the **Motor 1 (`shoulder_pan`) horn** centered on `(0, 0)` and pointing `+X` along the `0deg` ray.
- [ ] **1.4 Measure overhead camera lens position `(X, Y, Z)` in base frame**
  - Measure where the overhead camera **lens** sits in 3D space relative to Motor 1 horn `(0, 0, 0)` on the mat (`+X` forward, `+Y` left, `+Z` up — tilt/pointing angle does *not* change this).
  - Set `aruco.camera_position_m` in [config/hardware.yaml](config/hardware.yaml) (for example `[0.03, 0.0, 0.57]`). Note that `aruco.auto_recalibrate: true` automatically re-solves the homography whenever an overhead lens-cover check passes.

---

## Step 2 — Arm Servo Zero, Full-Travel Stops & Polarity

- [ ] **2.1 Record upright zero ticks & full mechanical min/max limits**
  ```bash
  docker compose run --rm robot-tools python3 scripts/calibrate_arm.py
  ```
  - Hold all arm joints straight upright (`0°` flagpole pose) when capturing `zero_tick` (`gripper` at `0%` lightly closed).
  - Sweep **every joint all the way to its physical left/right/up/down stops** — especially **`shoulder_pan`** across its full `±110°+` sweep so cups/items on the far sides don't silently clamp!
- [ ] **2.2 Audit calibration & encoder `0/4095` wrap margins**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py
  ```
  - Confirm all 6 joints report **`[OK]`** (no `WARN_NEAR_WRAP` or `WARN_ZERO_OUTSIDE`).
  - Confirm `wrist_roll` covers `wrist_roll_window_deg: [-40.0, 140.0]` with margin away from ticks `0 / 4095`.
- [ ] **2.3 Verify servo signs *(only needed after hardware/horn rebuild)***
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --check-signs
  ```
  Update `kinematics.joint_signs` in [config/hardware.yaml](config/hardware.yaml) if any direction flipped.
- [ ] **2.4 Capture folded resting home pose**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --capture-home
  ```
  Fold the arm clear of the overhead camera view (back-left) and confirm updating `arm.home_pose_deg` (e.g., `shoulder_lift: -106.5` inside `joint_limits_deg.shoulder_lift: [-108.0, 95.0]` so `relax_at_home()` cleanly disables torque while idle).
- [ ] **2.5 *(Optional)* Check STS3215 EEPROM PID gains & hold stiffness**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --pid
  ```
  Inspect supply voltage, temperature, and P/D/I/deadband registers (or apply `preset firm` if lift/elbow joints lag under extension).

---

## Step 3 — Gripper Jaw Width & Tactile Contact Profiles

- [ ] **3.1 Calibrate physical jaw gap (`min_jaw_width_m` & `max_jaw_width_m`)**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --calibrate-gripper
  ```
  Measure at `2.0 cm` and `5.0 cm` (or update `--low-cm` / `--high-cm`) whenever `arm_calibration.yaml` `gripper` min/max ticks change.
- [ ] **3.2 *(Optional)* Tune tactile load/current stop for rigid or plush items**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --test-grip
  ```
  Confirm `rigid_object` / `sugar_cube` stop reliably on a sample object without crushing or false-triggering in air.

---

## Step 4 — Base Height (`base_height_m`) Baseline

- [ ] **4.1 Measure vertical tip-to-mat height (`z = 0`) torque-OFF -> home -> under-torque 1 mm trim**
  ```bash
  docker compose run --rm robot-tools python3 scripts/measure_base_height.py
  ```
  Touch the closed gripper tip lightly to `z = 0` around `r ≈ 0.18–0.20 m` (torque OFF), then let it home and return under torque to those exact joint angles and use `u`/`n` (`1 mm`) to save `kinematics.base_height_m`.

---

## Step 5 — Overhead Camera 6-Marker Homography

- [ ] **5.1 Solve and save pixel-to-tabletop homography (`config/calibration.yaml`)**
  ```bash
  docker compose run --rm robot-tools python3 scripts/calibrate_mat.py
  ```
  - Make sure all 6 ArUco markers (`ID 1–6`) are clear of cups/items (4+ visible minimum).
  - Inspect `data/calibration_debug.png` and confirm low `reprojection_error_m` (`< 0.005` m).

---

## Step 6 — Fine-Tune `-90°` & `-20°` XYZ Accuracy on the `10 cm × 30°` Mat

Use the micro-jog CLI (`0.001` m default step; `1`/`5`/`10` toggles `0.001 / 0.005 / 0.010` m; `w/s` ±X, `a/d` ±Y, `u/n` ±Z) to check the closed tip over exact printed `(x, y)` tick coordinates from the mat:

- [ ] **6.1 Test inner `-90°` zone (`r = 0.20 m` ticks)**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.200 0.000 0.010 --pitch -90
  ```
  Inside the prompt, jump across symmetric `±30°` / `±60°` ticks to separate pan vs. radial offsets:
  - `0.173 0.100 0.010` (`20cm, +30°`)
  - `0.173 -0.100 0.010` (`20cm, -30°`)
  - `0.100 0.173 0.010` (`20cm, +60°`)
  - `0.100 -0.173 0.010` (`20cm, -60°`)
- [ ] **6.2 Test outer `-20°` zone (`r = 0.30 m` and `0.40 m` ticks)**
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.300 0.000 0.010 --pitch -20
  ```
  Jump to:
  - `0.260 0.150 0.010` (`30cm, +30°`) and `0.260 -0.150 0.010` (`30cm, -30°`)
  - `0.346 0.200 0.010` (`40cm, +30°`) and `0.346 -0.200 0.010` (`40cm, -30°`)
- [ ] **6.3 Dial in [config/hardware.yaml](config/hardware.yaml) `kinematics` from the observed `dx / dy / dz` adjustments**
  - **Left/right rotation error (`+Y` or `-Y` consistent with angle):** adjust `kinematics.joint_offsets_deg.shoulder_pan` (`+1°` rotates toward `-Y` right; `-1°` toward `+Y` left).
  - **Too short or too far radially along every ray:** adjust `kinematics.shoulder_offset_x_m` (smaller value extends reach `+r`; larger value pulls back `-r`).
  - **Uniform height error at `r = 0.20 m`:** adjust `kinematics.base_height_m`.

### Calibrating Signed Inner & Outer Radial Sag Compensation (`0.12 m – 0.40 m`)

Because shoulder/base flex and servo droop shift smoothly from leaning backward (`r < 0.20 m`, tipping the gripper slightly high) to leaning forward (`r > 0.20 m`, drooping low), calibrate radial compensation with **--no-comp** across 4 radii using a known-height gauge (e.g. `z = 0.011` m):

1. **Anchor `sag_ref_r_m` (`0.20 m`) first:**
   ```bash
   docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.200 0.000 0.011 --pitch -90 --no-comp
   ```
   Tune `kinematics.base_height_m` and `shoulder_offset_x_m` until `dz = 0.0 mm` and `dx = 0.0 mm` at `r = 0.20 m`, and keep `sag_ref_r_m: 0.20`.
2. **Measure raw inner Z error (`r = 0.12 m`) and outer sag (`r = 0.30 m`, `0.40 m`):**
   ```bash
   docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.120 0.000 0.011 --pitch -90 --no-comp
   docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.300 0.000 0.011 --pitch -20 --no-comp
   docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.400 0.000 0.011 --pitch -20 --no-comp
   ```
   Use `w/s` (`dx`) and `u/n` (`dz`) until the closed tip sits cleanly on top of your `0.011 m` gauge at each radius, and note the reported `Adj from start: dx=...mm dz=...mm`.
3. **Compute the 3 piecewise slopes relative to `sag_ref_r_m = 0.20 m`:**
   - **`radial_sag_inner_m_per_m`** *(for `r < 0.20 m`)*:
     $$\text{slope}_{\text{inner}} = \frac{dz_{0.12}}{0.12 - 0.20}$$
     *(Example: if you had to jog `dz = -6.0 mm = -0.006 m`, `-0.006 / -0.08 = 0.075`.)*
   - **`radial_sag_m_per_m`** *(for `r >= 0.20 m`)*:
     $$\text{slope}_{\text{outer}} = \frac{dz_{0.40}}{0.40 - 0.20}$$
     *(Example: `+11.6 mm` lift needed at `0.40 m` -> `+0.0116 / +0.20 = 0.058`.)*
   - **`radial_reach_comp_m_per_m`** *(for `r >= 0.20 m`)*:
     $$\text{slope}_{r} = \frac{dx_{0.40}}{0.40 - 0.20}$$
     *(Example: `+3.0 mm` outward extension needed at `0.40 m` -> `+0.003 / +0.20 = 0.015`.)*
4. **Update [config/hardware.yaml](config/hardware.yaml) and re-check *without* `--no-comp`:**
   Ensure `kinematics.min_z_m` (`-0.009`) gives headroom below `0.000 m` for the negative inner-zone offset, then re-run `0.12`, `0.20`, `0.30`, and `0.40 m` without `--no-comp` — `dz` and `dx` should read `~0.0 mm` across the entire mat.

---

## Step 7 — Wrist Camera Visual-Servo Calibration (`-90°` & `-20°`)

- [ ] **7.1 Calibrate `-90°` top-down wrist servo profile (`workspace.wrist_servo`)**
  ```bash
  docker compose run --rm robot-tools python3 scripts/calibrate_mat.py --calibrate-wrist --pitch -90
  ```
  - Place a bright mini marshmallow directly under the closed gripper tip when prompted.
  - Inspect `data/wrist_calib_ref.jpg`, `data/wrist_calib_x.jpg`, `data/wrist_calib_y.jpg`, check `abs(dot) < 0.45`, and update `pinch_uv`, `mm_per_px`, `u_axis_to_grip`, `v_axis_to_grip` under `workspace.wrist_servo` in [config/hardware.yaml](config/hardware.yaml).
  - *(Fixed-jaw clearance rule: shift `pinch_uv[0]` toward the open moving jaw so the fixed jaw descends beside the marshmallow rather than on top of it.)*
- [ ] **7.2 Calibrate `-20°` outer-reach wrist servo profile (`workspace.wrist_servo.pitched_20`) *(optional)***
  ```bash
  docker compose run --rm robot-tools python3 scripts/calibrate_mat.py --calibrate-wrist --pitch -20
  ```
  Place the target under the closed tip; the script automatically shifts `pinch_uv` into the TPU gripping pocket (`workspace.pitched_reach.grip_pocket_inset_m: 0.0152`, `~14.3 mm` along `+R`) so the jaw tips extend cleanly around the treat. `pitched_20.enabled: true` runs bright-mode marshmallow centering (`nudge_item_types: ["marshmallow"]`) at `-20°` as well as `-90°`; `fixed_jaw_clearance_m: 0.012` (`+Y_grip` non-moving jaw clearance) applies to **both `-90°` and `-20°`** mat picks, while non-marshmallows (`rigid_object`, `sugar_cube`) skip wrist centering and add `+3 mm` along `+R` (`item_pick_radial_offset_m: 0.003`).

---

## Step 8 — Cup Height & End-to-End Verification

- [ ] **8.1 Check default fallback cup rim height & dynamic cup height clearances**
  Gemini estimates `cup_height_mm` dynamically for parallax + transit; measure your fallback cup rim height in meters (e.g. `0.078`), update `workspace.cup_rim_z_m`, and verify `cup_drop_clearance_m` (`0.014` m) and `cup_transit_clearance_m` (`0.035` m).
- [ ] **8.2 Dry/pre-grasp Gemini pointing check**
  ```bash
  docker compose run --rm robot-tools python3 scripts/test_gemini_point.py --move-pregrasp
  ```
  Inspect `data/gemini_points_debug.png` and verify the arm hovers centered cleanly above the marshmallow.
- [ ] **8.3 Live pick & cup drop test in BOTH zones**
  Test one pick inside **`r <= 0.24 m` (`-90°`)** and one pick inside **`r = 0.26–0.38 m` (`-20°`)**:
  ```bash
  printf "put a marshmallow in the cup\nquit\n" | docker compose run --rm -T robot-tools python3 -m src.main --mode cli
  ```
  Check `data/last_plan_debug.png`, `data/wrist_servo_debug.jpg`, `data/wrist_servo_trim_debug.jpg`, and `data/wrist_pocket_debug.jpg` if anything misses.
- [ ] **8.4 Run unit test suite before voice/production run**
  ```bash
  docker compose run --rm --no-deps robot-tools pytest -v
  ```

---

## Verification

Use these standalone checks anytime after moving the mat, bumping a camera, or adjusting [config/hardware.yaml](config/hardware.yaml) to confirm every subsystem agrees:

- [ ] **Overhead Marshmallow Coordinate Check (`0` arm motion, no cup needed)**
  Place a marshmallow on a known printed `(x, y)` tick (e.g., `(0.200, 0.000)` or `(0.100, -0.173)`) and compare printed coordinates against Gemini + undistorted homography + parallax:
  ```bash
  docker compose run --rm robot-tools python3 scripts/locate_marshmallow.py --loop
  ```
  Verify reported `(x, y, z)` matches the printed tick (`±3–5 mm`) and inspect `data/locate_marshmallow_debug.png`. *(Supports `--item marshmallow|sugar_cube|rigid_object` and `--image <path>`.)*

- [ ] **Arm IK / FK Alignment Against Printed Mat Ticks (`-90°` & `-20°`)**
  Send the closed tip over any printed `(x, y)` coordinate and confirm `dx ≈ 0, dy ≈ 0, dz ≈ 0`:
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.200 0.000 0.015 --pitch -90
  docker compose run --rm robot-tools python3 scripts/check_joints.py --xyz 0.300 0.000 0.015 --pitch -20
  ```

- [ ] **Camera-to-Arm Marker Cross-Check**
  Move the closed gripper tip directly over an ArUco marker center (`1–6`) from camera homography (`--source auto`/`camera`) to verify camera-to-arm registration:
  ```bash
  docker compose run --rm robot-tools python3 scripts/calibrate_mat.py --verify-marker 1
  ```

- [ ] **Gemini Full Plan & Pre-Grasp Hover Check (with cup)**
  Capture an overhead frame, solve pick + cup trajectories, and pause `PRE_GRASP` above the target without descending (`data/gemini_points_debug.png`):
  ```bash
  docker compose run --rm robot-tools python3 scripts/test_gemini_point.py --move-pregrasp
  ```

- [ ] **Servo Wrap, Voltage & PID Health Audit**
  Verify all 6 joints report `[OK]` with clean encoder wrap margins, supply voltage, and EEPROM PID gains:
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py
  docker compose run --rm robot-tools python3 scripts/check_joints.py --pid
  ```

- [ ] **Gripper Contact Profile Sanity Check**
  Verify STS3215 load/current baseline vs. stall trigger before running Toy Mode or hard items:
  ```bash
  docker compose run --rm robot-tools python3 scripts/check_joints.py --test-grip
  ```

- [ ] **End-to-End Live CLI Pick & Wrist-Debug Review**
  Test one pick in the **`90` / `90/20` zones (`-90°`)** and one in the **`20` zone (`-20°`)**:
  ```bash
  printf "put a marshmallow in the cup\nquit\n" | docker compose run --rm -T robot-tools python3 -m src.main --mode cli
  ```
  Confirm `data/last_plan_debug.png` dots center cleanly, `data/wrist_servo_trim_debug.jpg` aligns `+` onto the treat, and `data/wrist_pocket_debug.jpg` reports `HOLD` for marshmallows (`pocket_fill_threshold: 0.14` in bright mode; non-marshmallows use `non_marshmallow_grip_check_logic: "none"`).

- [ ] **Offline Software & Vision Regression Suite**
  ```bash
  docker compose run --rm --no-deps robot-tools pytest -v
  ```
