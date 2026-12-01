# SO-101 Two-Angle Picking, Radial Mat & Micro-Jog Strategy

> **Status:** Design Specification (ready for implementation — no code changes applied yet)  
> **Scope:** Strictly two-angle picking & cup dropping (`-90°` / `-20°`), pure `-Z` Cartesian final descent, `-20°` wrist-servo calibration, `10 cm × 30°` polar-tick workspace mat, and `scripts/check_joints.py --xyz` micro-jog calibration utility.

---

## 1. Two-Angle Trajectory Strategy (`-90°` and `-20°`)

### Core Rule (Applied to Both Pick and Cup Drop)
Eliminate intermediate variable pitch sweeps (`-85°..-25°` / `-35°`) so arm sag, wrist camera geometry, and gripper tip kinematics only need to be characterized at **two fixed pitch angles**:
1. **Primary (`-90.0°`):** Vertical top-down orientation. Attempt this **first** for every pick stage and cup-drop stage.
2. **Extended Fallback (`-20.0°`):** Shallow forward reach (`wrist_roll = 0.0°` so jaws open horizontally left/right and the underside wrist camera stays beneath the wrist). Switch cleanly to `-20.0°` if **any** waypoint in that stage (`PRE_GRASP`, sub-descent, `GRASP`, `LIFT_VERTICAL`, or cup waypoints) fails IK or hardware/software joint limits at `-90.0°` (with optional radial cutoff guard around `r ≈ 0.24 m`).

### Verified SO-101 IK Envelope (Current `config/hardware.yaml` Kinematics & Joint Limits)
| Stage / Height | `-90.0°` Valid Reach `r` | `-20.0°` Valid Reach `r` (`min_wrist_z >= 0.055 m`) | Notes |
| :--- | :--- | :--- | :--- |
| **Tabletop Pick** (`z = 0.012 m`, `PRE_GRASP dz = +0.045..0.065 m`) | `0.12 m` – `0.24 m` | `0.24 m` – `0.42 m` | Clean overlap at `r = 0.24 m`; zero dead zone. |
| **Cup Drop** (`z_drop = 0.106 m`, `z_transit = 0.115 m`, `rim = 0.078 m`) | `<= 0.20 m` (up to `z = 0.105 m`; `-90°` fails `z = 0.115 m`) | `0.22 m` – `0.38+ m` | When cup `z_transit = 0.115 m` fails `-90°`, cup stage switches cleanly to `-20°`. |

> [!IMPORTANT]
> **Cross-Angle Handoff Safety (`-90°` Pick ↔ `-20°` Cup Drop or vice versa):**  
> Never interpolate pitch close to the tabletop or cup rim. Complete `LIFT_VERTICAL` and `LIFT_CLEAR` to safe high clearance (`transit_z_m`) **before** changing wrist pitch toward `TRANSIT_OVER_CUP`, and retract high (`RETRACT_ABOVE_CUP`) **before** returning home.

---

## 2. Pure `-Z` Final Descent & Dual-Angle Wrist Servo

### Zero-Horizontal-Push Final Approach (`-90°` and `-20°`)
Previously, pitched picks backed up horizontally (`approach_back_m: 0.045`) and slid forward/down diagonally (`(px, py, pz)`), which pushed lightweight items like mini marshmallows if radial reach or sag was slightly off. Under the new strategy:
1. **Vertical Pre-Grasp Alignment:** Move directly above the target at `(px, py, pz + dz)` (`dz ≈ 0.045–0.055 m` at fixed stage pitch `-90°` or `-20°`) **before** final descent.
2. **Cartesian `-Z` Sub-Waypoints:** Instead of a single long joint-space move from `PRE_GRASP` to `DESCEND_TO_ITEM` (whose joint interpolation arcs slightly in `X`/`Y`), subdivide the vertical descent into small Cartesian steps (`~0.005–0.010 m` in `Z`) solved via `solve_ik(px, py, z_i, pitch_deg=stage_pitch)`:
   - Tip `(x, y)` stays locked over `(px, py)` throughout the drop.
   - Jaw tips drop straight down along `-Z` around the marshmallow without pushing it away.
3. **Pure `+Z` Lift:** Execute `LIFT_VERTICAL` back up to `(px, py, pz + dz)` (subdivided `+Z` steps or short vertical step) before any lateral transit toward the cup.

### Dual-Profile `wrist_servo` (`-90°` and `-20°`)
Keep closed-loop wrist centering enabled for **both** pick angles by storing two independent calibration profiles in `config/hardware.yaml` under `workspace.wrist_servo`:
- **Default (`-90°`):** Existing top-down calibration (`pinch_uv`, `mm_per_px`, `u_axis_to_grip`, `v_axis_to_grip`, `roi_radius_px`).
- **`pitched_20` (`-20°`):** Dedicated `-20°` calibration block (calibrated at `PRE_GRASP` `z = pz + dz` with `-20°` pitch via `scripts/calibrate_mat.py --calibrate-wrist --pitch -20`):
  - Captures the forward-tilted wrist camera perspective and pixel-to-grip Jacobian (`u_axis_to_grip`, `v_axis_to_grip`, `mm_per_px`) specific to `-20°`.
  - Runs the same `PRE_GRASP` centering pass(es) strictly in the horizontal `(x, y)` plane while holding pitch `-20°` and hover `z = pz + dz`, **before** starting the Cartesian `-Z` descent.

---

## 3. Radial Polar-Tick Workspace Mat (`scripts/generate_workspace_print.py`)

Keep the existing structural features:
- **6 ArUco markers (`ID 1–6`)** on the outer borders (with occlusion-tolerant `4+` marker homography fit).
- **1:1 CAD SO-101 base footprint** around Motor 1 pan horn `(0, 0)`, concentric horn alignment rings (`20/15/10/5 mm`), and **10.0 cm scale check ruler**.
- **Updated two-angle zone boundaries:** inner `-90°` pick/cup zone vs. outer `-20°` pick/cup zone matching the new IK envelope.

### New Light-Grey Radial Rays & `10 cm` Labeled `(x, y)` Ticks
Overlay crisp, thin **light-grey** (`~0.72` RGB) polar reference geometry originating from `(0, 0)`:
- **7 Radial Rays:** `0°` (`+X` straight ahead), `+30°`, `+60°`, `+90°` (left `+Y`), and `-30°`, `-60°`, `-90°` (right `-Y`), with angle labels (`0°`, `±30°`, `±60°`, `±90°`) along the outer boundary.
- **Concentric `10 cm` Arcs & Tick Marks:** Marks at `r = 0.10, 0.20, 0.30, 0.40 m` (plus `0.50 m` where inside sheet bounds) along every `30°` ray, each with a small perpendicular cross-tick and base-frame **`(x, y)` label in meters** (e.g., `20cm: (0.173,+0.100)`):

| Radius `r` | `0°` (`+X`) | `±30°` | `±60°` | `±90°` (`±Y`) |
| :--- | :--- | :--- | :--- | :--- |
| **`0.10 m`** | `(0.100, +0.000)` | `(0.087, ±0.050)` | `(0.050, ±0.087)` | `(0.000, ±0.100)` |
| **`0.20 m`** | `(0.200, +0.000)` | `(0.173, ±0.100)` | `(0.100, ±0.173)` | `(0.000, ±0.200)` |
| **`0.30 m`** | `(0.300, +0.000)` | `(0.260, ±0.150)` | `(0.150, ±0.260)` | `(0.000, ±0.300)` |
| **`0.40 m`** | `(0.400, +0.000)` | `(0.346, ±0.200)` | `(0.200, ±0.346)` | *(off 38.1 cm half-width)* |

*(Values above are exact `x = r * cos(θ)`, `y = r * sin(θ)` meters in SO-101 base frame where `+x` is forward and `+y` is left.)*

---

## 4. XYZ Move & Micro-Jog CLI in `scripts/check_joints.py`

Add a `--xyz X Y Z` mode directly to [scripts/check_joints.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/scripts/check_joints.py):

### CLI Signature
```bash
docker compose run --rm robot-tools python3 scripts/check_joints.py \
  --xyz 0.260 0.150 0.015 [--pitch auto|-90|-20] [--step 0.001] [--gripper 30]
```
- **`--xyz X Y Z`**: Initial target position in meters in SO-101 base frame.
- **`--pitch {auto,-90,-20}`** *(default `auto`)*: Uses the two-angle rule (`-90°` first, `-20°` fallback), or locks strictly to `-90` / `-20`.
- **`--step`** *(default `0.001` m = `1 mm`)*: Initial jog increment in meters.
- **`--gripper`** *(default `0.0` closed tip for pointer accuracy)*: Initial gripper opening percentage (`0–100%`).

### Motion & Telemetry Output
1. **Safe Initial Move:** Reads current pose, lifts vertically clear above `transit_z_m`, pans/translates above `(X, Y)`, and descends along `-Z` to `(X, Y, Z)` at the selected pitch (`-90°` or `-20°`).
2. **Readout Printed After Initial Move & Every Step:**
   - **Requested Position:** `req=(X, Y, Z) m`, `r=... m`, `theta=... deg`, `pitch=... deg`, `step=... m`
   - **Cumulative Adjustment from Initial Target:** `offset=(dx, dy, dz) mm`
   - **Encoder FK Position:** `fk=(fx, fy, fz) m`
   - **All 6 Servo Angles & Ticks:** table showing `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` with both **commanded `deg`/`%`** and **live encoder `deg`/`%` + raw tick (`0..4095`)**.

### Interactive Controls
| Key / Input | Action |
| :--- | :--- |
| `w` / `s` | Move `+X` / `-X` by current step (`0.001` m default) |
| `a` / `d` | Move `+Y` / `-Y` by current step |
| `u` / `n` | Move `+Z` / `-Z` by current step |
| `1` / `5` / `10` | Toggle step size between **`0.001` m (1 mm)**, **`0.005` m (5 mm)**, and **`0.010` m (1 cm)** |
| `p` | Toggle pitch mode between `-90°` and `-20°` (checks IK limits first) |
| `g <pct>` / `o` / `c` | Set gripper opening `%` (e.g., `g 30`, `o` open, `c` close) |
| `<x> <y> <z>` | Jump cleanly (safe lift + lateral + `-Z` descent) to new absolute `(X, Y, Z)` meters |
| `h` / `q` | Safe lift, return arm to `home_pose_deg`, and disconnect |

---

## 5. Calibration & Verification Workflow (Once Implemented)

1. **Print & Mount New Mat:** Regenerate `data/WORKSPACE_PRINT.pdf` (`--rows 3 --update-config`), print at 100% scale, verify the `10.0 cm` ruler, align Motor 1 pan horn on `(0, 0)`, and tape down outside reach zones.
2. **Refresh Homography:** Run `scripts/calibrate_mat.py` so `config/calibration.yaml` solves the 6-marker transform (`1–6`).
3. **Audit `-90°` & `-20°` Kinematics at `10 cm × 30°` Ticks (`check_joints.py --xyz`):**
   - Command points across `-90°` (`r = 0.10, 0.20 m`) and `-20°` (`r = 0.30, 0.40 m`) along `0°, ±30°, ±60°` using `z = 0.010–0.015 m`, then step in `0.001 m` (`1 mm`) increments until the tip touches the printed `(x, y)` tick center cleanly off the mat.
   - Use the observed `(dx, dy, dz)` offsets and `fk` printouts to dial in `kinematics.base_height_m`, `shoulder_offset_x_m`, and `-20°` radial sag compensation in `config/hardware.yaml`.
4. **Calibrate Wrist Servo Profiles:** Run wrist calibration for **both** `-90°` and `-20°` (`pitched_20`), verifying `PRE_GRASP` centers targets prior to the Cartesian `-Z` descent.
5. **Run Full Test & Live Drop Check:** Verify `pytest` unit tests (including two-angle stage planner, Cartesian `-Z` sub-steps, `-20°` wrist servo selection, and 10 cm / 30° mat geometry) followed by live cocoa picks at both `r ≈ 0.18 m` (`-90°`) and `r ≈ 0.32 m` (`-20°`).

---

## 6. Planned Implementation File Map *(Deferred Until Approved)*
- [src/skills/ik_controller.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/src/skills/ik_controller.py): Two-angle (`-90°` / `-20°`) solver for pick & cup stages, Cartesian `-Z` / `+Z` waypoint subdivision, and cross-angle high-clearance transit transitions.
- [src/skills/wrist_vision.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/src/skills/wrist_vision.py) & [src/main.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/src/main.py): Select `wrist_servo` (`-90°`) vs `wrist_servo.pitched_20` (`-20°`) based on `pick_pitch_deg` and enable closed-loop centering for `-20°` picks.
- [scripts/calibrate_mat.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/scripts/calibrate_mat.py): Add `--pitch {-90,-20}` support to `--calibrate-wrist` to calibrate `pitched_20`.
- [scripts/generate_workspace_print.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/scripts/generate_workspace_print.py): Render light-grey `0°, ±30°, ±60°, ±90°` radial rays, `10 cm` concentric arcs/ticks with `(x, y)` meter labels, and updated `-90°`/`-20°` reach overlays.
- [scripts/check_joints.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/scripts/check_joints.py): Add `--xyz X Y Z` interactive positioning & `0.001 / 0.005 / 0.010 m` jog loop printing requested/FK XYZ and all 6 servo angles/ticks.
- [config/hardware.yaml](file:///c:/Users/info/Documents/git/so101-ventuno-q/config/hardware.yaml) & `tests/`: Add two-angle / `pitched_20` config keys and corresponding unit tests.
