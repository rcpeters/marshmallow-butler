# Camera Setup Guide (`Mr. S More` / SO-101 + VENTUNO Q)

Good camera geometry is the single biggest factor in millimeter-accurate picks, clean ArUco detection, and reliable cup-rim centering with `gemini-4-hydrogen`.

---

## 1. Practical Camera Placement

| Parameter | Recommended Target | Why It Matters |
| :--- | :--- | :--- |
| **Mounting Position (`X_cam, Y_cam`)** | **Directly above the arm base (`X_cam ≈ 0.00 m, Y_cam ≈ 0.00 m`)** | Easy rigid pole/stand mount behind the workspace; keeps the camera out of the arm's vertical sweep |
| **Forward Tilt Angle** | **`~15°` forward tilt** (`75°` down from horizontal) toward `+X` | Aiming `15°` forward from `X = 0.00 m` at `0.55–0.75 m` height centers the view onto `x ≈ 0.15–0.20 m` (middle of the Green/Red `+X` zones), shows object side height for `estimated_height_mm` / `cup_height_mm`, and still sees inside the cup |
| **Height (`Z_cam`)** | **`0.55 – 0.75 m` (`55 – 75 cm`)** above the mat | Frames the `6` `WORKSPACE_PRINT.pdf` markers (`ID 1–6`, `3x3` outer borders) with margin, keeps cup-rim parallax gentle (`z_cup / Z_cam ≈ 12–16%`), and clears the arm at rest/transit |
| **Rigidity** | **Rigid clamp/arm fixed to the table** | Any camera bump shifts the homography; never mount on a wobbly monitor stand or loose tripod arm |
| **Mat Clearance** | **Unobstructed view of ArUco `ID 1–6` (`4+` min)** | Ensure `arm.home_pose_deg`, USB cables, and the cup never cover markers simultaneously (at least 4 unobstructed markers fit homography cleanly) |

> **Height Note (`0.45 m` vs `0.55–0.75 m`):** Standard `~65–70°` horizontal-FOV webcams at `0.45 m` only see `~40–50 cm` across at table height, which can clip outer side markers (`ID 1` / `ID 2` at `y = ±0.30 m`, `ID 5` / `ID 6` at `y = ±0.34 m`) on `WORKSPACE_PRINT.pdf`. Unless you use a wide-angle lens (`>= 85°` HFOV), raise the overhead camera to **`0.55–0.75 m`** so the full workspace and markers sit comfortably inside the `1280×720` frame.

### Measure `aruco.camera_position_m` Accurately
Our height-parallax math in [src/skills/calibration.py](src/skills/calibration.py) scales elevated points (`cup_height_mm` / `cup_rim_z_m` and `z_visual`) toward the camera **pinhole position** `(X_cam, Y_cam)` by factor `1 - (z / Z_cam)`. *(Even with a `15°` forward tilt, `(X_cam, Y_cam)` is still where the lens physically hangs — **`~[0.00, 0.00, Z_cam]`** — not where the center pixel lands on the table!)*

1. Drop a plumb line (or look straight down) from the overhead camera lens center to the mat.
2. Measure `[X_cam, Y_cam, Z_cam]` in **meters** relative to **`SHOULDER_PAN CENTER (0, 0)`** (`+X` forward into workspace, `+Y` left, `+Z` up from the mat surface).
3. Update `aruco.camera_position_m` in [config/hardware.yaml](config/hardware.yaml) before running mat calibration. With `aruco.auto_recalibrate: true`, overhead lens-cover passes automatically refresh the homography if the camera is slightly bumped.

---

## 2. Lighting, Exposure & Capture Settings

- **Capture format ([config/hardware.yaml](config/hardware.yaml)):**
  - Overhead: **`1280 × 720` MJPG @ 30 FPS** (`warmup_frames: 12`)
  - Wrist: **`640 × 480` MJPG @ 30 FPS** (`warmup_frames: 5`)
  - MJPG avoids saturating USB 2.0 hub bandwidth while keeping `4.5 cm` `DICT_4X4_50` markers and `15 mm` mini marshmallows sharp (`~1.5–2 px/mm`).
- **Diffuse, glare-free lighting & low-light tuning:**
  - Avoid harsh overhead spotlights that create glossy white reflections on printed ink, cups, or plastic toys.
  - Matte paper (`WORKSPACE_PRINT.pdf`) + even room lighting preserves sharp contrast between white marshmallows, the dark green **`90` / `90/20` / `20` `+X` reach zones** (`#162619` / `#1d2d1f` / `#233224`, with `#462020` `< 12 cm`, `> 42 cm`, and `-X` out-of-bounds margins), and pure black-on-white ArUco markers.
  - For dim evening lighting, `cameras.wrist.v4l2_controls` enables `auto_exposure: 3`, `exposure_dynamic_framerate: 1`, and `power_line_frequency: 2`, while `cameras.lens_cover_check.max_dark_std: 6.5` prevents shadowed low-light wrist scenes from false-triggering `dark_cap` without weakening physical cap detection.
- **Keep marker borders clean & uncolored:**
  - Never crop away or tint the `0.6 cm` pure-white quiet zone printed around `ID 1–6` — OpenCV's grayscale `ArucoDetector` relies on maximum black-to-white luminance contrast for sub-pixel corner accuracy.
- **Lock focus / exposure if supported:**
  - If your overhead webcam supports manual focus (`v4l2-ctl --list-ctrls`), disabling continuous autofocus stops the image from briefly blurring when the arm sweeps underneath.

---

## 3. Wrist Camera Setup

- **Mounting:** Attach rigidly just behind the gripper mount pointing slightly downward between the compliant TPU jaws so both jaw tips stay visible in the `640×480` MJPG view.
- **Dual-Angle Profiles (`-90°` & `-20°`):** Calibrate both `workspace.wrist_servo` (`--pitch -90` at `(0.200, 0)`) and `workspace.wrist_servo.pitched_20` (`--pitch -20` at `(0.300, 0)`) via `scripts/calibrate_mat.py --calibrate-wrist` (see [CALIBRATION.md](CALIBRATION.md)). Wrist vision applies a bright/low-chroma treat guard for marshmallows (`nudge_item_types` / `verify_pocket_item_types: ["marshmallow"]`) so white treats stay locked cleanly across colored mat seams.
- **Cable routing:** Leave a smooth, strain-relieved loop along the forearm so `wrist_roll` (`[-40°, +140°]`) and `wrist_flex` never tug the USB connector or snag on the cup.
- **USB bandwidth:** Plug the **`1280×720` overhead webcam** into a **direct VENTUNO Q USB 3.0 port** when possible, and put the `640×480` wrist camera, SO-101 serial adapter, and audio devices on a **powered USB 3.0 hub**.

---

## 4. Reboot-Safe Device Pinning & Verification

USB `/dev/video*` numbers can swap across reboots (swapping overhead and wrist feeds silently). Always pin persistent `/dev/v4l/by-id/` symlinks in `.env`:

1. List camera symlinks on the VENTUNO Q:
   ```bash
   ls -la /dev/v4l/by-id/
   ```
2. Set the `-video-index0` node for each camera in `.env` (see [.env.example](.env.example)):
   ```env
   CAM_OVERHEAD_DEVICE=/dev/v4l/by-id/<your-overhead-cam>-video-index0
   CAM_WRIST_DEVICE=/dev/v4l/by-id/<your-wrist-cam>-video-index0
   ```
3. Verify both frames & calibrate the mat:
   ```bash
   docker compose run --rm robot-tools python3 scripts/calibrate_mat.py --arm-calibrate
   docker compose run --rm robot-tools python3 scripts/test_gemini_point.py --move-pregrasp
   ```
   Inspect `data/calibration_debug.png` and `data/gemini_points_debug.png` to confirm markers (`1–6`, `4+` minimum) detect cleanly, the image is crisp and evenly lit, and the overhead view captures the entire working area.
