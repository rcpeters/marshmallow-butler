# Camera Setup Guide (`Mr. S More` / SO-101 + VENTUNO Q)

Good camera geometry is the single biggest factor in millimeter-accurate picks, clean ArUco detection, and reliable cup-rim centering with `gemini-4-hydrogen`.

---

## 1. Practical Camera Placement

| Parameter | Recommended Target | Why It Matters |
| :--- | :--- | :--- |
| **Mounting Position (`X_cam, Y_cam`)** | **Directly above the arm base (`X_cam ≈ 0.00 m, Y_cam ≈ 0.00 m`)** | Easy rigid pole/stand mount behind the workspace; keeps the camera out of the arm's vertical sweep |
| **Forward Tilt Angle** | **`~15°` forward tilt** (`75°` down from horizontal) toward `+X` | Aiming `15°` forward from `X = 0.00 m` at `0.55–0.75 m` height centers the view onto `x ≈ 0.15–0.20 m` (middle of the red `+X` zone), shows object side height for `estimated_height_mm`, and still sees inside the cup |
| **Height (`Z_cam`)** | **`0.55 – 0.75 m` (`55 – 75 cm`)** above the mat | Frames all 4 `WORKSPACE_PRINT.pdf` markers (`~66 × 28 cm` total span including quiet borders) with margin, keeps cup-rim parallax gentle (`z_cup / Z_cam ≈ 12–16%`), and clears the arm at rest/transit |
| **Rigidity** | **Rigid clamp/arm fixed to the table** | Any camera bump shifts the homography; never mount on a wobbly monitor stand or loose tripod arm |
| **Mat Clearance** | **Unobstructed view of ArUco `ID 1–4`** | Ensure `arm.home_pose_deg`, USB cables, and the cup never shadow or cover the 4 corner markers |

> **Height Note (`0.45 m` vs `0.55–0.75 m`):** Standard `~65–70°` horizontal-FOV webcams at `0.45 m` only see `~40–50 cm` across at table height, which can clip the outer `ID 1` / `ID 2` markers (`y = ±0.30 m`) on `WORKSPACE_PRINT.pdf`. Unless you use a wide-angle lens (`>= 85°` HFOV), raise the overhead camera to **`0.55–0.75 m`** so all 4 markers sit comfortably inside the `1280×720` frame.

### Measure `aruco.camera_position_m` Accurately
Our height-parallax math in [src/skills/calibration.py](file:///c:/Users/info/Documents/git/so101-ventuno-q/src/skills/calibration.py#L25-L47) scales elevated points (`cup_rim_z_m` and `z_visual`) toward the camera **pinhole position** `(X_cam, Y_cam)` by factor `1 - (z / Z_cam)`. *(Even with a `15°` forward tilt, `(X_cam, Y_cam)` is still where the lens physically hangs — **`~[0.00, 0.00, Z_cam]`** — not where the center pixel lands on the table!)*

1. Drop a plumb line (or look straight down) from the overhead camera lens center to the mat.
2. Measure `[X_cam, Y_cam, Z_cam]` in **meters** relative to **`SHOULDER_PAN CENTER (0, 0)`** (`+X` forward into workspace, `+Y` left, `+Z` up from the mat surface).
3. Update `aruco.camera_position_m` in [config/hardware.yaml](file:///c:/Users/info/Documents/git/so101-ventuno-q/config/hardware.yaml#L143) before running mat calibration.

---

## 2. Lighting, Exposure & Capture Settings

- **Capture format ([config/hardware.yaml](file:///c:/Users/info/Documents/git/so101-ventuno-q/config/hardware.yaml#L118-L124)):**
  - Overhead: **`1280 × 720` MJPG @ 30 FPS** (`warmup_frames: 5`)
  - MJPG avoids saturating USB 2.0 hub bandwidth while keeping `4.5 cm` `DICT_4X4_50` markers and `15 mm` mini marshmallows sharp (`~1.5–2 px/mm`).
- **Diffuse, glare-free lighting:**
  - Avoid harsh overhead spotlights that create glossy white reflections on printed ink, cups, or plastic toys.
  - Matte paper (`WORKSPACE_PRINT.pdf`) + even room lighting preserves sharp contrast between white marshmallows, the red / pink `+X` safe zones, and black ArUco borders.
- **Keep marker borders clean:**
  - Never crop away the `0.6 cm` white quiet zone printed around `ID 1–4` — OpenCV's ArUco detector requires a solid white border around each black square.
- **Lock focus / exposure if supported:**
  - If your overhead webcam supports manual focus (`v4l2-ctl --list-ctrls`), disabling continuous autofocus stops the image from briefly blurring when the arm sweeps underneath.

---

## 3. Wrist Camera Setup

- **Mounting:** Attach rigidly just behind the gripper mount pointing slightly downward between the compliant TPU jaws so both jaw tips stay visible at the bottom edge of the `640×480` MJPG view.
- **Cable routing:** Leave a smooth, strain-relieved loop along the forearm so `wrist_roll` (`[-40°, +140°]` in Toy Mode) and `wrist_flex` never tug the USB connector or snag on the cup.
- **USB bandwidth:** Plug the **`1280×720` overhead webcam** into a **direct VENTUNO Q USB 3.0 port** when possible, and put the `640×480` wrist camera, SO-101 serial adapter, and audio devices on a **powered USB 3.0 hub**.

---

## 4. Reboot-Safe Device Pinning & Verification

USB `/dev/video*` numbers can swap across reboots (swapping overhead and wrist feeds silently). Always pin persistent `/dev/v4l/by-id/` symlinks in `.env`:

1. List camera symlinks on the VENTUNO Q:
   ```bash
   ls -la /dev/v4l/by-id/
   ```
2. Set the `-video-index0` node for each camera in `.env` (see [.env.example](file:///c:/Users/info/Documents/git/so101-ventuno-q/.env.example#L8-L10)):
   ```env
   CAM_OVERHEAD_DEVICE=/dev/v4l/by-id/<your-overhead-cam>-video-index0
   CAM_WRIST_DEVICE=/dev/v4l/by-id/<your-wrist-cam>-video-index0
   ```
3. Verify both frames & calibrate the mat:
   ```bash
   docker compose run --rm robot-tools python3 scripts/calibrate_mat.py --arm-calibrate
   docker compose run --rm robot-tools python3 scripts/test_gemini_point.py --move-pregrasp
   ```
   Inspect `data/calibration_debug.png` and `data/gemini_points_debug.png` to confirm all 4 markers (`1–4`) detect cleanly, the image is crisp and evenly lit, and the overhead view captures the entire working area.
