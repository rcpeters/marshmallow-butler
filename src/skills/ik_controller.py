"""SO-101 6-DOF inverse kinematics and cup-safe pick-and-drop trajectory planner."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


@dataclass(frozen=True)
class Waypoint:
    """Single joint-space waypoint with optional duration override."""

    label: str
    joints_deg: dict[str, float]
    duration_s: float | None = None


@dataclass(frozen=True)
class SafePickDropPlan:
    """Solved pick-and-drop waypoints plus resolved gripper pitch angles."""

    waypoints: list[Waypoint]
    pick_pitch_deg: float
    cup_pitch_deg: float
    wrist_roll_deg: float
    detour_applied: bool = False
    min_cup_clearance_m: float | None = None


@dataclass(frozen=True)
class ArmLinkGeometry:
    """World 3D joint positions and dorsal wrist-camera center computed from forward kinematics."""

    shoulder: tuple[float, float, float]
    elbow: tuple[float, float, float]
    wrist: tuple[float, float, float]
    tip: tuple[float, float, float]
    camera: tuple[float, float, float]


DEFAULT_JOINT_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-95.0, 95.0),
    "elbow_flex": (-100.0, 181.0),
    "wrist_flex": (-100.0, 110.0),
    "wrist_roll": (-150.0, 150.0),
    "gripper": (0.0, 100.0),
}


def parse_joint_limits(arm_cfg: dict[str, Any] | None) -> dict[str, tuple[float, float]]:
    """Extract normalized `(lo, hi)` joint limit bounds in degrees from `arm` config."""
    raw = (arm_cfg or {}).get("joint_limits_deg") or {}
    limits = dict(DEFAULT_JOINT_LIMITS_DEG)
    for joint, bounds in raw.items():
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            limits[str(joint)] = (float(bounds[0]), float(bounds[1]))
    return limits


class SO101Kinematics:
    """6-DOF inverse kinematics solver for the SO-101 arm (top-down and pitched).

    Uses a deterministic closed-form geometric solver in the (r, z) vertical plane
    with configurable link lengths, joint signs, and zero-angle offsets so users can
    verify/tune alignment cleanly during Phase 3 dry-runs.
    """

    def __init__(self, kin_cfg: dict[str, Any]) -> None:
        self.base_height_m = float(kin_cfg["base_height_m"])
        self.shoulder_offset_x_m = float(kin_cfg["shoulder_offset_x_m"])
        self.upper_arm_m = float(kin_cfg["upper_arm_m"])
        self.forearm_m = float(kin_cfg["forearm_m"])
        self.wrist_to_tip_m = float(kin_cfg["wrist_to_tip_m"])
        self.r_min = float(kin_cfg["workspace_radius_min_m"])
        self.r_max = float(kin_cfg["workspace_radius_max_m"])
        self.min_z = float(kin_cfg["min_z_m"])
        self.dogleg_rad = math.radians(float(kin_cfg.get("upper_arm_dogleg_deg", 0.0)))

        signs = kin_cfg.get("joint_signs", {})
        offsets = kin_cfg.get("joint_offsets_deg", {})
        self.signs = {j: float(signs.get(j, 1.0)) for j in ARM_JOINTS}
        self.offsets = {j: float(offsets.get(j, 0.0)) for j in ARM_JOINTS}

    def solve_ik(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        gripper_pct: float,
        wrist_roll_deg: float = 0.0,
        pitch_deg: float = -90.0,
    ) -> dict[str, float]:
        """Solve joint angles (degrees) for a gripper pose at `(x, y, z)` and `pitch_deg` (-90 = straight down)."""
        if z_m < self.min_z:
            raise ValueError(f"Target z={z_m:.3f}m violates safety floor min_z={self.min_z:.3f}m.")

        radial_dist = math.hypot(x_m, y_m)
        if not (self.r_min <= radial_dist <= self.r_max):
            raise ValueError(
                f"Target radial distance {radial_dist:.3f}m outside safe workspace "
                f"[{self.r_min:.3f}, {self.r_max:.3f}]m."
            )

        pan_rad = math.atan2(y_m, x_m)
        pitch_rad = math.radians(float(pitch_deg))

        r = radial_dist - self.shoulder_offset_x_m - self.wrist_to_tip_m * math.cos(pitch_rad)
        if r < 0.01:
            raise ValueError(f"Wrist radial offset r={r:.3f}m too close to shoulder axle.")
        z_wrist = z_m - self.wrist_to_tip_m * math.sin(pitch_rad)
        dz = z_wrist - self.base_height_m

        l1, l2 = self.upper_arm_m, self.forearm_m
        d = math.hypot(r, dz)
        max_reach = l1 + l2 - 1e-4
        min_reach = abs(l1 - l2) + 1e-4
        if d > max_reach or d < min_reach:
            raise ValueError(
                f"Wrist target (r={r:.3f}m, dz={dz:.3f}m, d={d:.3f}m) out of link reach "
                f"[{min_reach:.3f}, {max_reach:.3f}]m."
            )

        cos_elbow = np.clip((d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0)
        elbow_rad = math.acos(float(cos_elbow))  # Elbow-up branch (forearm bends downward)

        alpha = math.atan2(dz, r)
        beta = math.atan2(l2 * math.sin(elbow_rad), l1 + l2 * math.cos(elbow_rad))
        theta1 = alpha + beta  # Upper arm elevation above +r horizontal
        theta2 = theta1 - elbow_rad  # Forearm elevation above +r horizontal

        # Raw physical angles relative to upright shoulder & desired gripper pitch.
        # Account for the SO-101 upper arm's built-in forward dog-leg bend when calibrated upright.
        raw_deg = {
            "shoulder_pan": math.degrees(pan_rad),
            "shoulder_lift": math.degrees((math.pi / 2.0) - theta1 - self.dogleg_rad),
            "elbow_flex": math.degrees(elbow_rad + self.dogleg_rad),
            "wrist_flex": math.degrees(theta2 - pitch_rad),
            "wrist_roll": wrist_roll_deg,
            "gripper": float(gripper_pct),
        }

        return {
            j: self.signs[j] * raw_deg[j] + self.offsets[j] if j != "gripper" else raw_deg[j]
            for j in ARM_JOINTS
        }

    def solve_topdown_ik(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        gripper_pct: float,
        wrist_roll_deg: float = 0.0,
    ) -> dict[str, float]:
        """Solve joint angles (degrees) for a vertical top-down gripper pose at (x, y, z)."""
        return self.solve_ik(
            x_m,
            y_m,
            z_m,
            gripper_pct=gripper_pct,
            wrist_roll_deg=wrist_roll_deg,
            pitch_deg=-90.0,
        )

    def solve_link_geometry(
        self,
        joints_deg: dict[str, float],
        *,
        cam_along_m: float = 0.045,
        cam_up_m: float = 0.035,
    ) -> ArmLinkGeometry:
        """Compute 3D positions of shoulder, elbow, wrist axle, jaw tip, and wrist camera."""
        raw_deg = {
            j: (float(joints_deg[j]) - self.offsets[j]) / self.signs[j]
            for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        }
        pan_rad = math.radians(raw_deg["shoulder_pan"])
        theta1 = (math.pi / 2.0) - math.radians(raw_deg["shoulder_lift"]) - self.dogleg_rad
        elbow_rad = math.radians(raw_deg["elbow_flex"]) - self.dogleg_rad
        theta2 = theta1 - elbow_rad
        theta3 = theta2 - math.radians(raw_deg["wrist_flex"])
        roll_rad = math.radians(raw_deg["wrist_roll"])

        cp, sp = math.cos(pan_rad), math.sin(pan_rad)

        def to_world(r: float, z: float) -> tuple[float, float, float]:
            return (r * cp, r * sp, z)

        r_sh, z_sh = self.shoulder_offset_x_m, self.base_height_m
        r_el = r_sh + self.upper_arm_m * math.cos(theta1)
        z_el = z_sh + self.upper_arm_m * math.sin(theta1)
        r_wr = r_el + self.forearm_m * math.cos(theta2)
        z_wr = z_el + self.forearm_m * math.sin(theta2)
        r_tip = r_wr + self.wrist_to_tip_m * math.cos(theta3)
        z_tip = z_wr + self.wrist_to_tip_m * math.sin(theta3)

        shoulder = to_world(r_sh, z_sh)
        elbow = to_world(r_el, z_el)
        wrist = to_world(r_wr, z_wr)
        tip = to_world(r_tip, z_tip)

        # Forward axis d along wrist->tip and dorsal normal n (rotated CW around d by raw wrist_roll)
        c3, s3 = math.cos(theta3), math.sin(theta3)
        d_vec = (c3 * cp, c3 * sp, s3)
        n0 = (-s3 * cp, -s3 * sp, c3)
        y_local = (sp, -cp, 0.0)
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        n_cam = (
            cr * n0[0] + sr * y_local[0],
            cr * n0[1] + sr * y_local[1],
            cr * n0[2] + sr * y_local[2],
        )
        camera = (
            wrist[0] + cam_along_m * d_vec[0] + cam_up_m * n_cam[0],
            wrist[1] + cam_along_m * d_vec[1] + cam_up_m * n_cam[1],
            wrist[2] + cam_along_m * d_vec[2] + cam_up_m * n_cam[2],
        )
        return ArmLinkGeometry(
            shoulder=shoulder,
            elbow=elbow,
            wrist=wrist,
            tip=tip,
            camera=camera,
        )

    def solve_fk(self, joints_deg: dict[str, float]) -> tuple[float, float, float]:
        """Compute gripper-tip (x, y, z) meters in the SO-101 base frame from joint angles."""
        return self.solve_link_geometry({**joints_deg, "wrist_roll": joints_deg.get("wrist_roll", 0.0)}).tip


def compute_close_pct_for_width(
    width_m: float,
    gripper_profiles: dict[str, Any],
    item_type: str,
) -> float:
    """Convert estimated object width (m) into target gripper close_pct (0..open_pct)."""
    max_jaw_width = float(gripper_profiles.get("max_jaw_width_m", 0.055))
    min_jaw_width = float(gripper_profiles.get("min_jaw_width_m", 0.0))
    open_pct = float(gripper_profiles["open_pct"])
    profile = gripper_profiles.get(item_type, {})
    default_close = float(profile.get("close_pct", 0.0))
    if max_jaw_width <= min_jaw_width:
        return default_close

    squeeze = float(profile.get("squeeze_margin_m", gripper_profiles.get("squeeze_margin_m", 0.006)))
    target_gap = max(min_jaw_width, float(width_m) - squeeze)
    pct = ((target_gap - min_jaw_width) / (max_jaw_width - min_jaw_width)) * 100.0
    return max(0.0, min(open_pct - 5.0, round(pct, 1)))


def compute_open_pct_for_width(
    width_m: float,
    gripper_profiles: dict[str, Any],
    clearance_m: float = 0.018,
    max_open_pct: float = 90.0,
) -> float:
    """Compute snug approach open_pct = width_m + clearance_m (never wider than max_open_pct)."""
    max_jaw_width = float(gripper_profiles.get("max_jaw_width_m", 0.055))
    min_jaw_width = float(gripper_profiles.get("min_jaw_width_m", 0.0))
    if max_jaw_width <= min_jaw_width:
        return float(max_open_pct)
    target_gap = float(width_m) + float(clearance_m)
    pct = ((target_gap - min_jaw_width) / (max_jaw_width - min_jaw_width)) * 100.0
    return max(20.0, min(float(max_open_pct), round(pct, 1)))


def compute_wrist_roll_deg(
    pinch_axis_world_rad: float,
    pick_xy: tuple[float, float],
    kin_cfg: dict[str, Any],
    toy_cfg: dict[str, Any],
) -> float:
    """Compute 180-deg symmetric wrist_roll_deg aligning jaws across pinch_axis_world_rad.

    Folds the servo target angle cleanly into `wrist_roll_window_deg` (default [-40, 140))
    so servo ID 5 avoids wrap/limit boundaries while still grabbing parallel objects cleanly.
    """
    pan_rad = math.atan2(pick_xy[1], pick_xy[0])
    rel_ccw_deg = math.degrees(pinch_axis_world_rad - pan_rad)
    zero_axis = str(toy_cfg.get("wrist_zero_pinch_axis", "y")).strip().lower()
    if zero_axis == "y":
        rel_ccw_deg -= 90.0

    # Solve raw CW convention used by SO101Kinematics, then fold target servo deg mod 180
    sign = float(kin_cfg.get("joint_signs", {}).get("wrist_roll", 1.0))
    offset = float(kin_cfg.get("joint_offsets_deg", {}).get("wrist_roll", 0.0))
    raw_cw_deg = -rel_ccw_deg
    target_deg = sign * raw_cw_deg + offset

    win = toy_cfg.get("wrist_roll_window_deg", [-40.0, 140.0])
    lo, hi = float(win[0]), float(win[1])
    while target_deg < lo:
        target_deg += 180.0
    while target_deg >= hi:
        target_deg -= 180.0

    # Convert safe target_deg back into raw wrist_roll_deg input for solve_topdown_ik
    return round((target_deg - offset) / sign, 2)


def _within_joint_limits(
    joints_deg: dict[str, float],
    joint_limits: dict[str, tuple[float, float]] | None,
) -> bool:
    if joint_limits is None:
        return True
    for joint, (lo, hi) in joint_limits.items():
        val = joints_deg.get(joint)
        if val is None or val < lo - 1e-6 or val > hi + 1e-6:
            return False
    return True


def _try_solve_ik_within_limits(
    ik: SO101Kinematics,
    xyz_m: tuple[float, float, float],
    gripper_pct: float,
    wrist_roll_deg: float,
    pitch_deg: float,
    joint_limits: dict[str, tuple[float, float]] | None,
    min_wrist_z_m: float | None = None,
) -> dict[str, float] | None:
    z_wrist = xyz_m[2] - ik.wrist_to_tip_m * math.sin(math.radians(pitch_deg))
    if min_wrist_z_m is not None and z_wrist < min_wrist_z_m:
        return None
    try:
        joints = ik.solve_ik(
            xyz_m[0],
            xyz_m[1],
            xyz_m[2],
            gripper_pct=gripper_pct,
            wrist_roll_deg=wrist_roll_deg,
            pitch_deg=pitch_deg,
        )
    except ValueError:
        return None
    return joints if _within_joint_limits(joints, joint_limits) else None


def _max_topdown_radius_at_z(ik: SO101Kinematics, z_m: float, margin_m: float = 0.003) -> float | None:
    dz = z_m + ik.wrist_to_tip_m - ik.base_height_m
    span = ik.upper_arm_m + ik.forearm_m - 0.002
    if abs(dz) >= span:
        return None
    return min(ik.r_max, ik.shoulder_offset_x_m + math.sqrt(span * span - dz * dz) - margin_m)


def _solve_transit_pose(
    ik: SO101Kinematics,
    xy_m: tuple[float, float],
    transit_z: float,
    gripper_pct: float,
    wrist_roll_deg: float,
    joint_limits: dict[str, tuple[float, float]] | None,
) -> dict[str, float] | None:
    """Solve `transit_z` at `-90 deg`, gently pitching `-85..-70 deg` only if `wrist_flex` limit clips."""
    top = _try_solve_ik_within_limits(
        ik, (xy_m[0], xy_m[1], transit_z), gripper_pct, wrist_roll_deg, -90.0, joint_limits
    )
    if top is not None:
        return top
    if joint_limits is None:
        return None
    # Verify (x, y, transit_z) is link-reachable upright before gently relaxing wrist_flex pitch
    if _try_solve_ik_within_limits(ik, (xy_m[0], xy_m[1], transit_z), gripper_pct, wrist_roll_deg, -90.0, None) is None:
        return None
    for p in (-85.0, -82.5, -80.0, -75.0, -70.0):
        j = _try_solve_ik_within_limits(
            ik, (xy_m[0], xy_m[1], transit_z), gripper_pct, wrist_roll_deg, p, joint_limits
        )
        if j is not None:
            return j
    return None


def _solve_upright_transit_scale(
    ik: SO101Kinematics,
    xy_m: tuple[float, float],
    transit_z: float,
    gripper_pct: float,
    wrist_roll_deg: float,
    joint_limits: dict[str, tuple[float, float]] | None,
) -> tuple[float, dict[str, float]] | None:
    """Find the largest radial scale <= 1.0 along `xy_m` that reaches `transit_z` upright (-90 deg)."""
    rad = math.hypot(xy_m[0], xy_m[1])
    r_max = _max_topdown_radius_at_z(ik, transit_z)
    if r_max is None or rad <= 1e-6 or r_max < ik.r_min:
        return None
    start_r = min(rad, r_max)
    for step in range(10):
        r_try = start_r - step * 0.006
        if r_try < ik.r_min:
            break
        scale = r_try / rad
        joints = _try_solve_ik_within_limits(
            ik,
            (xy_m[0] * scale, xy_m[1] * scale, transit_z),
            gripper_pct=gripper_pct,
            wrist_roll_deg=wrist_roll_deg,
            pitch_deg=-90.0,
            joint_limits=joint_limits,
        )
        if joints is not None:
            return scale, joints
    # Fallback near r_max with slight wrist_flex pitch relaxation (-85..-75 deg)
    scale_fb = min(rad, r_max) / rad
    fb = _solve_transit_pose(
        ik, (xy_m[0] * scale_fb, xy_m[1] * scale_fb), transit_z, gripper_pct, wrist_roll_deg, joint_limits
    )
    return (scale_fb, fb) if fb is not None else None


def _build_vertical_z_steps(
    ik: SO101Kinematics,
    x_m: float,
    y_m: float,
    z_start: float,
    z_end: float,
    gripper_pct: float,
    wrist_roll_deg: float,
    pitch_deg: float,
    joint_limits: dict[str, tuple[float, float]] | None,
    *,
    step_m: float = 0.008,
    min_wrist_z_m: float | None = None,
    final_label: str = "DESCEND_TO_ITEM",
    mid_prefix: str = "DESCEND_STEP",
    total_duration_s: float = 0.70,
) -> list[Waypoint] | None:
    """Subdivide a vertical Z move into Cartesian IK steps so joint interpolation never pushes in XY."""
    dz_total = abs(z_end - z_start)
    if step_m <= 0.0 or dz_total <= step_m:
        n_steps = 1
    else:
        n_steps = max(1, int(math.ceil(dz_total / step_m)))

    step_dur = max(0.10, float(total_duration_s) / n_steps) if n_steps > 1 else float(total_duration_s)
    waypoints: list[Waypoint] = []
    for idx in range(1, n_steps + 1):
        frac = idx / n_steps
        z_i = z_start + (z_end - z_start) * frac
        joints = _try_solve_ik_within_limits(
            ik,
            (x_m, y_m, z_i),
            gripper_pct,
            wrist_roll_deg,
            pitch_deg,
            joint_limits,
            min_wrist_z_m=min_wrist_z_m,
        )
        if joints is None:
            return None
        label = final_label if idx == n_steps else f"{mid_prefix}_{idx}"
        waypoints.append(Waypoint(label, joints, duration_s=step_dur))
    return waypoints


def _pitched_pick_waypoints(
    ik: SO101Kinematics,
    pick_xyz: tuple[float, float, float],
    transit_z: float,
    open_pct: float,
    close_pct: float,
    item_type: str,
    pitched_cfg: dict[str, Any],
    limits: dict[str, tuple[float, float]],
) -> tuple[float, list[Waypoint]] | None:
    """Solve pitched pick trajectory (`fallback_pitch_deg` or sweep) with pure-Z or back-up approach."""
    px, py, pz = pick_xyz
    r_pick = math.hypot(px, py)
    if r_pick <= 1e-6:
        return None
    ux, uy = px / r_pick, py / r_pick
    min_pitch = float(pitched_cfg.get("min_pitch_deg", -25.0))
    fallback_pitch = pitched_cfg.get("fallback_pitch_deg")
    min_wrist_z = float(pitched_cfg.get("min_wrist_z_m", 0.055))
    pure_z = bool(pitched_cfg.get("pure_z_descent", fallback_pitch is not None))
    z_step_m = float(pitched_cfg.get("z_step_m", 0.008 if pure_z else 0.0))
    back_m = float(pitched_cfg.get("approach_back_m", 0.045))
    up_m = float(pitched_cfg.get("approach_up_m", 0.050 if pure_z else 0.025))
    z_lift = max(pz + 0.045, min(transit_z, pz + 0.060))

    if fallback_pitch is not None:
        pitch_candidates = [float(fallback_pitch)]
    else:
        pitch_candidates = []
        p = -85.0
        while p <= min_pitch + 1e-6:
            pitch_candidates.append(p)
            p += 2.5

    for cand_pitch in pitch_candidates:
        grasp = _try_solve_ik_within_limits(
            ik, (px, py, pz), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
        )
        if grasp is None:
            continue

        if pure_z:
            pre_grasp = None
            z_hover_used = pz + up_m
            for u_m in (up_m, max(0.030, up_m * 0.75), 0.025):
                pre_try = _try_solve_ik_within_limits(
                    ik,
                    (px, py, pz + u_m),
                    open_pct,
                    0.0,
                    cand_pitch,
                    limits,
                    min_wrist_z_m=min_wrist_z,
                )
                if pre_try is not None:
                    pre_grasp = pre_try
                    z_hover_used = pz + u_m
                    break
            if pre_grasp is None:
                continue

            descend_wps = _build_vertical_z_steps(
                ik,
                px,
                py,
                z_hover_used,
                pz,
                open_pct,
                0.0,
                cand_pitch,
                limits,
                step_m=z_step_m,
                min_wrist_z_m=min_wrist_z,
                final_label="DESCEND_TO_ITEM",
                mid_prefix="DESCEND_STEP",
                total_duration_s=0.70,
            )
            lift_wps = _build_vertical_z_steps(
                ik,
                px,
                py,
                pz,
                max(z_hover_used, z_lift),
                close_pct,
                0.0,
                cand_pitch,
                limits,
                step_m=z_step_m,
                min_wrist_z_m=min_wrist_z,
                final_label="LIFT_VERTICAL",
                mid_prefix="LIFT_VERTICAL_STEP",
                total_duration_s=0.65,
            )
            if lift_wps is None:
                lift_wps = _build_vertical_z_steps(
                    ik,
                    px,
                    py,
                    pz,
                    z_hover_used,
                    close_pct,
                    0.0,
                    cand_pitch,
                    limits,
                    step_m=z_step_m,
                    min_wrist_z_m=min_wrist_z,
                    final_label="LIFT_VERTICAL",
                    mid_prefix="LIFT_VERTICAL_STEP",
                    total_duration_s=0.65,
                )
            if descend_wps is None or lift_wps is None:
                continue
        else:
            descend = _try_solve_ik_within_limits(
                ik, (px, py, pz), open_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
            )
            if descend is None:
                continue
            pre_grasp = None
            for b_m, u_m in ((back_m, up_m), (back_m * 0.65, up_m * 0.8), (0.025, 0.015)):
                r_pre = max(ik.r_min, r_pick - b_m)
                pre_grasp = _try_solve_ik_within_limits(
                    ik,
                    (ux * r_pre, uy * r_pre, pz + u_m),
                    open_pct,
                    0.0,
                    cand_pitch,
                    limits,
                    min_wrist_z_m=min_wrist_z,
                )
                if pre_grasp is not None:
                    break
            r_lift = max(ik.r_min, r_pick - 0.015)
            lift_vert = _try_solve_ik_within_limits(
                ik,
                (ux * r_lift, uy * r_lift, z_lift),
                close_pct,
                0.0,
                cand_pitch,
                limits,
                min_wrist_z_m=min_wrist_z,
            ) or _try_solve_ik_within_limits(
                ik, (px, py, min(transit_z, pz + 0.040)), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
            )
            if pre_grasp is None or lift_vert is None:
                continue
            descend_wps = [Waypoint("DESCEND_TO_ITEM", descend, duration_s=0.9)]
            lift_wps = [Waypoint("LIFT_VERTICAL", lift_vert, duration_s=0.8)]

        approach_wps: list[Waypoint] = []
        upright_open = (
            _solve_upright_transit_scale(ik, (px, py), transit_z, open_pct, 0.0, limits)
            if fallback_pitch is None
            else None
        )
        upright_close = (
            _solve_upright_transit_scale(ik, (px, py), transit_z, close_pct, 0.0, limits)
            if fallback_pitch is None
            else None
        )
        if upright_open is not None and upright_close is not None:
            approach_wps.append(Waypoint("APPROACH_CLEAR", upright_open[1], duration_s=1.0))
            lift_wps.append(Waypoint("LIFT_CLEAR", upright_close[1], duration_s=1.0))
        else:
            # High-clearance retract at fixed stage pitch (keeps -20/-90 strictly two-angle when configured)
            lift_clear = _try_solve_ik_within_limits(
                ik, (px, py, transit_z), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
            )
            if lift_clear is None:
                scale_ret = min(1.0, max(ik.r_min / r_pick, (r_pick - 0.04) / r_pick))
                lift_clear = _try_solve_ik_within_limits(
                    ik, (px * scale_ret, py * scale_ret, transit_z), close_pct, 0.0, cand_pitch, limits
                ) or lift_wps[-1].joints_deg
            app_clear = _try_solve_ik_within_limits(
                ik, (px, py, transit_z), open_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
            )
            if app_clear is not None:
                approach_wps.append(Waypoint("APPROACH_CLEAR", app_clear, duration_s=1.0))
            lift_wps.append(Waypoint("LIFT_CLEAR", lift_clear, duration_s=1.0))

        return (
            round(cand_pitch, 1),
            [
                *approach_wps,
                Waypoint("PRE_GRASP", pre_grasp),
                *descend_wps,
                Waypoint(f"GRASP_{item_type.upper()}", grasp, duration_s=0.6),
                *lift_wps,
            ],
        )
    return None


def _solve_cup_waypoints(
    ik: SO101Kinematics,
    cup_xyz: tuple[float, float, float],
    transit_z: float,
    cup_drop_z: float,
    cup_rim_z: float,
    open_pct: float,
    close_pct: float,
    wrist_roll_deg: float,
    pitched_cfg: dict[str, Any],
    limits: dict[str, tuple[float, float]] | None,
) -> tuple[float, list[Waypoint]]:
    """Build cup transit/drop/release/retract waypoints using two-angle or legacy pitch."""
    cx, cy, _ = cup_xyz
    pitched_enabled = bool(pitched_cfg.get("enabled", False))
    top_limits = limits if pitched_enabled else None
    cup_fallback = pitched_cfg.get("cup_fallback_pitch_deg", pitched_cfg.get("fallback_pitch_deg"))
    strict_two_angle = pitched_enabled and cup_fallback is not None
    z_step_m = float(pitched_cfg.get("z_step_m", 0.008 if strict_two_angle else 0.0))

    if strict_two_angle:
        assert limits is not None
        transit_candidates = [transit_z]
        min_safe_transit = max(cup_rim_z + 0.021, cup_drop_z)
        if transit_z > min_safe_transit + 1e-4:
            transit_candidates.append(min(transit_z, max(min_safe_transit, 0.105)))

        for tz_try in transit_candidates:
            top_transit = _try_solve_ik_within_limits(ik, (cx, cy, tz_try), close_pct, wrist_roll_deg, -90.0, limits)
            top_drop = _try_solve_ik_within_limits(ik, (cx, cy, cup_drop_z), close_pct, wrist_roll_deg, -90.0, limits)
            top_rel = _try_solve_ik_within_limits(ik, (cx, cy, cup_drop_z), open_pct, wrist_roll_deg, -90.0, limits)
            top_ret = _try_solve_ik_within_limits(ik, (cx, cy, tz_try), open_pct, 0.0, -90.0, limits)
            if top_transit is not None and top_drop is not None and top_rel is not None and top_ret is not None:
                drop_wps = _build_vertical_z_steps(
                    ik,
                    cx,
                    cy,
                    tz_try,
                    cup_drop_z,
                    close_pct,
                    wrist_roll_deg,
                    -90.0,
                    limits,
                    step_m=z_step_m,
                    final_label="DESCEND_TO_CUP_DROP",
                    mid_prefix="DESCEND_TO_CUP_STEP",
                    total_duration_s=0.8,
                ) or [Waypoint("DESCEND_TO_CUP_DROP", top_drop, duration_s=0.8)]
                return (
                    -90.0,
                    [
                        Waypoint("TRANSIT_OVER_CUP", top_transit),
                        *drop_wps,
                        Waypoint("RELEASE_IN_CUP", top_rel, duration_s=0.6),
                        Waypoint("RETRACT_ABOVE_CUP", top_ret, duration_s=0.8),
                    ],
                )

        def _try_pitched_cup_stage(p_deg: float, drop_z_cand: float, transit_z_cand: float, min_wz: float | None) -> tuple[float, list[Waypoint]] | None:
            t_cup = _try_solve_ik_within_limits(
                ik, (cx, cy, transit_z_cand), close_pct, 0.0, p_deg, limits, min_wrist_z_m=min_wz
            )
            d_cup = _try_solve_ik_within_limits(
                ik, (cx, cy, drop_z_cand), close_pct, 0.0, p_deg, limits, min_wrist_z_m=min_wz
            )
            r_cup = _try_solve_ik_within_limits(
                ik, (cx, cy, drop_z_cand), open_pct, 0.0, p_deg, limits, min_wrist_z_m=min_wz
            )
            ret_cup = _try_solve_ik_within_limits(
                ik, (cx, cy, transit_z_cand), open_pct, 0.0, p_deg, limits, min_wrist_z_m=min_wz
            )
            if t_cup is None or d_cup is None or r_cup is None or ret_cup is None:
                return None
            drop_wps = _build_vertical_z_steps(
                ik,
                cx,
                cy,
                transit_z_cand,
                drop_z_cand,
                close_pct,
                0.0,
                p_deg,
                limits,
                step_m=z_step_m,
                min_wrist_z_m=min_wz,
                final_label="DESCEND_TO_CUP_DROP",
                mid_prefix="DESCEND_TO_CUP_STEP",
                total_duration_s=0.8,
            ) or [Waypoint("DESCEND_TO_CUP_DROP", d_cup, duration_s=0.8)]
            return (
                round(p_deg, 1),
                [
                    Waypoint("TRANSIT_OVER_CUP", t_cup),
                    *drop_wps,
                    Waypoint("RELEASE_IN_CUP", r_cup, duration_s=0.6),
                    Waypoint("RETRACT_ABOVE_CUP", ret_cup, duration_s=0.8),
                ],
            )

        fallback_p = float(cup_fallback)
        cup_drop_eff = max(cup_drop_z, cup_rim_z + 0.014)
        cup_transit_eff = max(transit_z, cup_rim_z + 0.025)
        min_cup_wrist_z = cup_rim_z + 0.045
        stage = _try_pitched_cup_stage(fallback_p, cup_drop_eff, cup_transit_eff, min_cup_wrist_z)
        if stage is not None:
            return stage

        # Tall cups inside the inner Green zone (~0.14-0.21m) can clip wrist_flex at -90 deg
        # while placing the wrist behind shoulder at -20 deg: rescue with steep (-85..-35 deg) drop pitch.
        for steep_p in (-85.0, -82.5, -80.0, -75.0, -70.0, -65.0, -60.0, -55.0, -50.0, -45.0, -35.0):
            stage = _try_pitched_cup_stage(steep_p, cup_drop_eff, cup_transit_eff, min_cup_wrist_z)
            if stage is not None:
                return stage

        try:
            ik.solve_ik(cx, cy, cup_drop_eff, gripper_pct=close_pct, wrist_roll_deg=0.0, pitch_deg=fallback_p)
        except ValueError as exc:
            raise ValueError(
                f"Cup target ({cx:.3f}, {cy:.3f}, {cup_drop_eff:.3f})m unreachable: {exc}"
            ) from exc
        raise ValueError(
            f"Cup target ({cx:.3f}, {cy:.3f}, {cup_drop_eff:.3f})m exceeds two-angle (-90/{fallback_p:.0f}deg) and steep IK limits."
        )

    top_transit = _solve_transit_pose(ik, (cx, cy), transit_z, close_pct, wrist_roll_deg, top_limits)
    top_drop = _try_solve_ik_within_limits(ik, (cx, cy, cup_drop_z), close_pct, wrist_roll_deg, -90.0, top_limits)
    top_rel = _try_solve_ik_within_limits(ik, (cx, cy, cup_drop_z), open_pct, wrist_roll_deg, -90.0, top_limits)
    top_ret = _solve_transit_pose(ik, (cx, cy), transit_z, open_pct, 0.0, top_limits)
    if top_transit is not None and top_drop is not None and top_rel is not None and top_ret is not None:
        return (
            -90.0,
            [
                Waypoint("TRANSIT_OVER_CUP", top_transit),
                Waypoint("DESCEND_TO_CUP_DROP", top_drop, duration_s=0.8),
                Waypoint("RELEASE_IN_CUP", top_rel, duration_s=0.6),
                Waypoint("RETRACT_ABOVE_CUP", top_ret, duration_s=0.8),
            ],
        )

    if not pitched_enabled:
        # Preserve exact top-down ValueError for callers/tests without pitched_reach enabled
        transit_cup = ik.solve_topdown_ik(cx, cy, transit_z, gripper_pct=close_pct, wrist_roll_deg=wrist_roll_deg)
        descend_drop = ik.solve_topdown_ik(cx, cy, cup_drop_z, gripper_pct=close_pct, wrist_roll_deg=wrist_roll_deg)
        release = ik.solve_topdown_ik(cx, cy, cup_drop_z, gripper_pct=open_pct, wrist_roll_deg=wrist_roll_deg)
        retract_cup = ik.solve_topdown_ik(cx, cy, transit_z, gripper_pct=open_pct, wrist_roll_deg=0.0)
        return (
            -90.0,
            [
                Waypoint("TRANSIT_OVER_CUP", transit_cup),
                Waypoint("DESCEND_TO_CUP_DROP", descend_drop, duration_s=0.8),
                Waypoint("RELEASE_IN_CUP", release, duration_s=0.6),
                Waypoint("RETRACT_ABOVE_CUP", retract_cup, duration_s=0.8),
            ],
        )

    assert limits is not None
    cup_min_pitch = float(pitched_cfg.get("cup_min_pitch_deg", -35.0))
    cup_drop_eff = max(cup_drop_z, cup_rim_z + 0.014)
    cup_transit_eff = max(transit_z, cup_rim_z + 0.025)
    min_cup_wrist_z = cup_rim_z + 0.045

    cand_pitch = -85.0
    while cand_pitch <= cup_min_pitch + 1e-6:
        t_cup = _try_solve_ik_within_limits(
            ik, (cx, cy, cup_transit_eff), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_cup_wrist_z
        )
        d_cup = _try_solve_ik_within_limits(
            ik, (cx, cy, cup_drop_eff), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_cup_wrist_z
        )
        r_cup = _try_solve_ik_within_limits(
            ik, (cx, cy, cup_drop_eff), open_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_cup_wrist_z
        )
        ret_cup = _try_solve_ik_within_limits(
            ik, (cx, cy, cup_transit_eff), open_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_cup_wrist_z
        )
        if t_cup is not None and d_cup is not None and r_cup is not None and ret_cup is not None:
            return (
                round(cand_pitch, 1),
                [
                    Waypoint("TRANSIT_OVER_CUP", t_cup),
                    Waypoint("DESCEND_TO_CUP_DROP", d_cup, duration_s=0.8),
                    Waypoint("RELEASE_IN_CUP", r_cup, duration_s=0.6),
                    Waypoint("RETRACT_ABOVE_CUP", ret_cup, duration_s=0.8),
                ],
            )
        cand_pitch += 2.5

    # Raise explicit ValueError if even pitched reach cannot reach the cup
    ik.solve_ik(cx, cy, cup_drop_eff, gripper_pct=close_pct, wrist_roll_deg=0.0, pitch_deg=cup_min_pitch)
    raise ValueError(
        f"Cup target ({cx:.3f}, {cy:.3f}, {cup_drop_eff:.3f})m exceeds pitched IK joint limits."
    )


def _bowl_steep_pick_waypoints(
    ik: SO101Kinematics,
    pick_xyz: tuple[float, float, float],
    bowl_rim_z: float,
    z_hover: float,
    transit_z: float,
    open_pct: float,
    close_pct: float,
    item_type: str,
    pitched_cfg: dict[str, Any],
    bowl_cfg: dict[str, Any],
    limits: dict[str, tuple[float, float]],
) -> tuple[float, list[Waypoint]] | None:
    """Solve steep (-85..-55 deg) vertical-entry pick waypoints for tall bowls when -90 deg exceeds reach."""
    px, py, pz = pick_xyz
    min_pitch = float(bowl_cfg.get("min_pitch_deg", -55.0))
    z_step_m = float(pitched_cfg.get("z_step_m", 0.008))
    min_wrist_z = max(float(pitched_cfg.get("min_wrist_z_m", 0.055)), bowl_rim_z + 0.045)
    rim_hover = max(z_hover, bowl_rim_z + float(bowl_cfg.get("rim_hover_clearance_m", 0.025)))

    cand_pitch = -85.0
    while cand_pitch <= min_pitch + 1e-6:
        grasp = _try_solve_ik_within_limits(
            ik, (px, py, pz), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
        )
        if grasp is not None:
            pre_grasp = _try_solve_ik_within_limits(
                ik, (px, py, rim_hover), open_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
            )
            if pre_grasp is not None:
                descend_wps = _build_vertical_z_steps(
                    ik,
                    px,
                    py,
                    rim_hover,
                    pz,
                    open_pct,
                    0.0,
                    cand_pitch,
                    limits,
                    step_m=z_step_m,
                    min_wrist_z_m=min_wrist_z,
                    final_label="DESCEND_TO_ITEM",
                    mid_prefix="DESCEND_STEP",
                    total_duration_s=0.70,
                )
                lift_wps = _build_vertical_z_steps(
                    ik,
                    px,
                    py,
                    pz,
                    rim_hover,
                    close_pct,
                    0.0,
                    cand_pitch,
                    limits,
                    step_m=z_step_m,
                    min_wrist_z_m=min_wrist_z,
                    final_label="LIFT_VERTICAL",
                    mid_prefix="LIFT_VERTICAL_STEP",
                    total_duration_s=0.65,
                )
                if descend_wps is not None and lift_wps is not None:
                    lift_clear = _try_solve_ik_within_limits(
                        ik, (px, py, max(transit_z, rim_hover)), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
                    ) or _try_solve_ik_within_limits(
                        ik, (px, py, rim_hover), close_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
                    )
                    if lift_clear is not None:
                        approach_wps: list[Waypoint] = []
                        app_clear = _try_solve_ik_within_limits(
                            ik, (px, py, max(transit_z, rim_hover)), open_pct, 0.0, cand_pitch, limits, min_wrist_z_m=min_wrist_z
                        )
                        if app_clear is not None:
                            approach_wps.append(Waypoint("APPROACH_CLEAR", app_clear, duration_s=1.0))
                        return (
                            round(cand_pitch, 1),
                            [
                                *approach_wps,
                                Waypoint("PRE_GRASP", pre_grasp),
                                *descend_wps,
                                Waypoint(f"GRASP_{item_type.upper()}", grasp, duration_s=0.6),
                                *lift_wps,
                                Waypoint("LIFT_CLEAR", lift_clear, duration_s=0.9),
                            ],
                        )
        cand_pitch += 5.0
    return None


def resolve_cup_safe_plan(
    ik: SO101Kinematics,
    pick_xyz: tuple[float, float, float],
    cup_xyz: tuple[float, float, float],
    item_type: Literal["sugar_cube", "marshmallow", "rigid_object"],
    workspace_cfg: dict[str, Any],
    home_pose_deg: dict[str, float],
    close_pct_override: float | None = None,
    open_pct_override: float | None = None,
    wrist_roll_deg: float = 0.0,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    cup_radius_m: float | None = None,
    cup_fence_xy: tuple[float, float] | None = None,
    bowl_rim_z_m: float | None = None,
    bowl_radius_m: float | None = None,
    bowl_fence_xy: tuple[float, float] | None = None,
    is_bowl_pick: bool | None = None,
    enforce_fence: bool = True,
) -> SafePickDropPlan:
    """Resolve collision-safe waypoints, using auto-pitch fallback (or steep bowl rescue) when top-down reach runs out."""
    px, py, pz = pick_xyz
    pre_offset = float(workspace_cfg["pre_grasp_offset_m"])
    transit_z = float(workspace_cfg["transit_z_m"])
    cup_drop_z = float(workspace_cfg["cup_drop_z_m"])
    cup_rim_z = float(workspace_cfg["cup_rim_z_m"])
    if transit_z <= cup_rim_z + 0.02:
        raise ValueError(
            f"Unsafe transit_z={transit_z:.3f}m; must clear cup_rim_z={cup_rim_z:.3f}m by >=2cm."
        )

    bowl_cfg = workspace_cfg.get("bowl_picking") or {}
    effective_is_bowl_pick = (bowl_rim_z_m is not None) if is_bowl_pick is None else bool(is_bowl_pick)
    if bowl_rim_z_m is not None:
        rim_transit_clear = float(bowl_cfg.get("rim_transit_clearance_m", 0.035))
        transit_z = max(transit_z, float(bowl_rim_z_m) + rim_transit_clear)

    profiles = workspace_cfg["gripper_profiles"]
    open_pct = float(profiles["open_pct"]) if open_pct_override is None else float(open_pct_override)
    close_pct = float(profiles[item_type]["close_pct"]) if close_pct_override is None else float(close_pct_override)

    pitched_cfg = workspace_cfg.get("pitched_reach") or {}
    pitched_enabled = bool(pitched_cfg.get("enabled", False))
    fallback_pitch = pitched_cfg.get("fallback_pitch_deg")
    strict_two_angle = pitched_enabled and fallback_pitch is not None
    z_step_m = float(pitched_cfg.get("z_step_m", 0.008 if strict_two_angle else 0.0))
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    top_limits = limits if (pitched_enabled or effective_is_bowl_pick) else None

    # 1. Try top-down (-90 deg) pick first
    pick_pitch_deg = -90.0
    effective_roll = wrist_roll_deg
    z_hover = (
        max(pz + pre_offset, float(bowl_rim_z_m) + float(bowl_cfg.get("rim_hover_clearance_m", 0.025)))
        if effective_is_bowl_pick and bowl_rim_z_m is not None
        else pz + pre_offset
    )

    pre_grasp = _try_solve_ik_within_limits(
        ik, (px, py, z_hover), open_pct, wrist_roll_deg, -90.0, top_limits
    )
    if pre_grasp is None and not strict_two_angle and not effective_is_bowl_pick:
        r_pick_off = math.hypot(px, py) - ik.shoulder_offset_x_m
        span = ik.upper_arm_m + ik.forearm_m - 0.002
        if abs(r_pick_off) < span:
            dz_ceil = math.sqrt(span * span - r_pick_off * r_pick_off)
            z_ceil = ik.base_height_m + dz_ceil - ik.wrist_to_tip_m - 0.002
            z_hover_clamped = min(z_hover, z_ceil)
            if z_hover_clamped >= pz + 0.015:
                z_hover = z_hover_clamped
                pre_grasp = _try_solve_ik_within_limits(
                    ik, (px, py, z_hover), open_pct, wrist_roll_deg, -90.0, top_limits
                )

    descend_wps = (
        _build_vertical_z_steps(
            ik,
            px,
            py,
            z_hover,
            pz,
            open_pct,
            wrist_roll_deg,
            -90.0,
            top_limits,
            step_m=z_step_m,
            final_label="DESCEND_TO_ITEM",
            mid_prefix="DESCEND_STEP",
            total_duration_s=0.70,
        )
        if pre_grasp is not None
        else None
    )
    grasp = _try_solve_ik_within_limits(ik, (px, py, pz), close_pct, wrist_roll_deg, -90.0, top_limits)

    pick_stage: list[Waypoint] | None = None
    if pre_grasp is not None and descend_wps is not None and grasp is not None:
        if strict_two_angle or effective_is_bowl_pick:
            lift_clear = _try_solve_ik_within_limits(
                ik, (px, py, transit_z), close_pct, wrist_roll_deg, -90.0, top_limits
            )
            if lift_clear is None:
                min_safe_lift = max(
                    z_hover,
                    cup_rim_z + 0.022,
                    (float(bowl_rim_z_m) + float(bowl_cfg.get("rim_hover_clearance_m", 0.025)))
                    if effective_is_bowl_pick and bowl_rim_z_m is not None
                    else 0.0,
                )
                if min_safe_lift <= max(0.105, z_hover + 0.005):
                    lift_clear = _try_solve_ik_within_limits(
                        ik, (px, py, min_safe_lift), close_pct, wrist_roll_deg, -90.0, top_limits
                    )
            if lift_clear is not None:
                lift_wps = _build_vertical_z_steps(
                    ik,
                    px,
                    py,
                    pz,
                    z_hover,
                    close_pct,
                    wrist_roll_deg,
                    -90.0,
                    top_limits,
                    step_m=z_step_m,
                    final_label="LIFT_VERTICAL",
                    mid_prefix="LIFT_VERTICAL_STEP",
                    total_duration_s=0.65,
                ) or [Waypoint("LIFT_VERTICAL", lift_clear, duration_s=0.65)]
                pick_stage = [
                    Waypoint("PRE_GRASP", pre_grasp),
                    *descend_wps,
                    Waypoint(f"GRASP_{item_type.upper()}", grasp, duration_s=0.6),
                    *lift_wps,
                    Waypoint("LIFT_CLEAR", lift_clear, duration_s=0.9),
                ]
            else:
                upright_scale = _solve_upright_transit_scale(ik, (px, py), min(transit_z, 0.108), close_pct, wrist_roll_deg, top_limits)
                upright_open = _solve_upright_transit_scale(ik, (px, py), min(transit_z, 0.108), open_pct, wrist_roll_deg, top_limits)
                lv_wps = _build_vertical_z_steps(
                    ik,
                    px,
                    py,
                    pz,
                    z_hover,
                    close_pct,
                    wrist_roll_deg,
                    -90.0,
                    top_limits,
                    step_m=z_step_m,
                    final_label="LIFT_VERTICAL",
                    mid_prefix="LIFT_VERTICAL_STEP",
                    total_duration_s=0.65,
                )
                if upright_scale is not None and upright_open is not None and lv_wps is not None:
                    pick_stage = [
                        Waypoint("APPROACH_CLEAR", upright_open[1], duration_s=1.0),
                        Waypoint("PRE_GRASP", pre_grasp),
                        *descend_wps,
                        Waypoint(f"GRASP_{item_type.upper()}", grasp, duration_s=0.6),
                        *lv_wps,
                        Waypoint("LIFT_CLEAR", upright_scale[1], duration_s=1.0),
                    ]
        else:
            lift_pick = _solve_transit_pose(ik, (px, py), transit_z, close_pct, wrist_roll_deg, top_limits)
            if lift_pick is not None:
                pick_stage = [
                    Waypoint("PRE_GRASP", pre_grasp),
                    *descend_wps,
                    Waypoint(f"GRASP_{item_type.upper()}", grasp, duration_s=0.6),
                    Waypoint("LIFT_CLEAR", lift_pick, duration_s=1.0),
                ]
            else:
                r_transit_max = _max_topdown_radius_at_z(ik, transit_z)
                pick_r = math.hypot(px, py)
                if r_transit_max is not None and r_transit_max >= ik.r_min and r_transit_max < pick_r:
                    scale = r_transit_max / pick_r
                    app = _solve_transit_pose(ik, (px * scale, py * scale), transit_z, open_pct, wrist_roll_deg, top_limits)
                    lv = _try_solve_ik_within_limits(
                        ik, (px, py, z_hover), close_pct, wrist_roll_deg, -90.0, top_limits
                    )
                    lc = _solve_transit_pose(ik, (px * scale, py * scale), transit_z, close_pct, wrist_roll_deg, top_limits)
                    if app is not None and lv is not None and lc is not None:
                        pick_stage = [
                            Waypoint("APPROACH_CLEAR", app, duration_s=1.0),
                            Waypoint("PRE_GRASP", pre_grasp),
                            *descend_wps,
                            Waypoint(f"GRASP_{item_type.upper()}", grasp, duration_s=0.6),
                            Waypoint("LIFT_VERTICAL", lv, duration_s=0.8),
                            Waypoint("LIFT_CLEAR", lc, duration_s=1.0),
                        ]

    # 2. Auto-fallback: steep bowl rescue (-85..-55 deg) for tall bowls, or pitched (-20 deg) for flat mat
    if pick_stage is None:
        if effective_is_bowl_pick:
            assert bowl_rim_z_m is not None
            steep_res = _bowl_steep_pick_waypoints(
                ik,
                pick_xyz,
                float(bowl_rim_z_m),
                z_hover,
                transit_z,
                open_pct,
                close_pct,
                item_type,
                pitched_cfg,
                bowl_cfg,
                limits,
            )
            if steep_res is None:
                min_bp = float(bowl_cfg.get("min_pitch_deg", -55.0))
                raise ValueError(
                    f"Bowl target ({px:.3f}, {py:.3f}, {pz:.3f})m exceeds steep bowl IK reach "
                    f"(rim={float(bowl_rim_z_m):.3f}m, pitch<={min_bp:.0f}deg)."
                )
            pick_pitch_deg, pick_stage = steep_res
            effective_roll = 0.0
        else:
            if not pitched_enabled:
                # Re-run strict top-down calls so callers/tests get exact diagnostic ValueErrors
                ik.solve_topdown_ik(px, py, z_hover, gripper_pct=open_pct, wrist_roll_deg=wrist_roll_deg)
                ik.solve_topdown_ik(px, py, pz, gripper_pct=open_pct, wrist_roll_deg=wrist_roll_deg)
                ik.solve_topdown_ik(px, py, transit_z, gripper_pct=close_pct, wrist_roll_deg=wrist_roll_deg)
                raise ValueError(f"Top-down pick target ({px:.3f}, {py:.3f}, {pz:.3f})m unreachable.")

            pitched_res = _pitched_pick_waypoints(
                ik, pick_xyz, transit_z, open_pct, close_pct, item_type, pitched_cfg, limits
            )
            if pitched_res is None:
                fail_p = float(fallback_pitch if fallback_pitch is not None else pitched_cfg.get("min_pitch_deg", -25.0))
                ik.solve_ik(px, py, pz, gripper_pct=open_pct, wrist_roll_deg=0.0, pitch_deg=fail_p)
                raise ValueError(
                    f"Pick target ({px:.3f}, {py:.3f}, {pz:.3f})m exceeds pitched IK limits (pitch={fail_p:.0f}deg)."
                )
            pick_pitch_deg, pick_stage = pitched_res
            effective_roll = 0.0

    # 3. Cup drop stage (top-down when possible, pitched fallback if enabled and cup is far)
    cup_pitch_deg, cup_stage = _solve_cup_waypoints(
        ik,
        cup_xyz=cup_xyz,
        transit_z=transit_z,
        cup_drop_z=cup_drop_z,
        cup_rim_z=cup_rim_z,
        open_pct=open_pct,
        close_pct=close_pct,
        wrist_roll_deg=effective_roll,
        pitched_cfg=pitched_cfg,
        limits=limits if pitched_enabled else None,
    )
    if cup_pitch_deg > -89.9:
        effective_roll = 0.0

    full_wps = [*pick_stage, *cup_stage, Waypoint("RETURN_HOME", dict(home_pose_deg), duration_s=1.8)]
    detour_applied = False
    min_clearance: float | None = None
    if enforce_fence:
        from src.skills.cup_fence import enforce_cup_fence, resolve_bowl_fence_spec, resolve_cup_fence_spec

        fence_xy = cup_fence_xy if cup_fence_xy is not None else (cup_xyz[0], cup_xyz[1])
        spec = resolve_cup_fence_spec(fence_xy, cup_rim_z, workspace_cfg, cup_radius_m=cup_radius_m)
        bowl_spec = resolve_bowl_fence_spec(
            bowl_fence_xy,
            bowl_rim_z_m,
            workspace_cfg,
            bowl_radius_m=bowl_radius_m,
            as_obstacle=not effective_is_bowl_pick,
        )
        if spec is not None or bowl_spec is not None:
            fres = enforce_cup_fence(
                ik,
                full_wps,
                home_pose_deg,
                spec,
                limits,
                bowl_spec=bowl_spec,
                allow_bowl_pick_mouth=effective_is_bowl_pick,
            )
            full_wps = fres.waypoints
            detour_applied = fres.detour_applied
            min_clearance = fres.min_clearance_m

    return SafePickDropPlan(
        waypoints=full_wps,
        pick_pitch_deg=pick_pitch_deg,
        cup_pitch_deg=cup_pitch_deg,
        wrist_roll_deg=effective_roll,
        detour_applied=detour_applied,
        min_cup_clearance_m=min_clearance,
    )


def solve_bowl_view_waypoints(
    ik: SO101Kinematics,
    bowl_xy: tuple[float, float],
    bowl_radius_m: float,
    est_bowl_rim_z_m: float,
    home_pose_deg: dict[str, float],
    workspace_cfg: dict[str, Any],
    *,
    from_joints_deg: dict[str, float] | None = None,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    cup_xy: tuple[float, float] | None = None,
    cup_rim_z_m: float | None = None,
    cup_radius_m: float | None = None,
) -> tuple[list[Waypoint], float] | None:
    """Solve a fence-safe angled standoff path (`BOWL_INSPECT`) for wrist-camera bowl measurement.

    Returns `(waypoints, camera_z_m)` or `None` if no collision-free vantage point is reachable.
    """
    bx, by = float(bowl_xy[0]), float(bowl_xy[1])
    r_bowl = math.hypot(bx, by)
    if r_bowl <= 1e-6:
        return None
    ux, uy = bx / r_bowl, by / r_bowl
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    start_pose = from_joints_deg if from_joints_deg is not None else home_pose_deg

    from src.skills.cup_fence import (
        CupFenceViolation,
        enforce_cup_fence,
        resolve_bowl_fence_spec,
        resolve_cup_fence_spec,
    )

    cup_spec = (
        resolve_cup_fence_spec(cup_xy, float(cup_rim_z_m), workspace_cfg, cup_radius_m=cup_radius_m)
        if cup_xy is not None and cup_rim_z_m is not None
        else None
    )
    bowl_spec = resolve_bowl_fence_spec(
        (bx, by), est_bowl_rim_z_m, workspace_cfg, bowl_radius_m=bowl_radius_m
    )

    z_cands = (
        max(0.115, est_bowl_rim_z_m + 0.045),
        max(0.095, est_bowl_rim_z_m + 0.025),
        max(0.135, est_bowl_rim_z_m + 0.065),
    )
    pitch_cands = (-25.0, -35.0, -45.0, -55.0, -20.0, -65.0)

    for pitch in pitch_cands:
        p_rad = math.radians(pitch)
        r_min_pitch = max(ik.r_min, ik.shoulder_offset_x_m + ik.wrist_to_tip_m * math.cos(p_rad) + 0.022)
        r_cands: list[float] = []
        for r_raw in (
            r_bowl - bowl_radius_m - 0.020,
            r_bowl - bowl_radius_m * 0.5,
            r_bowl,
            r_min_pitch,
        ):
            r_clamped = max(r_min_pitch, min(ik.r_max, r_raw))
            if not any(abs(r_clamped - prev) < 0.004 for prev in r_cands):
                r_cands.append(r_clamped)
        for z_try in z_cands:
            for r_try in r_cands:
                q_view = _try_solve_ik_within_limits(
                    ik, (ux * r_try, uy * r_try, z_try), 0.0, 0.0, pitch, limits, min_wrist_z_m=0.055
                )
                if q_view is None:
                    continue
                wps = [Waypoint("BOWL_INSPECT", q_view, duration_s=1.1)]
                if cup_spec is not None or bowl_spec is not None:
                    try:
                        fres = enforce_cup_fence(
                            ik, wps, start_pose, cup_spec, limits, bowl_spec=bowl_spec
                        )
                        wps = fres.waypoints
                    except CupFenceViolation:
                        continue
                cam_z = ik.solve_link_geometry(q_view).camera[2]
                return wps, float(cam_z)
    return None


def solve_cup_view_waypoints(
    ik: SO101Kinematics,
    cup_xy: tuple[float, float],
    cup_radius_m: float,
    est_cup_rim_z_m: float,
    home_pose_deg: dict[str, float],
    workspace_cfg: dict[str, Any],
    *,
    from_joints_deg: dict[str, float] | None = None,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    bowl_xy: tuple[float, float] | None = None,
    bowl_rim_z_m: float | None = None,
    bowl_radius_m: float | None = None,
) -> tuple[list[Waypoint], float] | None:
    """Solve a fence-safe angled standoff path (`CUP_INSPECT`) for wrist-camera cup height measurement.

    Uses a conservative tall-cup safety height (`cup_inspect_min_height_m`) on approach so an unmeasured
    tall mug/tumbler cannot be clipped before it is measured.
    """
    cx, cy = float(cup_xy[0]), float(cup_xy[1])
    r_cup = math.hypot(cx, cy)
    if r_cup <= 1e-6:
        return None
    ux, uy = cx / r_cup, cy / r_cup
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    start_pose = from_joints_deg if from_joints_deg is not None else home_pose_deg

    from src.skills.cup_fence import (
        CupFenceViolation,
        enforce_cup_fence,
        resolve_bowl_fence_spec,
        resolve_cup_fence_spec,
    )

    safe_cup_rim_z = max(float(est_cup_rim_z_m), float(workspace_cfg.get("cup_inspect_min_height_m", 0.145)))
    cup_spec = resolve_cup_fence_spec(
        (cx, cy), safe_cup_rim_z, workspace_cfg, cup_radius_m=cup_radius_m
    )
    bowl_spec = (
        resolve_bowl_fence_spec(
            bowl_xy, float(bowl_rim_z_m), workspace_cfg, bowl_radius_m=bowl_radius_m, as_obstacle=True
        )
        if bowl_xy is not None and bowl_rim_z_m is not None
        else None
    )

    z_cands = (
        max(0.125, float(est_cup_rim_z_m) + 0.035),
        max(0.105, float(est_cup_rim_z_m) + 0.015),
        max(0.175, safe_cup_rim_z + 0.030),
        max(0.200, safe_cup_rim_z + 0.055),
    )
    pitch_cands = (-20.0, -30.0, -40.0, -50.0, -60.0, -15.0)

    for pitch in pitch_cands:
        p_rad = math.radians(pitch)
        r_min_pitch = max(ik.r_min, ik.shoulder_offset_x_m + ik.wrist_to_tip_m * math.cos(p_rad) + 0.022)
        r_cands: list[float] = []
        for r_raw in (
            r_cup - cup_radius_m - 0.045,
            r_cup - cup_radius_m - 0.025,
            r_cup - cup_radius_m * 0.5,
            r_min_pitch,
        ):
            r_clamped = max(r_min_pitch, min(ik.r_max, r_raw))
            if not any(abs(r_clamped - prev) < 0.004 for prev in r_cands):
                r_cands.append(r_clamped)
        for z_try in z_cands:
            for r_try in r_cands:
                q_view = _try_solve_ik_within_limits(
                    ik, (ux * r_try, uy * r_try, z_try), 0.0, 0.0, pitch, limits, min_wrist_z_m=0.055
                )
                if q_view is None:
                    continue
                wps = [Waypoint("CUP_INSPECT", q_view, duration_s=1.1)]
                if cup_spec is not None or bowl_spec is not None:
                    try:
                        fres = enforce_cup_fence(
                            ik,
                            wps,
                            start_pose,
                            cup_spec,
                            limits,
                            bowl_spec=bowl_spec,
                            allow_bowl_pick_mouth=False,
                        )
                        wps = fres.waypoints
                    except CupFenceViolation:
                        continue
                cam_z = ik.solve_link_geometry(q_view).camera[2]
                return wps, float(cam_z)
    return None


def solve_bowl_probe_pose(
    ik: SO101Kinematics,
    pick_xy: tuple[float, float],
    z_target_m: float,
    gripper_pct: float,
    wrist_roll_deg: float,
    pitch_deg: float,
    from_joints_deg: dict[str, float],
    workspace_cfg: dict[str, Any],
    *,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    bowl_fence_xy: tuple[float, float] | None = None,
    bowl_rim_z_m: float | None = None,
    bowl_radius_m: float | None = None,
    cup_fence_xy: tuple[float, float] | None = None,
    cup_rim_z_m: float | None = None,
    cup_radius_m: float | None = None,
) -> dict[str, float] | None:
    """Solve a vertical in-bowl probe pose and verify joint limits + hollow bowl/cup fences."""
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    pitched_cfg = workspace_cfg.get("pitched_reach") or {}
    min_wrist_z = float(pitched_cfg.get("min_wrist_z_m", 0.055)) if pitch_deg > -89.9 else None
    q_target = _try_solve_ik_within_limits(
        ik,
        (float(pick_xy[0]), float(pick_xy[1]), float(z_target_m)),
        float(gripper_pct),
        float(wrist_roll_deg),
        float(pitch_deg),
        limits,
        min_wrist_z_m=min_wrist_z,
    )
    if q_target is None:
        return None

    from src.skills.cup_fence import (
        check_joint_segment_bowl_fence,
        check_joint_segment_cup_fence,
        resolve_bowl_fence_spec,
        resolve_cup_fence_spec,
    )

    if bowl_fence_xy is not None and bowl_rim_z_m is not None:
        bowl_spec = resolve_bowl_fence_spec(
            bowl_fence_xy, float(bowl_rim_z_m), workspace_cfg, bowl_radius_m=bowl_radius_m
        )
        if bowl_spec is not None:
            if check_joint_segment_bowl_fence(ik, from_joints_deg, q_target, bowl_spec, allow_pick_mouth=True) < 0.0:
                return None
    if cup_fence_xy is not None and cup_rim_z_m is not None:
        cup_spec = resolve_cup_fence_spec(
            cup_fence_xy, float(cup_rim_z_m), workspace_cfg, cup_radius_m=cup_radius_m
        )
        if cup_spec is not None:
            if check_joint_segment_cup_fence(ik, from_joints_deg, q_target, cup_spec, allow_drop_mouth=False) < 0.0:
                return None
    return q_target


def solve_bowl_pocket_check_waypoints(
    ik: SO101Kinematics,
    bowl_xy: tuple[float, float],
    bowl_radius_m: float,
    cup_xy: tuple[float, float],
    cup_radius_m: float,
    z_check_m: float,
    gripper_pct: float,
    from_joints_deg: dict[str, float],
    workspace_cfg: dict[str, Any],
    *,
    bowl_rim_z_m: float | None = None,
    cup_rim_z_m: float | None = None,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    preferred_pitch_deg: float = -90.0,
) -> list[Waypoint] | None:
    """Solve a fence-safe POCKET_CHECK pose over the open mat (between bowl & cup, or opposite side of bowl).

    Keeping closed jaws over the dark-green mat (never over the bowl or cup) gives the wrist
    pocket camera a clean background for `check_pocket_occupied`.
    """
    bx, by = float(bowl_xy[0]), float(bowl_xy[1])
    cx, cy = float(cup_xy[0]), float(cup_xy[1])
    br = max(0.020, float(bowl_radius_m))
    cr = max(0.020, float(cup_radius_m))
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    bcfg = workspace_cfg.get("bowl_picking") or {}
    pitched_cfg = workspace_cfg.get("pitched_reach") or {}
    clear_margin = max(0.015, float(bcfg.get("pocket_check_clear_margin_m", 0.030)))
    fallback_margin = min(clear_margin, 0.020)

    dx, dy = cx - bx, cy - by
    dist_bc = math.hypot(dx, dy)
    if dist_bc > 1e-6:
        ux, uy = dx / dist_bc, dy / dist_bc
    else:
        r_b = math.hypot(bx, by) or 1.0
        ux, uy = -bx / r_b, -by / r_b
    px_u, py_u = -uy, ux

    # 1. Priority: open mat gap between the bowl and the cup
    between_cands: list[tuple[float, float]] = []
    if dist_bc >= br + cr + 2.0 * clear_margin:
        d_mid = 0.5 * (dist_bc + br - cr)
        for s_along in (0.0, 0.015, -0.015):
            for s_perp in (0.0, 0.025, -0.025, 0.045, -0.045):
                x_c = bx + ux * (d_mid + s_along) + px_u * s_perp
                y_c = by + uy * (d_mid + s_along) + py_u * s_perp
                if (
                    math.hypot(x_c - bx, y_c - by) >= br + clear_margin - 1e-6
                    and math.hypot(x_c - cx, y_c - cy) >= cr + clear_margin - 1e-6
                ):
                    between_cands.append((x_c, y_c))

    # 2. Fallback: opposite side of the bowl (away from cup), fanning outward only if needed
    far_cands: list[tuple[float, float]] = []
    opp_theta = math.atan2(-uy, -ux)
    for req_margin in (clear_margin, fallback_margin):
        for r_extra in (0.0, 0.015):
            r_off = br + req_margin + r_extra
            for ang_deg in (0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 95.0, -95.0):
                ang = opp_theta + math.radians(ang_deg)
                x_c = bx + r_off * math.cos(ang)
                y_c = by + r_off * math.sin(ang)
                if (
                    math.hypot(x_c - bx, y_c - by) >= br + req_margin - 1e-6
                    and math.hypot(x_c - cx, y_c - cy) >= cr + req_margin - 1e-6
                ):
                    far_cands.append((x_c, y_c))

    from src.skills.cup_fence import (
        CupFenceViolation,
        enforce_cup_fence,
        resolve_bowl_fence_spec,
        resolve_cup_fence_spec,
    )

    cup_spec = (
        resolve_cup_fence_spec(cup_xy, float(cup_rim_z_m), workspace_cfg, cup_radius_m=cr)
        if cup_rim_z_m is not None
        else None
    )
    bowl_spec = (
        resolve_bowl_fence_spec(bowl_xy, float(bowl_rim_z_m), workspace_cfg, bowl_radius_m=br)
        if bowl_rim_z_m is not None
        else None
    )

    pitch_cands: list[float] = []
    for p in (-90.0, preferred_pitch_deg, -85.0, -80.0, -70.0, -60.0):
        rp = round(float(p), 1)
        if rp not in pitch_cands:
            pitch_cands.append(rp)
    z_cands = (float(z_check_m), float(z_check_m) + 0.015)

    for cand_group in (between_cands, far_cands):
        for x_c, y_c in cand_group:
            r_xy = math.hypot(x_c, y_c)
            if r_xy < ik.r_min - 1e-6 or r_xy > ik.r_max + 1e-6:
                continue
            for pitch in pitch_cands:
                min_wz = float(pitched_cfg.get("min_wrist_z_m", 0.055)) if pitch > -89.9 else None
                for z_try in z_cands:
                    q_chk = _try_solve_ik_within_limits(
                        ik,
                        (x_c, y_c, z_try),
                        float(gripper_pct),
                        0.0,
                        pitch,
                        limits,
                        min_wrist_z_m=min_wz,
                    )
                    if q_chk is None:
                        continue
                    wps = [Waypoint("POCKET_CHECK", q_chk, duration_s=0.7)]
                    if cup_spec is not None or bowl_spec is not None:
                        try:
                            fres = enforce_cup_fence(
                                ik, wps, from_joints_deg, cup_spec, limits, bowl_spec=bowl_spec
                            )
                            return fres.waypoints
                        except CupFenceViolation:
                            continue
                    return wps
    return None


def build_bowl_probe_lift_waypoints(
    ik: SO101Kinematics,
    pick_xy: tuple[float, float],
    z_from_m: float,
    z_hover_m: float,
    gripper_pct: float,
    wrist_roll_deg: float,
    pitch_deg: float,
    existing_lift_wps: list[Waypoint],
    workspace_cfg: dict[str, Any],
    *,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
) -> list[Waypoint]:
    """Rebuild vertical lift steps from a deeper probed Z back up to LIFT_VERTICAL -> LIFT_CLEAR."""
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    pitched_cfg = workspace_cfg.get("pitched_reach") or {}
    z_step_m = float(pitched_cfg.get("z_step_m", 0.010))
    min_wrist_z = float(pitched_cfg.get("min_wrist_z_m", 0.055)) if pitch_deg > -89.9 else None

    tail_clear = [
        Waypoint(wp.label, {**wp.joints_deg, "gripper": float(gripper_pct)}, duration_s=wp.duration_s)
        for wp in existing_lift_wps
        if wp.label == "LIFT_CLEAR"
    ]
    if z_hover_m > z_from_m + 0.002:
        vert_wps = _build_vertical_z_steps(
            ik,
            float(pick_xy[0]),
            float(pick_xy[1]),
            float(z_from_m),
            float(z_hover_m),
            float(gripper_pct),
            float(wrist_roll_deg),
            float(pitch_deg),
            limits,
            step_m=z_step_m,
            min_wrist_z_m=min_wrist_z,
            final_label="LIFT_VERTICAL",
            mid_prefix="LIFT_VERTICAL_STEP",
            total_duration_s=0.65,
        )
        if vert_wps:
            return [*vert_wps, *tail_clear]

    return [
        Waypoint(wp.label, {**wp.joints_deg, "gripper": float(gripper_pct)}, duration_s=wp.duration_s)
        for wp in existing_lift_wps
    ]


def build_bowl_probe_reenter_waypoints(
    ik: SO101Kinematics,
    pick_xy: tuple[float, float],
    z_hover_m: float,
    z_target_m: float,
    open_pct: float,
    wrist_roll_deg: float,
    pitch_deg: float,
    from_joints_deg: dict[str, float],
    workspace_cfg: dict[str, Any],
    *,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    bowl_fence_xy: tuple[float, float] | None = None,
    bowl_rim_z_m: float | None = None,
    bowl_radius_m: float | None = None,
    cup_fence_xy: tuple[float, float] | None = None,
    cup_rim_z_m: float | None = None,
    cup_radius_m: float | None = None,
) -> tuple[dict[str, float], list[Waypoint]] | None:
    """Build fence-safe `(pre_grasp_pose, descend_wps)` to re-enter the bowl from LIFT_CLEAR at a deeper Z."""
    limits = joint_limits_deg if joint_limits_deg is not None else DEFAULT_JOINT_LIMITS_DEG
    pitched_cfg = workspace_cfg.get("pitched_reach") or {}
    z_step_m = float(pitched_cfg.get("z_step_m", 0.008))
    min_wrist_z = float(pitched_cfg.get("min_wrist_z_m", 0.055)) if pitch_deg > -89.9 else None

    pre_grasp = _try_solve_ik_within_limits(
        ik,
        (float(pick_xy[0]), float(pick_xy[1]), float(z_hover_m)),
        float(open_pct),
        float(wrist_roll_deg),
        float(pitch_deg),
        limits,
        min_wrist_z_m=min_wrist_z,
    )
    if pre_grasp is None:
        return None

    descend_wps = _build_vertical_z_steps(
        ik,
        float(pick_xy[0]),
        float(pick_xy[1]),
        float(z_hover_m),
        float(z_target_m),
        float(open_pct),
        float(wrist_roll_deg),
        float(pitch_deg),
        limits,
        step_m=z_step_m,
        min_wrist_z_m=min_wrist_z,
        final_label="DESCEND_TO_ITEM",
        mid_prefix="DESCEND_STEP",
        total_duration_s=0.70,
    )
    if not descend_wps:
        return None

    from src.skills.cup_fence import (
        check_joint_segment_bowl_fence,
        check_joint_segment_cup_fence,
        resolve_bowl_fence_spec,
        resolve_cup_fence_spec,
    )

    bowl_spec = (
        resolve_bowl_fence_spec(
            bowl_fence_xy, float(bowl_rim_z_m), workspace_cfg, bowl_radius_m=bowl_radius_m
        )
        if bowl_fence_xy is not None and bowl_rim_z_m is not None
        else None
    )
    cup_spec = (
        resolve_cup_fence_spec(
            cup_fence_xy, float(cup_rim_z_m), workspace_cfg, cup_radius_m=cup_radius_m
        )
        if cup_fence_xy is not None and cup_rim_z_m is not None
        else None
    )

    prev = from_joints_deg
    for wp in (Waypoint("PRE_GRASP", pre_grasp), *descend_wps):
        if bowl_spec is not None:
            if check_joint_segment_bowl_fence(ik, prev, wp.joints_deg, bowl_spec, allow_pick_mouth=True) < 0.0:
                return None
        if cup_spec is not None:
            if check_joint_segment_cup_fence(ik, prev, wp.joints_deg, cup_spec, allow_drop_mouth=False) < 0.0:
                return None
        prev = wp.joints_deg

    return pre_grasp, descend_wps


def build_cup_safe_waypoints(
    ik: SO101Kinematics,
    pick_xyz: tuple[float, float, float],
    cup_xyz: tuple[float, float, float],
    item_type: Literal["sugar_cube", "marshmallow", "rigid_object"],
    workspace_cfg: dict[str, Any],
    home_pose_deg: dict[str, float],
    close_pct_override: float | None = None,
    open_pct_override: float | None = None,
    wrist_roll_deg: float = 0.0,
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    cup_radius_m: float | None = None,
    cup_fence_xy: tuple[float, float] | None = None,
    bowl_rim_z_m: float | None = None,
    bowl_radius_m: float | None = None,
    bowl_fence_xy: tuple[float, float] | None = None,
    is_bowl_pick: bool | None = None,
    enforce_fence: bool = True,
) -> list[Waypoint]:
    """Build a collision-safe pick-and-drop sequence that clears the cup (and optional bowl) rims."""
    return resolve_cup_safe_plan(
        ik=ik,
        pick_xyz=pick_xyz,
        cup_xyz=cup_xyz,
        item_type=item_type,
        workspace_cfg=workspace_cfg,
        home_pose_deg=home_pose_deg,
        close_pct_override=close_pct_override,
        open_pct_override=open_pct_override,
        wrist_roll_deg=wrist_roll_deg,
        joint_limits_deg=joint_limits_deg,
        cup_radius_m=cup_radius_m,
        cup_fence_xy=cup_fence_xy,
        bowl_rim_z_m=bowl_rim_z_m,
        bowl_radius_m=bowl_radius_m,
        bowl_fence_xy=bowl_fence_xy,
        is_bowl_pick=is_bowl_pick,
        enforce_fence=enforce_fence,
    ).waypoints
