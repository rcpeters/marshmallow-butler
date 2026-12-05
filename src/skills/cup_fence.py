"""3D cup collision fence: multi-link capsule + wrist-camera validation and detour synthesis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.skills.ik_controller import SO101Kinematics, Waypoint

DROP_STAGE_LABELS = frozenset(
    {
        "TRANSIT_OVER_CUP",
        "DESCEND_TO_CUP_DROP",
        "RELEASE_IN_CUP",
        "RETRACT_ABOVE_CUP",
    }
)

BOWL_INTERIOR_STAGE_PREFIXES = (
    "DESCEND_STEP",
    "DESCEND_TO_ITEM",
    "GRASP_",
    "LIFT_VERTICAL",
)


@dataclass(frozen=True)
class BowlFenceSpec:
    """3D hollow-mouth keep-out cylinder for a tall supply bowl."""

    bowl_xy: tuple[float, float]
    bowl_rim_z_m: float
    inner_radius_m: float
    fence_radius_m: float
    fence_height_m: float
    rim_clearance_m: float = 0.006
    cam_rim_clearance_m: float = 0.015
    upper_arm_radius_m: float = 0.024
    forearm_radius_m: float = 0.024
    gripper_closed_radius_m: float = 0.020
    gripper_open_radius_m: float = 0.028
    cam_along_m: float = 0.045
    cam_up_m: float = 0.035
    cam_radius_m: float = 0.036
    spline_samples: int = 24


class CupFenceViolation(ValueError):
    """Raised when an item or trajectory cannot safely clear the cup cylinder."""

    def __init__(
        self,
        message: str,
        *,
        min_clearance_m: float = -1.0,
        stage: str = "",
        item_too_close: bool = False,
    ) -> None:
        super().__init__(message)
        self.min_clearance_m = float(min_clearance_m)
        self.stage = stage
        self.item_too_close = item_too_close


@dataclass(frozen=True)
class CupFenceSpec:
    """Vertical keep-out cylinder and physical arm/wrist-camera envelope radii."""

    cup_xy: tuple[float, float]
    cup_rim_z_m: float
    fence_radius_m: float
    fence_height_m: float
    drop_rim_clearance_m: float = 0.005
    cam_rim_clearance_m: float = 0.015
    upper_arm_radius_m: float = 0.024
    forearm_radius_m: float = 0.024
    gripper_closed_radius_m: float = 0.022
    gripper_open_radius_m: float = 0.034
    cam_along_m: float = 0.045
    cam_up_m: float = 0.035
    cam_radius_m: float = 0.040
    spline_samples: int = 24


@dataclass(frozen=True)
class FenceCheckResult:
    """Outcome of checking/detouring a full planned trajectory against a cup fence."""

    waypoints: list[Any]
    min_clearance_m: float
    detour_applied: bool
    detour_labels: tuple[str, ...] = ()


def resolve_cup_fence_spec(
    cup_xy: tuple[float, float],
    cup_rim_z_m: float,
    workspace_cfg: dict[str, Any],
    *,
    cup_radius_m: float | None = None,
) -> CupFenceSpec | None:
    """Build a `CupFenceSpec` from workspace config, or return None if `cup_fencing` is disabled."""
    fcfg = workspace_cfg.get("cup_fencing") or {}
    if not bool(fcfg.get("enabled", False)):
        return None
    r_base = (
        float(cup_radius_m)
        if cup_radius_m is not None
        else float(fcfg.get("default_cup_radius_m", 0.050))
    )
    r_base = max(
        float(fcfg.get("min_cup_radius_m", 0.035)),
        min(float(fcfg.get("max_cup_radius_m", 0.085)), r_base),
    )
    margin_xy = float(fcfg.get("cup_margin_xy_m", 0.025))
    margin_z = float(fcfg.get("cup_margin_z_m", 0.025))
    return CupFenceSpec(
        cup_xy=(float(cup_xy[0]), float(cup_xy[1])),
        cup_rim_z_m=float(cup_rim_z_m),
        fence_radius_m=r_base + margin_xy,
        fence_height_m=float(cup_rim_z_m) + margin_z,
        drop_rim_clearance_m=float(fcfg.get("drop_rim_clearance_m", 0.005)),
        cam_rim_clearance_m=float(fcfg.get("cam_rim_clearance_m", 0.015)),
        upper_arm_radius_m=float(fcfg.get("upper_arm_radius_m", 0.024)),
        forearm_radius_m=float(fcfg.get("forearm_radius_m", 0.024)),
        gripper_closed_radius_m=float(fcfg.get("gripper_closed_radius_m", 0.022)),
        gripper_open_radius_m=float(fcfg.get("gripper_open_radius_m", 0.034)),
        cam_along_m=float(fcfg.get("wrist_camera_along_m", 0.045)),
        cam_up_m=float(fcfg.get("wrist_camera_up_m", 0.035)),
        cam_radius_m=float(fcfg.get("wrist_camera_radius_m", 0.040)),
        spline_samples=max(8, int(fcfg.get("spline_samples_per_segment", 24))),
    )


def resolve_bowl_fence_spec(
    bowl_xy: tuple[float, float] | None,
    bowl_rim_z_m: float | None,
    workspace_cfg: dict[str, Any],
    *,
    bowl_radius_m: float | None = None,
    as_obstacle: bool = False,
) -> BowlFenceSpec | None:
    """Build a `BowlFenceSpec` from `bowl_picking` config (tight for in-bowl picks, solid keep-out when `as_obstacle=True`)."""
    if bowl_xy is None or bowl_rim_z_m is None:
        return None
    fcfg = workspace_cfg.get("cup_fencing") or {}
    bcfg = workspace_cfg.get("bowl_picking") or {}
    if not bool(bcfg.get("fence_enabled", fcfg.get("enabled", True))):
        return None
    r_base = (
        float(bowl_radius_m)
        if bowl_radius_m is not None
        else float(bcfg.get("default_bowl_radius_m", 0.065))
    )
    r_base = max(
        float(bcfg.get("min_bowl_radius_m", 0.040)),
        min(float(bcfg.get("max_bowl_radius_m", 0.120)), r_base),
    )
    wall_thick = float(bcfg.get("wall_thickness_m", 0.004))
    margin_xy = (
        float(bcfg.get("obstacle_margin_xy_m", 0.010))
        if as_obstacle
        else float(bcfg.get("bowl_margin_xy_m", 0.002))
    )
    margin_z = (
        float(bcfg.get("obstacle_margin_z_m", 0.012))
        if as_obstacle
        else float(bcfg.get("bowl_margin_z_m", 0.004))
    )
    grip_closed_r = (
        float(fcfg.get("gripper_closed_radius_m", 0.018))
        if as_obstacle
        else float(bcfg.get("gripper_closed_radius_m", 0.014))
    )
    grip_open_r = (
        float(fcfg.get("gripper_open_radius_m", 0.034))
        if as_obstacle
        else float(bcfg.get("gripper_open_radius_m", 0.018))
    )
    return BowlFenceSpec(
        bowl_xy=(float(bowl_xy[0]), float(bowl_xy[1])),
        bowl_rim_z_m=float(bowl_rim_z_m),
        inner_radius_m=max(0.025, r_base - wall_thick),
        fence_radius_m=r_base + margin_xy,
        fence_height_m=float(bowl_rim_z_m) + margin_z,
        rim_clearance_m=float(bcfg.get("rim_clearance_m", 0.003)),
        cam_rim_clearance_m=float(bcfg.get("cam_rim_clearance_m", 0.006)),
        upper_arm_radius_m=float(bcfg.get("upper_arm_radius_m", fcfg.get("upper_arm_radius_m", 0.022))),
        forearm_radius_m=float(bcfg.get("forearm_radius_m", fcfg.get("forearm_radius_m", 0.022))),
        gripper_closed_radius_m=grip_closed_r,
        gripper_open_radius_m=grip_open_r,
        cam_along_m=float(fcfg.get("wrist_camera_along_m", 0.045)),
        cam_up_m=float(fcfg.get("wrist_camera_up_m", 0.035)),
        cam_radius_m=float(bcfg.get("wrist_camera_radius_m", fcfg.get("wrist_camera_radius_m", 0.032))),
        spline_samples=max(8, int(fcfg.get("spline_samples_per_segment", 24))),
    )


def _point_cylinder_clearance(
    px: float,
    py: float,
    pz: float,
    cx: float,
    cy: float,
    cyl_r: float,
    cyl_z_max: float,
    radial_env: float,
    vert_bottom_env: float,
) -> float:
    d_xy = math.hypot(px - cx, py - cy) - (cyl_r + radial_env)
    d_z = (pz - vert_bottom_env) - cyl_z_max
    if d_xy >= 0.0 and d_z >= 0.0:
        return math.hypot(d_xy, d_z)
    return max(d_xy, d_z)


def _segment_cylinder_clearance(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    cx: float,
    cy: float,
    cyl_r: float,
    cyl_z_max: float,
    radial_env: float,
    vert0: float,
    vert1: float,
) -> float:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dz = p1[2] - p0[2]
    s_samples = [0.0, 0.25, 0.5, 0.75, 1.0]

    seg_len2_xy = dx * dx + dy * dy
    if seg_len2_xy > 1e-12:
        s_xy = -((p0[0] - cx) * dx + (p0[1] - cy) * dy) / seg_len2_xy
        if 0.0 < s_xy < 1.0:
            s_samples.append(s_xy)

    dv = vert1 - vert0
    denom_z = dz - dv
    if abs(denom_z) > 1e-9:
        s_rim = (cyl_z_max - (p0[2] - vert0)) / denom_z
        if 0.0 < s_rim < 1.0:
            s_samples.append(s_rim)

    min_c = float("inf")
    for s in s_samples:
        c = _point_cylinder_clearance(
            p0[0] + s * dx,
            p0[1] + s * dy,
            p0[2] + s * dz,
            cx,
            cy,
            cyl_r,
            cyl_z_max,
            radial_env,
            vert0 + s * dv,
        )
        if c < min_c:
            min_c = c
    return min_c


def pose_cup_fence_clearance(
    ik: SO101Kinematics,
    joints_deg: dict[str, float],
    spec: CupFenceSpec,
    *,
    allow_drop_mouth: bool = False,
) -> float:
    """Return signed minimum clearance (meters; <0 violates) from all arm links and wrist camera to cup."""
    geom = ik.solve_link_geometry(joints_deg, cam_along_m=spec.cam_along_m, cam_up_m=spec.cam_up_m)
    cx, cy = spec.cup_xy
    jaw_r = (
        spec.gripper_open_radius_m
        if float(joints_deg.get("gripper", 0.0)) > 8.0
        else spec.gripper_closed_radius_m
    )

    body_z_max = (
        spec.cup_rim_z_m + spec.drop_rim_clearance_m if allow_drop_mouth else spec.fence_height_m
    )
    cam_z_max = (
        spec.cup_rim_z_m + spec.cam_rim_clearance_m if allow_drop_mouth else spec.fence_height_m
    )

    c_upper = _segment_cylinder_clearance(
        geom.shoulder,
        geom.elbow,
        cx,
        cy,
        spec.fence_radius_m,
        body_z_max,
        spec.upper_arm_radius_m,
        spec.upper_arm_radius_m,
        spec.upper_arm_radius_m,
    )
    c_fore = _segment_cylinder_clearance(
        geom.elbow,
        geom.wrist,
        cx,
        cy,
        spec.fence_radius_m,
        body_z_max,
        spec.forearm_radius_m,
        spec.forearm_radius_m,
        spec.forearm_radius_m,
    )
    # Jaw tip is already the lowest physical jaw point; flare radius applies radially, not below the tip
    c_grip = _segment_cylinder_clearance(
        geom.wrist,
        geom.tip,
        cx,
        cy,
        spec.fence_radius_m,
        body_z_max,
        jaw_r,
        spec.forearm_radius_m,
        0.004,
    )
    c_cam = _point_cylinder_clearance(
        geom.camera[0],
        geom.camera[1],
        geom.camera[2],
        cx,
        cy,
        spec.fence_radius_m,
        cam_z_max,
        spec.cam_radius_m,
        spec.cam_radius_m,
    )
    return min(c_upper, c_fore, c_grip, c_cam)


def _point_hollow_bowl_clearance(
    px: float,
    py: float,
    pz: float,
    bx: float,
    by: float,
    inner_r: float,
    outer_r: float,
    rim_z: float,
    radial_env: float,
    vert_bottom_env: float,
) -> float:
    """Signed clearance to a hollow cylinder wall (open interior inside inner_r below rim_z)."""
    d_center = math.hypot(px - bx, py - by)
    d_z = (pz - vert_bottom_env) - rim_z
    d_out = d_center - (outer_r + radial_env)
    d_in = inner_r - (d_center + radial_env)
    if d_z >= 0.0:
        if d_out >= 0.0:
            return math.hypot(d_out, d_z)
        if d_in >= 0.0:
            return math.hypot(d_in, d_z)
        return d_z
    return max(d_z, d_out, d_in)


def _segment_hollow_bowl_clearance(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    bx: float,
    by: float,
    inner_r: float,
    outer_r: float,
    rim_z: float,
    radial_env: float,
    vert0: float,
    vert1: float,
) -> float:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dz = p1[2] - p0[2]
    dv = vert1 - vert0
    s_samples = [0.0, 0.25, 0.5, 0.75, 1.0]
    denom_z = dz - dv
    if abs(denom_z) > 1e-9:
        s_rim = (rim_z - (p0[2] - vert0)) / denom_z
        if 0.0 < s_rim < 1.0:
            s_samples.append(s_rim)
    min_c = float("inf")
    for s in s_samples:
        c = _point_hollow_bowl_clearance(
            p0[0] + s * dx,
            p0[1] + s * dy,
            p0[2] + s * dz,
            bx,
            by,
            inner_r,
            outer_r,
            rim_z,
            radial_env,
            vert0 + s * dv,
        )
        if c < min_c:
            min_c = c
    return min_c


def pose_bowl_fence_clearance(
    ik: SO101Kinematics,
    joints_deg: dict[str, float],
    spec: BowlFenceSpec,
    *,
    allow_pick_mouth: bool = False,
) -> float:
    """Return signed minimum clearance (meters; <0 violates) from all arm links and wrist camera to bowl."""
    geom = ik.solve_link_geometry(joints_deg, cam_along_m=spec.cam_along_m, cam_up_m=spec.cam_up_m)
    bx, by = spec.bowl_xy
    jaw_r = (
        spec.gripper_open_radius_m
        if float(joints_deg.get("gripper", 0.0)) > 8.0
        else spec.gripper_closed_radius_m
    )

    body_z_max = (
        spec.bowl_rim_z_m + spec.rim_clearance_m if allow_pick_mouth else spec.fence_height_m
    )
    cam_z_max = (
        spec.bowl_rim_z_m + spec.cam_rim_clearance_m if allow_pick_mouth else spec.fence_height_m
    )

    c_upper = _segment_cylinder_clearance(
        geom.shoulder,
        geom.elbow,
        bx,
        by,
        spec.fence_radius_m,
        body_z_max,
        spec.upper_arm_radius_m,
        spec.upper_arm_radius_m,
        spec.upper_arm_radius_m,
    )
    c_fore = _segment_cylinder_clearance(
        geom.elbow,
        geom.wrist,
        bx,
        by,
        spec.fence_radius_m,
        body_z_max,
        spec.forearm_radius_m,
        spec.forearm_radius_m,
        spec.forearm_radius_m,
    )
    if allow_pick_mouth:
        c_grip = _segment_hollow_bowl_clearance(
            geom.wrist,
            geom.tip,
            bx,
            by,
            spec.inner_radius_m,
            spec.fence_radius_m,
            body_z_max,
            jaw_r,
            spec.forearm_radius_m,
            0.004,
        )
    else:
        c_grip = _segment_cylinder_clearance(
            geom.wrist,
            geom.tip,
            bx,
            by,
            spec.fence_radius_m,
            body_z_max,
            jaw_r,
            spec.forearm_radius_m,
            0.004,
        )
    c_cam = _point_cylinder_clearance(
        geom.camera[0],
        geom.camera[1],
        geom.camera[2],
        bx,
        by,
        spec.fence_radius_m,
        cam_z_max,
        spec.cam_radius_m,
        spec.cam_radius_m,
    )
    return min(c_upper, c_fore, c_grip, c_cam)


def check_joint_segment_bowl_fence(
    ik: SO101Kinematics,
    q0: dict[str, float],
    q1: dict[str, float],
    spec: BowlFenceSpec,
    *,
    allow_pick_mouth: bool = False,
) -> float:
    """Sample cosine joint interpolation q0 -> q1 and return minimum signed bowl fence clearance (m)."""
    n = spec.spline_samples
    min_c = float("inf")
    keys = tuple(q0.keys())
    for i in range(n + 1):
        t = i / n
        alpha = 0.5 * (1.0 - math.cos(math.pi * t))
        qi = {k: float(q0[k]) + (float(q1[k]) - float(q0[k])) * alpha for k in keys}
        c = pose_bowl_fence_clearance(ik, qi, spec, allow_pick_mouth=allow_pick_mouth)
        if c < min_c:
            min_c = c
            if min_c < -0.05:
                break
    return min_c


def check_joint_segment_cup_fence(
    ik: SO101Kinematics,
    q0: dict[str, float],
    q1: dict[str, float],
    spec: CupFenceSpec,
    *,
    allow_drop_mouth: bool = False,
) -> float:
    """Sample cosine joint interpolation q0 -> q1 and return minimum signed fence clearance (m)."""
    n = spec.spline_samples
    min_c = float("inf")
    keys = tuple(q0.keys())
    for i in range(n + 1):
        t = i / n
        alpha = 0.5 * (1.0 - math.cos(math.pi * t))
        qi = {k: float(q0[k]) + (float(q1[k]) - float(q0[k])) * alpha for k in keys}
        c = pose_cup_fence_clearance(ik, qi, spec, allow_drop_mouth=allow_drop_mouth)
        if c < min_c:
            min_c = c
            if min_c < -0.05:
                break
    return min_c


def _joint_travel_deg(seq: list[dict[str, float]]) -> float:
    total = 0.0
    for a, b in zip(seq, seq[1:]):
        total += sum(abs(float(b[k]) - float(a[k])) for k in a if k != "gripper")
    return total


def _is_drop_transition(label: str, prev_label: str) -> bool:
    return (
        label in DROP_STAGE_LABELS
        or label.startswith("DESCEND_TO_CUP_STEP_")
        or (prev_label in DROP_STAGE_LABELS and label in DROP_STAGE_LABELS)
    )


def _is_bowl_pick_transition(label: str, prev_label: str) -> bool:
    is_interior = label.startswith(BOWL_INTERIOR_STAGE_PREFIXES)
    prev_is_interior = prev_label.startswith(BOWL_INTERIOR_STAGE_PREFIXES)
    return is_interior or (prev_is_interior and label == "LIFT_CLEAR")


def _solve_safe_ik_pose(
    ik: SO101Kinematics,
    x_m: float,
    y_m: float,
    z_m: float,
    gripper_pct: float,
    wrist_roll_deg: float,
    pitch_deg: float,
    limits: dict[str, tuple[float, float]] | None,
) -> dict[str, float] | None:
    try:
        j = ik.solve_ik(
            x_m,
            y_m,
            z_m,
            gripper_pct=gripper_pct,
            wrist_roll_deg=wrist_roll_deg,
            pitch_deg=pitch_deg,
        )
    except ValueError:
        return None
    if limits is None:
        return j
    for k, (lo, hi) in limits.items():
        val = j.get(k)
        if val is None or val < lo - 1e-6 or val > hi + 1e-6:
            return None
    return j


def _candidate_detour_waypoints(
    ik: SO101Kinematics,
    q_start: dict[str, float],
    q_end: dict[str, float],
    spec: CupFenceSpec,
    limits: dict[str, tuple[float, float]] | None,
    *,
    is_return_home: bool,
    base_label: str,
) -> list[list[Waypoint]]:
    from src.skills.ik_controller import Waypoint

    x0, y0, z0 = ik.solve_fk(q_start)
    x1, y1, z1 = ik.solve_fk(q_end)
    cx, cy = spec.cup_xy
    pan_cup = math.atan2(cy, cx)
    pan_0 = math.atan2(y0, x0) if math.hypot(x0, y0) > 1e-4 else 0.0
    pan_1 = math.atan2(y1, x1) if math.hypot(x1, y1) > 1e-4 else 0.0
    r0 = math.hypot(x0, y0)
    r1 = math.hypot(x1, y1)
    r_cup = math.hypot(cx, cy)

    grip = float(q_start.get("gripper", 0.0))
    roll_mid = 0.0
    z_over = max(spec.fence_height_m + spec.cam_radius_m + 0.020, z0, z1, 0.135)
    z_standoff = max(spec.fence_height_m + 0.015, min(0.145, max(z0, z1, 0.115)))

    candidates: list[list[Waypoint]] = []

    def try_pose(x: float, y: float, z: float) -> dict[str, float] | None:
        for p in (-90.0, -75.0, -55.0, -35.0, -20.0):
            sol = _solve_safe_ik_pose(ik, x, y, z, grip, roll_mid, p, limits)
            if sol is not None:
                return sol
        return None

    # 1. Pure lift-over at start, destination, or midpoint
    q_hi_start = try_pose(x0, y0, z_over)
    q_hi_end = try_pose(x1, y1, z_over)
    if q_hi_start is not None:
        candidates.append([Waypoint(f"{base_label}_LIFT", q_hi_start, duration_s=0.8)])
    if q_hi_end is not None:
        candidates.append([Waypoint(f"{base_label}_OVERFLY", q_hi_end, duration_s=0.8)])
    if q_hi_start is not None and q_hi_end is not None:
        candidates.append(
            [
                Waypoint(f"{base_label}_LIFT", q_hi_start, duration_s=0.75),
                Waypoint(f"{base_label}_OVERFLY", q_hi_end, duration_s=0.75),
            ]
        )

    # 2. Inner radial standoff (keeps r inside cup's near wall before/after folding home)
    r_inner = min(max(ik.r_min + 0.01, r_cup - spec.fence_radius_m - 0.045), 0.175)
    if r_inner >= ik.r_min + 0.005:
        for p_ref in (pan_0, pan_1, 0.0):
            q_in = try_pose(r_inner * math.cos(p_ref), r_inner * math.sin(p_ref), z_standoff)
            if q_in is not None:
                candidates.append([Waypoint(f"{base_label}_INNER_CLEAR", q_in, duration_s=0.8)])
                if q_hi_start is not None:
                    candidates.append(
                        [
                            Waypoint(f"{base_label}_LIFT", q_hi_start, duration_s=0.7),
                            Waypoint(f"{base_label}_INNER_CLEAR", q_in, duration_s=0.7),
                        ]
                    )

    # 3. Lateral pan-around bypass (swing out of cup's angular sector on shorter side)
    delta_signs = (1.0, -1.0) if (math.sin(pan_0 - pan_cup) + math.sin(pan_1 - pan_cup)) >= 0.0 else (-1.0, 1.0)
    side_radii = [r for r in (max(ik.r_min + 0.02, min(r0, 0.24)), max(ik.r_min + 0.02, min(r1, 0.24)), 0.18) if ik.r_min <= r <= ik.r_max]
    for sgn in delta_signs:
        for ang_deg in (40.0, 60.0, 80.0):
            p_side = pan_cup + sgn * math.radians(ang_deg)
            for rad in side_radii:
                for z_try in (z_over, z_standoff):
                    q_side = try_pose(rad * math.cos(p_side), rad * math.sin(p_side), z_try)
                    if q_side is not None:
                        candidates.append([Waypoint(f"{base_label}_PAN_DETOUR", q_side, duration_s=0.85)])
                        if is_return_home and q_hi_start is not None:
                            candidates.append(
                                [
                                    Waypoint(f"{base_label}_LIFT", q_hi_start, duration_s=0.7),
                                    Waypoint(f"{base_label}_PAN_DETOUR", q_side, duration_s=0.75),
                                ]
                            )

    # 4. Partial-fold safe intermediate (high shoulder/elbow unfold clear of cup before closing home)
    if is_return_home:
        for sgn in delta_signs:
            for ang_deg in (45.0, 75.0):
                p_deg = math.degrees(pan_cup) + sgn * ang_deg
                sol_fold = {
                    "shoulder_pan": ik.signs["shoulder_pan"] * p_deg + ik.offsets["shoulder_pan"],
                    "shoulder_lift": -50.0,
                    "elbow_flex": 120.0,
                    "wrist_flex": -70.0,
                    "wrist_roll": 0.0,
                    "gripper": grip,
                }
                if limits is None or all(lo - 1e-6 <= sol_fold[k] <= hi + 1e-6 for k, (lo, hi) in limits.items()):
                    candidates.append([Waypoint(f"{base_label}_FOLD_CLEAR", sol_fold, duration_s=0.85)])

    return candidates


def enforce_cup_fence(
    ik: SO101Kinematics,
    waypoints: list[Waypoint],
    home_pose_deg: dict[str, float],
    spec: CupFenceSpec | None,
    limits: dict[str, tuple[float, float]] | None = None,
    *,
    bowl_spec: BowlFenceSpec | None = None,
    allow_bowl_pick_mouth: bool = True,
) -> FenceCheckResult:
    """Verify full cosine-interpolated waypoint path against cup (and optional bowl) fences, injecting safe detours."""
    if not waypoints or (spec is None and bowl_spec is None):
        return FenceCheckResult(waypoints=list(waypoints), min_clearance_m=float("inf"), detour_applied=False)

    # Step 1: Pick-site corridor must clear cup strictly and clear bowl (hollow-mouth when picking from bowl, solid keep-out on mat picks)
    for wp in waypoints:
        if wp.label == "PRE_GRASP" or wp.label.startswith(("DESCEND_TO_ITEM", "DESCEND_STEP", "GRASP_", "LIFT_VERTICAL")):
            if spec is not None:
                c = pose_cup_fence_clearance(ik, wp.joints_deg, spec, allow_drop_mouth=False)
                if c < 0.0:
                    raise CupFenceViolation(
                        f"Target item sits inside the cup safety fence at {wp.label} (clearance {c * 1000.0:.1f}mm).",
                        min_clearance_m=c,
                        stage=wp.label,
                        item_too_close=True,
                    )
            if bowl_spec is not None:
                cb = pose_bowl_fence_clearance(ik, wp.joints_deg, bowl_spec, allow_pick_mouth=allow_bowl_pick_mouth)
                if cb < 0.0:
                    raise CupFenceViolation(
                        f"Target item sits too close to the bowl wall/rim at {wp.label} (clearance {cb * 1000.0:.1f}mm).",
                        min_clearance_m=cb,
                        stage=wp.label,
                        item_too_close=True,
                    )

    def _segment_clearance(
        qa: dict[str, float],
        qb: dict[str, float],
        *,
        drop_mode: bool,
        bowl_mouth_mode: bool,
    ) -> float:
        c_val = float("inf")
        if spec is not None:
            c_val = min(c_val, check_joint_segment_cup_fence(ik, qa, qb, spec, allow_drop_mouth=drop_mode))
        if bowl_spec is not None:
            c_val = min(c_val, check_joint_segment_bowl_fence(ik, qa, qb, bowl_spec, allow_pick_mouth=bowl_mouth_mode))
        return c_val

    def _spec_for_detour(qa: dict[str, float], qb: dict[str, float], drop_mode: bool, bowl_mouth_mode: bool) -> CupFenceSpec:
        if bowl_spec is not None:
            cb = check_joint_segment_bowl_fence(ik, qa, qb, bowl_spec, allow_pick_mouth=bowl_mouth_mode)
            cc = (
                check_joint_segment_cup_fence(ik, qa, qb, spec, allow_drop_mouth=drop_mode)
                if spec is not None
                else float("inf")
            )
            if cb < cc:
                return CupFenceSpec(
                    cup_xy=bowl_spec.bowl_xy,
                    cup_rim_z_m=bowl_spec.bowl_rim_z_m,
                    fence_radius_m=bowl_spec.fence_radius_m,
                    fence_height_m=bowl_spec.fence_height_m,
                    drop_rim_clearance_m=bowl_spec.rim_clearance_m,
                    cam_rim_clearance_m=bowl_spec.cam_rim_clearance_m,
                    upper_arm_radius_m=bowl_spec.upper_arm_radius_m,
                    forearm_radius_m=bowl_spec.forearm_radius_m,
                    gripper_closed_radius_m=bowl_spec.gripper_closed_radius_m,
                    gripper_open_radius_m=bowl_spec.gripper_open_radius_m,
                    cam_along_m=bowl_spec.cam_along_m,
                    cam_up_m=bowl_spec.cam_up_m,
                    cam_radius_m=bowl_spec.cam_radius_m,
                    spline_samples=bowl_spec.spline_samples,
                )
        assert spec is not None
        return spec

    out_wps: list[Waypoint] = []
    detour_labels: list[str] = []
    min_clearance = float("inf")
    prev_q = dict(home_pose_deg)
    prev_label = "HOME"

    for wp in waypoints:
        drop_mode = _is_drop_transition(wp.label, prev_label)
        bowl_mouth_mode = allow_bowl_pick_mouth and _is_bowl_pick_transition(wp.label, prev_label)
        c_seg = _segment_clearance(prev_q, wp.joints_deg, drop_mode=drop_mode, bowl_mouth_mode=bowl_mouth_mode)
        if c_seg >= 0.0:
            min_clearance = min(min_clearance, c_seg)
            out_wps.append(wp)
            prev_q = wp.joints_deg
            prev_label = wp.label
            continue

        # Attempt automatic 1- or 2-waypoint detour validated against BOTH cup and bowl fences
        best_seq: list[Waypoint] | None = None
        best_cost = float("inf")
        best_clear = -1.0
        base_lbl = "CUP_DETOUR" if wp.label != "RETURN_HOME" else "HOME_DETOUR"
        primary_spec = _spec_for_detour(prev_q, wp.joints_deg, drop_mode, bowl_mouth_mode)
        cands = _candidate_detour_waypoints(
            ik,
            prev_q,
            wp.joints_deg,
            primary_spec,
            limits,
            is_return_home=(wp.label == "RETURN_HOME"),
            base_label=base_lbl,
        )
        if spec is not None and primary_spec is not spec:
            cands.extend(
                _candidate_detour_waypoints(
                    ik,
                    prev_q,
                    wp.joints_deg,
                    spec,
                    limits,
                    is_return_home=(wp.label == "RETURN_HOME"),
                    base_label=base_lbl,
                )
            )
        for cand in cands:
            full_q = [prev_q, *[d.joints_deg for d in cand], wp.joints_deg]
            ok = True
            cand_min = float("inf")
            for idx, (qa, qb) in enumerate(zip(full_q, full_q[1:])):
                seg_drop = drop_mode and (idx == len(full_q) - 2)
                seg_bowl = bowl_mouth_mode and (idx == len(full_q) - 2)
                cs = _segment_clearance(qa, qb, drop_mode=seg_drop, bowl_mouth_mode=seg_bowl)
                cand_min = min(cand_min, cs)
                if cs < 0.0:
                    ok = False
                    break
            if ok:
                cost = _joint_travel_deg(full_q)
                if cost < best_cost:
                    best_cost = cost
                    best_seq = cand
                    best_clear = cand_min

        if best_seq is None:
            raise CupFenceViolation(
                f"Cannot find fence-safe detour for {prev_label} -> {wp.label} (clearance {c_seg * 1000.0:.1f}mm).",
                min_clearance_m=c_seg,
                stage=wp.label,
                item_too_close=False,
            )

        for dwp in best_seq:
            out_wps.append(dwp)
            detour_labels.append(dwp.label)
        out_wps.append(wp)
        min_clearance = min(min_clearance, best_clear)
        prev_q = wp.joints_deg
        prev_label = wp.label

    return FenceCheckResult(
        waypoints=out_wps,
        min_clearance_m=min_clearance,
        detour_applied=bool(detour_labels),
        detour_labels=tuple(detour_labels),
    )
