"""Main orchestrator bridging local voice gatekeeper -> Gemini 4 Hydrogen -> SO-101."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Literal

import cv2

from src.brain.gemini_hydrogen import BowlMeasureResponse, GeminiHydrogenBrain, PickDropAction, PlanResponse
from src.config import load_hardware_config
from src.hardware.arm import SafeSO101Arm
from src.hardware.cameras import DualCameraRig, LensCoverCheckResult, detect_lens_cover
from src.skills.calibration import MatCalibration
from src.skills.cup_fence import CupFenceViolation, check_joint_segment_cup_fence, resolve_cup_fence_spec
from src.skills.ik_controller import (
    SO101Kinematics,
    Waypoint,
    build_bowl_probe_lift_waypoints,
    build_bowl_probe_reenter_waypoints,
    build_cup_safe_waypoints,
    parse_joint_limits,
    resolve_cup_safe_plan,
    solve_bowl_view_waypoints,
)
from src.skills.pick_planner import (
    ResolvedActionTargets,
    annotate_action_overlay,
    compute_action_targets,
    mark_rejected_pick_overlay,
    resolve_action_contact_cfg,
    save_debug_overlay,
)
from src.skills.wrist_vision import (
    check_pocket_occupied,
    detect_target_in_wrist_frame,
    grip_delta_to_base_xy,
    resolve_wrist_servo_cfg,
)
from src.voice.audio_pipeline import WhisperASRClient
from src.voice.gatekeeper import VoiceGatekeeper, fast_match_transcript

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MeasuredBowl:
    """Cached physical bowl dimensions measured from an angled wrist-camera glance."""

    center_xy: tuple[float, float]
    rim_height_mm: int
    diameter_mm: int | None
    radius_m: float
    item_center_z_mm: int | None = None


class _LensCoverBlockedError(RuntimeError):
    """Raised to abort the active pick immediately when an already-captured frame shows a lens cover."""


class DrinkAssistantOrchestrator:
    """Executes zero-shot tabletop pick-and-drop requests (treats and small objects)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        calibration: MatCalibration,
        brain: GeminiHydrogenBrain,
        cameras: DualCameraRig,
        arm: SafeSO101Arm,
        gatekeeper: VoiceGatekeeper | None = None,
        verify_drops: bool | None = None,
        mode: str = "toy",
    ) -> None:
        del mode
        self.cfg = cfg
        self.calibration = calibration
        self.brain = brain
        self.cameras = cameras
        self.arm = arm
        self.gatekeeper = gatekeeper
        brain_cfg = cfg.get("brain") or {}
        self.verify_drops = (
            bool(brain_cfg.get("verify_drops", True))
            if verify_drops is None
            else bool(verify_drops)
        )
        self.mode: str = "toy"
        self.kinematics = SO101Kinematics(cfg["kinematics"])
        self._measured_bowl: MeasuredBowl | None = None

    def _assert_frame_uncovered(
        self,
        frame: Any,
        camera_name: str,
        *,
        move_home_first: bool = False,
    ) -> None:
        """Fail fast if an already-captured frame indicates the camera lens cover is on."""
        cams_cfg = self.cfg.get("cameras")
        if not isinstance(cams_cfg, dict):
            return
        cover_cfg = cams_cfg.get("lens_cover_check") or {}
        if not bool(cover_cfg.get("enabled", True)):
            return
        if frame is None or not hasattr(frame, "shape"):
            return
        res = detect_lens_cover(frame, camera_name, cover_cfg)
        if not res.covered:
            return
        logger.warning(
            "Per-pick lens-cover check detected blocked %s camera: %s "
            "(mean=%.1f, std=%.1f, range=%.1f, lap=%.1f); aborting.",
            camera_name,
            res.reason,
            res.mean_luma,
            res.std_luma,
            res.dynamic_range,
            res.laplacian_var,
        )
        if move_home_first:
            try:
                self.arm.move_home()
            except Exception as exc:
                logger.warning("Failed to return home after lens-cover abort (%s)", exc)
        raise _LensCoverBlockedError(
            f"Pardon me, it looks like the {camera_name} camera lens cover is still on. "
            "Please remove it and ask me again."
        )

    def _bowl_context_prompt(self) -> str:
        """Return cached bowl measurement hint for subsequent single-image Gemini calls."""
        b = self._measured_bowl
        if b is None:
            return ""
        diam_str = f", outer rim diameter ~{b.diameter_mm} mm" if b.diameter_mm else ""
        center_str = f", last observed treat center height ~{b.item_center_z_mm} mm" if b.item_center_z_mm is not None else ""
        return (
            f"Known supply bowl measurement (if the bowl is still in the same spot): "
            f"rim height = {b.rim_height_mm} mm{diam_str}{center_str}. "
            "Use this measured bowl_rim_height_mm if picking from this bowl, and estimate current item_center_z_mm relative to it."
        )

    def _call_plan_task(self, overhead_jpeg: bytes, query: str) -> PlanResponse:
        bowl_ctx = self._bowl_context_prompt()
        if bowl_ctx:
            return self.brain.plan_task(overhead_jpeg, query, mode=self.mode, bowl_context=bowl_ctx)
        return self.brain.plan_task(overhead_jpeg, query, mode=self.mode)

    def _apply_measured_bowl(
        self,
        action: PickDropAction,
        *,
        override_item_center: bool = False,
    ) -> PickDropAction:
        """Apply cached measured bowl rim height (and freshly measured item_center_z) to a bowl action."""
        b = self._measured_bowl
        if b is None or (action.bowl_box is None and action.bowl_rim_height_mm is None):
            return action
        updates: dict[str, Any] = {"bowl_rim_height_mm": b.rim_height_mm}
        if override_item_center and b.item_center_z_mm is not None:
            updates["item_center_z_mm"] = b.item_center_z_mm
        return action.model_copy(update=updates)

    def _maybe_measure_bowl(
        self,
        actions: list[PickDropAction],
        frame: Any,
    ) -> bool:
        """Slide the wrist camera to a side view to measure a new or moved supply bowl.

        Returns True if a fresh measurement was performed on this call.
        """
        if frame is None or self.brain is None:
            return False
        ws = self.cfg.get("workspace") or {}
        bcfg = ws.get("bowl_picking") or {}
        if not bool(bcfg.get("side_measure_enabled", True)):
            return False
        first_bowl = next(
            (a for a in actions if a.bowl_box is not None or a.bowl_rim_height_mm is not None),
            None,
        )
        if first_bowl is None:
            return False

        t_init = compute_action_targets(self.cfg, self.calibration, first_bowl, mode=self.mode)
        bowl_xy = t_init.bowl_fence_xy or (t_init.pick_xyz[0], t_init.pick_xyz[1])
        move_thresh = float(bcfg.get("remeasure_distance_m", 0.045))
        if self._measured_bowl is not None:
            dist = math.hypot(
                bowl_xy[0] - self._measured_bowl.center_xy[0],
                bowl_xy[1] - self._measured_bowl.center_xy[1],
            )
            if dist <= move_thresh:
                logger.info(
                    "Using cached bowl measurement (rim=%dmm, diam=%smm, shift=%.1fmm <= %.0fmm).",
                    self._measured_bowl.rim_height_mm,
                    self._measured_bowl.diameter_mm if self._measured_bowl.diameter_mm is not None else "n/a",
                    dist * 1000.0,
                    move_thresh * 1000.0,
                )
                return False

        est_rim_z = t_init.bowl_rim_z_m or float(bcfg.get("default_bowl_rim_z_m", 0.080))
        est_r = t_init.bowl_radius_m or float(bcfg.get("default_bowl_radius_m", 0.065))
        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        view_res = solve_bowl_view_waypoints(
            self.kinematics,
            bowl_xy=bowl_xy,
            bowl_radius_m=est_r,
            est_bowl_rim_z_m=est_rim_z,
            home_pose_deg=self.arm.home_pose_deg,
            workspace_cfg=ws,
            joint_limits_deg=joint_limits,
            cup_xy=t_init.cup_fence_xy,
            cup_rim_z_m=t_init.cup_xyz[2],
            cup_radius_m=t_init.cup_radius_m,
        )
        if view_res is None:
            logger.warning("No fence-safe side-view standoff reachable for bowl at %s; using overhead estimate.", bowl_xy)
            return False

        view_wps, cam_z_m = view_res
        self._speak("One moment, I'm measuring the bowl.")
        try:
            self.arm.execute_waypoints(view_wps)
            side_frame = self.cameras.capture_wrist()
        except Exception as exc:
            logger.warning("Bowl side-view capture failed (%s); falling back to overhead estimate.", exc)
            self.arm.move_home()
            return False
        self.arm.move_home()
        self._assert_frame_uncovered(side_frame, "wrist")

        debug_dir = Path(str((ws.get("wrist_servo") or {}).get("debug_dir", "data")))
        try:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / "bowl_measure_debug.jpg"), side_frame)
        except Exception:
            pass

        try:
            overhead_jpeg = self._encode_brain_jpeg(frame, "plan")
            side_jpeg = self._encode_brain_jpeg(side_frame, "plan")
            meas = self.brain.measure_bowl(
                overhead_jpeg,
                side_jpeg,
                camera_z_mm=int(round(cam_z_m * 1000.0)),
                item_type=first_bowl.item_type,
            )
        except Exception as exc:
            logger.warning("Gemini bowl measurement failed (%s); using overhead estimate.", exc)
            return False
        if not isinstance(meas, BowlMeasureResponse):
            return False

        meas_r = (meas.bowl_diameter_mm / 2000.0) if meas.bowl_diameter_mm else est_r
        self._measured_bowl = MeasuredBowl(
            center_xy=bowl_xy,
            rim_height_mm=meas.bowl_rim_height_mm,
            diameter_mm=meas.bowl_diameter_mm,
            radius_m=meas_r,
            item_center_z_mm=meas.item_center_z_mm,
        )
        logger.info(
            "Measured bowl at (%.3f, %.3f): rim=%dmm, diam=%smm, center_z=%smm, fill=%s (%s)",
            bowl_xy[0],
            bowl_xy[1],
            meas.bowl_rim_height_mm,
            meas.bowl_diameter_mm if meas.bowl_diameter_mm is not None else "n/a",
            meas.item_center_z_mm if meas.item_center_z_mm is not None else "n/a",
            meas.fill_level,
            meas.reason,
        )
        return True

    def _speak(self, message: str) -> None:
        if not message:
            return
        print(f"[ROBOT] {message}")
        if self.gatekeeper is not None:
            self.gatekeeper.speak(message)

    def _split_action_waypoints(self, waypoints: list[Waypoint]) -> tuple[list[Waypoint], list[Waypoint], list[Waypoint]]:
        """Split a pick-and-drop sequence into pre-grasp, pick-and-lift, and transit-home stages."""
        pre_idx = next((i for i, w in enumerate(waypoints) if w.label == "PRE_GRASP"), None)
        transit_idx = next((i for i, w in enumerate(waypoints) if w.label == "TRANSIT_OVER_CUP"), None)
        if pre_idx is None or transit_idx is None or transit_idx <= pre_idx:
            return waypoints, [], []
        return waypoints[: pre_idx + 1], waypoints[pre_idx + 1 : transit_idx], waypoints[transit_idx:]

    def _wrist_nudge_pick_xy(
        self,
        action: PickDropAction,
        t: ResolvedActionTargets,
        waypoints: list[Waypoint],
    ) -> tuple[ResolvedActionTargets, list[Waypoint], Any]:
        """Run up to `max_nudge_passes` wrist captures/nudges at PRE_GRASP for closed-loop centering."""
        ws = self.cfg["workspace"]
        effective_ws = {
            **ws,
            "cup_rim_z_m": t.cup_xyz[2],
            "cup_drop_z_m": t.cup_drop_z_m,
            "transit_z_m": t.transit_z_m,
        }
        scfg = resolve_wrist_servo_cfg(ws, pitch_deg=t.pick_pitch_deg)
        if not scfg.get("enabled", False):
            return t, waypoints, None

        t_cur = t
        rebuilt = waypoints
        open_frame: Any = None
        max_passes = max(1, int(scfg.get("max_nudge_passes", 2)))
        min_shift = float(scfg.get("min_correction_m", 0.001))
        max_shift = float(scfg.get("max_correction_m", 0.022))
        debug_dir = Path(str(scfg.get("debug_dir", "data")))
        debug_dir.mkdir(parents=True, exist_ok=True)

        for pass_idx in range(max_passes):
            try:
                open_frame = self.cameras.capture_wrist()
            except Exception as exc:
                logger.debug("Wrist camera capture skipped at PRE_GRASP (%s)", exc)
                break
            self._assert_frame_uncovered(open_frame, "wrist", move_home_first=True)

            det, vis = detect_target_in_wrist_frame(
                open_frame,
                self.cfg,
                pitch_deg=t_cur.pick_pitch_deg,
                prefer_bright=(action.item_type in ("marshmallow", "sugar_cube")),
            )
            dbg_name = "wrist_servo_debug.jpg" if pass_idx == 0 else "wrist_servo_trim_debug.jpg"
            cv2.imwrite(str(debug_dir / dbg_name), vis)
            if not det.found:
                logger.info(
                    "Wrist centering (pass %d/%d): no foreground blob near jaws (%s); keeping current target.",
                    pass_idx + 1,
                    max_passes,
                    det.reason,
                )
                break

            px, py, pz = t_cur.pick_xyz
            dx_m, dy_m = grip_delta_to_base_xy(
                det.offset_grip_m[0],
                det.offset_grip_m[1],
                pan_rad=math.atan2(py, px),
                wrist_roll_deg=t_cur.wrist_roll_deg,
                kin_cfg=self.cfg.get("kinematics"),
                toy_cfg=ws.get("toy_mode"),
            )
            shift_m = math.hypot(dx_m, dy_m)
            if shift_m < min_shift:
                logger.info(
                    "Wrist centering (pass %d/%d): within %.1fmm of jaw center.",
                    pass_idx + 1,
                    max_passes,
                    shift_m * 1000.0,
                )
                break
            if shift_m > max_shift:
                scale = max_shift / shift_m
                dx_m, dy_m = dx_m * scale, dy_m * scale
                shift_m = max_shift

            nx, ny = px + dx_m, py + dy_m
            try:
                next_rebuilt = build_cup_safe_waypoints(
                    ik=self.kinematics,
                    pick_xyz=(nx, ny, pz),
                    cup_xyz=t_cur.cup_xyz,
                    item_type=action.item_type,
                    workspace_cfg=effective_ws,
                    home_pose_deg=self.arm.home_pose_deg,
                    close_pct_override=t_cur.close_pct,
                    open_pct_override=t_cur.open_pct,
                    wrist_roll_deg=t_cur.wrist_roll_deg,
                    joint_limits_deg=parse_joint_limits(self.cfg.get("arm")),
                    cup_radius_m=t_cur.cup_radius_m,
                    cup_fence_xy=t_cur.cup_fence_xy,
                )
            except CupFenceViolation as exc:
                logger.warning(
                    "Wrist nudge (%.1f, %.1f)mm blocked by cup fence (%s); keeping current target.",
                    dx_m * 1000.0,
                    dy_m * 1000.0,
                    exc,
                )
                break
            except ValueError as exc:
                logger.warning(
                    "Wrist nudge (%.1f, %.1f)mm out of IK reach (%s); keeping current.",
                    dx_m * 1000.0,
                    dy_m * 1000.0,
                    exc,
                )
                break

            cur_pre = next((w for w in rebuilt if w.label == "PRE_GRASP"), None)
            nudge_wp = next((w for w in next_rebuilt if w.label == "PRE_GRASP"), None)
            fspec = resolve_cup_fence_spec(
                t_cur.cup_fence_xy,
                t_cur.cup_xyz[2],
                effective_ws,
                cup_radius_m=t_cur.cup_radius_m,
            )
            if cur_pre is not None and nudge_wp is not None and fspec is not None:
                c_step = check_joint_segment_cup_fence(
                    self.kinematics, cur_pre.joints_deg, nudge_wp.joints_deg, fspec, allow_drop_mouth=False
                )
                if c_step < 0.0:
                    logger.warning(
                        "Wrist nudge spline (%.1f, %.1f)mm dips into cup fence (%.1fmm); keeping current target.",
                        dx_m * 1000.0,
                        dy_m * 1000.0,
                        c_step * 1000.0,
                    )
                    break

            rebuilt = next_rebuilt
            if nudge_wp is not None:
                logger.info(
                    "Wrist centering nudge (%d/%d): dx=%+.1fmm dy=%+.1fmm (%.1fmm total)",
                    pass_idx + 1,
                    max_passes,
                    dx_m * 1000.0,
                    dy_m * 1000.0,
                    shift_m * 1000.0,
                )
                self.arm.move_to_joints(nudge_wp.joints_deg, duration_s=0.45 if pass_idx == 0 else 0.35)

            t_cur = replace(t_cur, pick_xyz=(nx, ny, pz))

        return t_cur, rebuilt, open_frame

    def _reacquire_action_from_overhead(
        self,
        prev_action: PickDropAction,
        request_text: str = "",
    ) -> tuple[PlanResponse, tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]] | None] | None:
        """Clear arm home, capture fresh overhead frame, and relocate a dropped/nudged item."""
        if self.brain is None:
            return None
        ws = self.cfg["workspace"]
        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        self.arm.move_home()
        try:
            frame = self.cameras.capture_overhead()
            self._assert_frame_uncovered(frame, "overhead")
            overhead_jpeg = self._encode_brain_jpeg(frame, "plan")
            retry_query = request_text.strip() or f"pick the {prev_action.item_type} and put it in the cup"
            new_plan = self._call_plan_task(overhead_jpeg, retry_query)
        except _LensCoverBlockedError:
            raise
        except Exception as exc:
            logger.warning("Overhead retry re-acquire failed (%s)", exc)
            return None
        if not isinstance(new_plan, PlanResponse):
            return None
        if not new_plan.feasible or not new_plan.actions:
            return new_plan, None

        picked = next(
            (a for a in new_plan.actions if a.item_type == prev_action.item_type),
            new_plan.actions[0],
        )
        t_new = compute_action_targets(self.cfg, self.calibration, picked, mode=self.mode)
        if t_new.too_wide:
            return new_plan, None
        annotated = frame.copy()
        annotate_action_overlay(
            annotated,
            1,
            picked,
            t_new.width_m * 1000.0,
            self.calibration.image_width,
            self.calibration.image_height,
            calibration=self.calibration,
            targets=t_new,
        )
        save_debug_overlay(annotated)
        effective_ws = {
            **ws,
            "cup_rim_z_m": t_new.cup_xyz[2],
            "cup_drop_z_m": t_new.cup_drop_z_m,
            "transit_z_m": t_new.transit_z_m,
        }
        try:
            plan_res = resolve_cup_safe_plan(
                ik=self.kinematics,
                pick_xyz=t_new.pick_xyz,
                cup_xyz=t_new.cup_xyz,
                item_type=picked.item_type,
                workspace_cfg=effective_ws,
                home_pose_deg=self.arm.home_pose_deg,
                close_pct_override=t_new.close_pct,
                open_pct_override=t_new.open_pct,
                wrist_roll_deg=t_new.wrist_roll_deg,
                joint_limits_deg=joint_limits,
                cup_radius_m=t_new.cup_radius_m,
                cup_fence_xy=t_new.cup_fence_xy,
                bowl_rim_z_m=t_new.bowl_rim_z_m,
                bowl_radius_m=t_new.bowl_radius_m,
                bowl_fence_xy=t_new.bowl_fence_xy,
            )
        except ValueError as exc:
            logger.warning("Overhead retry target out of IK reach: %s", exc)
            return new_plan, None
        t_planned = replace(
            t_new,
            wrist_roll_deg=plan_res.wrist_roll_deg,
            pick_pitch_deg=plan_res.pick_pitch_deg,
            cup_pitch_deg=plan_res.cup_pitch_deg,
        )
        return new_plan, (picked, t_planned, plan_res.waypoints)

    @staticmethod
    def _format_grip_debug(grip_res: Any) -> str:
        """Format gripper openness, angle, load/torque, lag, and current telemetry for logs."""
        if grip_res is None:
            return "grip=none"
        final_pct = getattr(grip_res, "final_pct", None)
        final_deg = getattr(grip_res, "final_deg", None)
        final_load = getattr(grip_res, "final_load", None)
        peak_load = getattr(grip_res, "peak_load", None)
        lag_ticks = getattr(grip_res, "lag_ticks", None)
        torque_limit = getattr(grip_res, "torque_limit", None)
        peak_ma = getattr(grip_res, "peak_current_ma", None)
        contact = getattr(grip_res, "contact_detected", None)
        pct_str = f"{final_pct:.1f}%" if isinstance(final_pct, (int, float)) else "n/a"
        deg_str = f"{final_deg:.1f}deg" if isinstance(final_deg, (int, float)) else "n/a"
        load_str = str(final_load) if final_load is not None else "n/a"
        peak_str = str(peak_load) if peak_load is not None else "n/a"
        tlim_str = str(torque_limit) if torque_limit is not None else "n/a"
        lag_str = f"{lag_ticks:+d}t" if lag_ticks is not None else "n/a"
        ma_str = f"{peak_ma:.0f}mA" if isinstance(peak_ma, (int, float)) else "n/a"
        return (
            f"contact={contact}, gripper={pct_str}/{deg_str}, "
            f"load={load_str}, peak_load={peak_str}, torque_lim={tlim_str}, lag={lag_str}, peak={ma_str}"
        )

    def _resolve_grip_check_logic(self) -> Literal["and", "or"]:
        """Resolve combined wrist-pocket + tactile hold check logic ('or' default, or 'and')."""
        scfg = (self.cfg.get("workspace") or {}).get("wrist_servo") or {}
        raw = str(scfg.get("grip_check_logic", "or")).strip().lower()
        if raw in {"and", "or"}:
            return raw  # type: ignore[return-value]
        logger.warning("Unknown wrist_servo.grip_check_logic=%r; defaulting to 'or'.", raw)
        return "or"

    def _check_pick_held(
        self,
        grip_res: Any,
        open_frame: Any,
        *,
        use_wrist_pocket: bool,
        use_tactile: bool,
        debug_dir: Path,
    ) -> tuple[bool, float | None]:
        """Check whether the gripped object is held using wrist vision and/or post-lift torque."""
        tactile_held = bool(grip_res and grip_res.contact_detected)
        grip_dbg = self._format_grip_debug(grip_res)
        if not use_wrist_pocket:
            if not use_tactile:
                return True, None
            if not tactile_held:
                logger.warning("Grip check EMPTY (tactile_only, %s).", grip_dbg)
            return tactile_held, None

        try:
            closed_frame = self.cameras.capture_wrist()
        except Exception as exc:
            logger.debug("Wrist pocket check skipped (%s)", exc)
            if use_tactile:
                if not tactile_held:
                    logger.warning("Grip check EMPTY (wrist_skipped->tactile, %s).", grip_dbg)
                return tactile_held, None
            return True, None
        self._assert_frame_uncovered(closed_frame, "wrist", move_home_first=True)

        chk, vis_chk = check_pocket_occupied(
            closed_frame,
            self.cfg,
            reference_open_bgr=open_frame,
            prefer_bright=False,
        )
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "wrist_pocket_debug.jpg"), vis_chk)

        if use_tactile:
            logic = self._resolve_grip_check_logic()
            held = bool(chk.occupied and tactile_held) if logic == "and" else bool(chk.occupied or tactile_held)
            mode_tag = logic
        else:
            held = bool(chk.occupied)
            mode_tag = "wrist_only"

        if held:
            logger.info(
                "Grip check OK (mode=%s, pocket=%s fill=%.2f, %s).",
                mode_tag,
                chk.occupied,
                chk.fill_ratio,
                grip_dbg,
            )
        else:
            logger.warning(
                "Grip check EMPTY (mode=%s, pocket=%s fill=%.2f, %s).",
                mode_tag,
                chk.occupied,
                chk.fill_ratio,
                grip_dbg,
            )
        return held, chk.fill_ratio

    def _execute_bowl_pick_with_probe(
        self,
        t_cur: ResolvedActionTargets,
        pick_lift: list[Waypoint],
        action_contact: dict[str, Any] | None,
        *,
        use_wrist_pocket: bool,
        use_tactile: bool,
        debug_dir: Path,
        open_frame: Any = None,
    ) -> tuple[Any, bool, bool, bool]:
        """Execute bowl descent + grasp, lifting to LIFT_CLEAR for wrist/torque hold checks before stepping deeper.

        Keeps the jaws closed through LIFT_CLEAR so soft marshmallows are never dropped on weak
        gripper torque alone. Only re-opens (above the rim at PRE_GRASP) and steps `-6 mm` deeper
        when LIFT_CLEAR confirms empty jaws, stopping immediately if the arm torque guard detects
        the bowl bottom ("Oh dear, I've hit rock bottom.").

        Returns `(grip_res, hit_rock_bottom, probe_checked, probe_held)`.
        """
        grasp_idx = next((i for i, w in enumerate(pick_lift) if w.label.startswith("GRASP_")), None)
        if grasp_idx is None:
            res = self.arm.execute_waypoints(pick_lift, contact_cfg=action_contact)
            return res, False, False, False

        ws = self.cfg["workspace"]
        bcfg = ws.get("bowl_picking") or {}
        retract_m = float(bcfg.get("probe_retract_m", 0.012))
        descend_m = float(bcfg.get("probe_descend_m", 0.018))
        step_down_m = max(0.004, float(bcfg.get("probe_step_down_m", descend_m - retract_m)))
        max_steps = max(0, int(bcfg.get("probe_max_steps", 10)))
        min_pick_z = float(bcfg.get("min_bowl_pick_z_m", 0.008))
        arm_load_delta = int(bcfg.get("probe_arm_load_delta", 185))
        arm_load_delta_min_lag = int(bcfg.get("probe_arm_load_delta_min_lag_ticks", 22))
        arm_load_max = int(bcfg.get("probe_arm_load_max", 600))
        arm_stall_ticks = int(bcfg.get("probe_arm_stall_ticks", 30))
        arm_stall_consec = int(bcfg.get("probe_arm_stall_consecutive", 2))
        update_cached_center = bool(bcfg.get("probe_update_cached_top", True))
        tip_below_center_m = float(bcfg.get("tip_below_center_m", 0.006))
        rim_hover_clear = float(bcfg.get("rim_hover_clearance_m", 0.025))

        descend_wps = pick_lift[:grasp_idx]
        grasp_wp = pick_lift[grasp_idx]
        lift_wps = pick_lift[grasp_idx + 1 :]
        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        pick_xy = (t_cur.pick_xyz[0], t_cur.pick_xyz[1])
        z_hover = max(
            t_cur.pick_xyz[2] + float(ws["pre_grasp_offset_m"]),
            (t_cur.bowl_rim_z_m or 0.0) + rim_hover_clear,
        )

        contact_dict = action_contact or {}
        tactile_kwargs = {
            "min_close_pct": float(contact_dict.get("min_close_pct", 0.0)),
            "load_threshold": int(contact_dict.get("load_threshold", 240)),
            "load_delta": int(contact_dict.get("load_delta", 45)),
            "torque_limit": int(contact_dict.get("torque_limit", 550)),
        }
        squeeze_extra = float(contact_dict.get("squeeze_extra_pct", 4.0))
        recheck_after_lift = bool(contact_dict.get("recheck_after_lift", True))

        def _abort_rock_bottom(z_ref_m: float) -> tuple[Any, bool, bool, bool]:
            logger.warning(
                "Bowl probe hit rock bottom at z~%.0fmm; lifting out of bowl and aborting pick.",
                z_ref_m * 1000.0,
            )
            abort_lift = build_bowl_probe_lift_waypoints(
                self.kinematics,
                pick_xy,
                z_ref_m,
                z_hover,
                t_cur.open_pct,
                t_cur.wrist_roll_deg,
                t_cur.pick_pitch_deg,
                lift_wps,
                ws,
                joint_limits_deg=joint_limits,
            )
            self.arm.execute_waypoints(abort_lift, contact_cfg=None)
            self.arm.move_home()
            self._speak("Oh dear, I've hit rock bottom.")
            return None, True, True, False

        probe_down_base: dict[str, int] | None = None

        def _run_guarded_descent(wps: list[Waypoint], z_ref_m: float) -> bool:
            """Execute guarded vertical descent, absorbing UP->DOWN deadband on step 1."""
            nonlocal probe_down_base
            pre_base = self.arm.read_arm_loads()
            down_base: dict[str, int] | None = None
            last_guard: Any = None
            for step_i, wp in enumerate(wps):
                logger.info("Executing guarded bowl waypoint: %s", wp.label)
                step_base = (
                    (pre_base if down_base is None else down_base)
                    if probe_down_base is None
                    else (pre_base if step_i == 0 else probe_down_base)
                )
                step_delta = max(arm_load_delta + 90, 260) if step_i == 0 else arm_load_delta
                guard = self.arm.move_to_joints_guarded(
                    wp.joints_deg,
                    duration_s=wp.duration_s,
                    baseline_loads=step_base,
                    load_delta=step_delta,
                    load_delta_min_lag_ticks=arm_load_delta_min_lag,
                    load_max=arm_load_max,
                    stall_ticks=arm_stall_ticks,
                    stall_consecutive=arm_stall_consec,
                    log_telemetry=True,
                )
                last_guard = guard
                if getattr(guard, "triggered", False) is True:
                    return False
                if step_i == 0 and down_base is None:
                    fl = getattr(guard, "final_loads", None)
                    down_base = dict(fl) if isinstance(fl, dict) else self.arm.read_arm_loads()
            if probe_down_base is None and wps:
                fl_last = getattr(last_guard, "final_loads", None)
                probe_down_base = (
                    dict(fl_last)
                    if isinstance(fl_last, dict)
                    else self.arm.read_arm_loads()
                )
            return True

        def _close_and_lift_check(z_ref_m: float, *, probed: bool) -> tuple[Any, bool, dict[str, float]]:
            """Close jaws (without opening), lift straight to LIFT_CLEAR, and run wrist+torque hold check."""
            if use_tactile:
                logger.info("Executing waypoint: %s", grasp_wp.label)
                res = self.arm.close_gripper_until_contact(
                    **tactile_kwargs,
                    squeeze_extra_pct=squeeze_extra,
                )
                grip_pct = float(res.final_pct)
            else:
                res = None
                grip_pct = float(grasp_wp.joints_deg.get("gripper", t_cur.close_pct))
                self.arm.move_to_joints(
                    {**grasp_wp.joints_deg, "gripper": grip_pct},
                    duration_s=grasp_wp.duration_s,
                )

            if probed:
                cur_lift_wps = build_bowl_probe_lift_waypoints(
                    self.kinematics,
                    pick_xy,
                    z_ref_m,
                    z_hover,
                    grip_pct,
                    t_cur.wrist_roll_deg,
                    t_cur.pick_pitch_deg,
                    lift_wps,
                    ws,
                    joint_limits_deg=joint_limits,
                )
            else:
                cur_lift_wps = [
                    Waypoint(w.label, {**w.joints_deg, "gripper": grip_pct}, duration_s=w.duration_s)
                    for w in lift_wps
                ]
            self.arm.execute_waypoints(cur_lift_wps, contact_cfg=None)
            if use_tactile and res is not None and res.contact_detected and recheck_after_lift:
                res = self.arm.verify_gripper_hold(
                    held_pct=float(res.final_pct),
                    **tactile_kwargs,
                )
            is_held, _ = self._check_pick_held(
                res,
                open_frame,
                use_wrist_pocket=use_wrist_pocket,
                use_tactile=use_tactile,
                debug_dir=debug_dir,
            )
            lift_end_pose = dict(cur_lift_wps[-1].joints_deg) if cur_lift_wps else dict(grasp_wp.joints_deg)
            return res, is_held, lift_end_pose

        # 1. Initial guarded descent, grasp, lift to LIFT_CLEAR, and wrist+torque check
        z_cur = float(t_cur.pick_xyz[2])
        if not _run_guarded_descent(descend_wps, z_cur):
            return _abort_rock_bottom(z_cur)

        grip_res, held, cur_lift_pose = _close_and_lift_check(z_cur, probed=False)
        if held:
            return grip_res, False, True, True

        # 2. Lift-and-check bowl step-down loop (-6mm per cycle; opens jaws ONLY above bowl rim)
        for step_idx in range(1, max_steps + 1):
            z_next = z_cur - step_down_m
            if z_next < min_pick_z - 1e-6:
                if z_cur - min_pick_z >= 0.003:
                    z_next = min_pick_z
                else:
                    logger.info(
                        "Bowl probe reached min_bowl_pick_z=%.0fmm without holding item; stopping probe.",
                        min_pick_z * 1000.0,
                    )
                    break

            reenter = build_bowl_probe_reenter_waypoints(
                self.kinematics,
                pick_xy,
                z_hover,
                z_next,
                t_cur.open_pct,
                t_cur.wrist_roll_deg,
                t_cur.pick_pitch_deg,
                cur_lift_pose,
                ws,
                joint_limits_deg=joint_limits,
                bowl_fence_xy=t_cur.bowl_fence_xy,
                bowl_rim_z_m=t_cur.bowl_rim_z_m,
                bowl_radius_m=t_cur.bowl_radius_m,
                cup_fence_xy=t_cur.cup_fence_xy,
                cup_rim_z_m=t_cur.cup_xyz[2],
                cup_radius_m=t_cur.cup_radius_m,
            )
            if reenter is None:
                logger.info(
                    "Bowl probe step %d/%d re-entry (z=%.0fmm) blocked by IK/fence; stopping probe.",
                    step_idx,
                    max_steps,
                    z_next * 1000.0,
                )
                break

            q_pre, reenter_descend = reenter
            logger.info(
                "Bowl probe step %d/%d: LIFT_CLEAR check empty at z=%.0fmm -> open above rim & probe z=%.0fmm.",
                step_idx,
                max_steps,
                z_cur * 1000.0,
                z_next * 1000.0,
            )
            self.arm.move_to_joints(q_pre, duration_s=0.7)
            if not _run_guarded_descent(reenter_descend, z_next):
                return _abort_rock_bottom(z_next)

            z_cur = z_next
            grip_res, held, cur_lift_pose = _close_and_lift_check(z_cur, probed=True)
            if held:
                logger.info(
                    "Bowl probe step %d/%d confirmed hold at z=%.0fmm (%s).",
                    step_idx,
                    max_steps,
                    z_cur * 1000.0,
                    self._format_grip_debug(grip_res),
                )
                if update_cached_center and self._measured_bowl is not None:
                    rim_cap = t_cur.bowl_rim_z_m if t_cur.bowl_rim_z_m is not None else (self._measured_bowl.rim_height_mm / 1000.0)
                    new_center_mm = max(10, int(round(min(rim_cap, z_cur + tip_below_center_m) * 1000.0)))
                    self._measured_bowl = replace(self._measured_bowl, item_center_z_mm=new_center_mm)
                    logger.info("Updated cached bowl treat center height to ~%dmm.", new_center_mm)
                return grip_res, False, True, True

        return grip_res, False, True, False

    def _run_pick_and_lift(
        self,
        t_cur: ResolvedActionTargets,
        pick_lift: list[Waypoint],
        action_contact: dict[str, Any] | None,
        *,
        use_wrist_pocket: bool,
        use_tactile: bool,
        debug_dir: Path,
        open_frame: Any = None,
    ) -> tuple[Any, bool, bool, bool]:
        """Run pick-and-lift stage, enabling lift-and-check bowl step-down probing when configured."""
        bcfg = (self.cfg.get("workspace") or {}).get("bowl_picking") or {}
        if t_cur.is_bowl_pick and (use_wrist_pocket or use_tactile) and bool(bcfg.get("probe_enabled", True)):
            return self._execute_bowl_pick_with_probe(
                t_cur,
                pick_lift,
                action_contact,
                use_wrist_pocket=use_wrist_pocket,
                use_tactile=use_tactile,
                debug_dir=debug_dir,
                open_frame=open_frame,
            )
        return self.arm.execute_waypoints(pick_lift, contact_cfg=action_contact), False, False, False

    def _execute_action_with_wrist(
        self,
        action: PickDropAction,
        t: ResolvedActionTargets,
        waypoints: list[Waypoint],
        contact_cfg: dict[str, Any],
        request_text: str = "",
    ) -> bool:
        """Execute one pick-and-drop sequence with optional wrist centering and post-lift hold/pocket checks."""
        ws = self.cfg["workspace"]
        scfg = ws.get("wrist_servo") or {}
        wrist_enabled = bool(scfg.get("enabled", False))
        action_contact = resolve_action_contact_cfg(contact_cfg, action.item_type, self.mode)
        use_wrist_pocket = wrist_enabled and bool(scfg.get("verify_pocket", True))
        use_tactile = bool(action_contact and action_contact.get("enabled", False))

        to_pre, pick_lift, transit_home = self._split_action_waypoints(waypoints)
        if not pick_lift or not transit_home:
            self.arm.execute_waypoints(waypoints, contact_cfg=action_contact)
            return True

        p20 = scfg.get("pitched_20")
        has_pitched_servo = isinstance(p20, dict) and bool(p20.get("enabled", False)) and bool(p20.get("pinch_uv"))
        run_nudge = wrist_enabled and (not t.is_bowl_pick) and ((t.pick_pitch_deg <= -89.9) or has_pitched_servo)
        self.arm.execute_waypoints(to_pre, contact_cfg=action_contact)
        if run_nudge:
            t_cur, rebuilt, open_frame = self._wrist_nudge_pick_xy(action, t, waypoints)
        else:
            if wrist_enabled:
                if t.is_bowl_pick:
                    logger.info(
                        "Bowl pick (pitch=%.1fdeg, rim=%.3fm): skipping wrist XY centering nudge; checking pocket at LIFT_CLEAR.",
                        t.pick_pitch_deg,
                        t.bowl_rim_z_m or 0.0,
                    )
                else:
                    logger.info(
                        "Pitched far pick (pitch=%.1fdeg, cup=%.1fdeg): pitched_20 wrist servo disabled; checking pocket at upright LIFT_CLEAR.",
                        t.pick_pitch_deg,
                        t.cup_pitch_deg,
                    )
            t_cur, rebuilt, open_frame = t, waypoints, None

        debug_dir = Path(str(scfg.get("debug_dir", "data")))
        max_regrabs = int(scfg.get("max_regrab_attempts", 1))
        _, pick_lift, transit_home = self._split_action_waypoints(rebuilt)
        grip_res, hit_rock_bottom, probe_checked, probe_held = self._run_pick_and_lift(
            t_cur,
            pick_lift,
            action_contact,
            use_wrist_pocket=use_wrist_pocket,
            use_tactile=use_tactile,
            debug_dir=debug_dir,
            open_frame=open_frame,
        )
        if hit_rock_bottom:
            return False

        reacquired = False
        held = True
        if probe_checked and probe_held:
            held = True
        elif (use_wrist_pocket or use_tactile) and max_regrabs > 0:
            held = False
            for attempt in range(max_regrabs):
                if attempt == 0 and probe_checked:
                    pass  # Already checked LIFT_CLEAR at end of bowl probe; proceed directly to retry
                else:
                    held, fill_ratio = self._check_pick_held(
                        grip_res,
                        open_frame,
                        use_wrist_pocket=use_wrist_pocket,
                        use_tactile=use_tactile,
                        debug_dir=debug_dir,
                    )
                    if held:
                        break
                    grip_dbg = self._format_grip_debug(grip_res)
                    if fill_ratio is not None:
                        logger.warning(
                            "Grip check: jaws appear empty (fill=%.2f, %s, retry %d/%d); re-acquiring target.",
                            fill_ratio,
                            grip_dbg,
                            attempt + 1,
                            max_regrabs,
                        )
                    else:
                        logger.warning(
                            "Post-lift torque check: jaws appear empty (%s, retry %d/%d); re-acquiring target.",
                            grip_dbg,
                            attempt + 1,
                            max_regrabs,
                        )
                reacq = self._reacquire_action_from_overhead(action, request_text=request_text)
                if reacq is not None:
                    new_plan, resolved_new = reacq
                    if resolved_new is None:
                        self._speak(
                            new_plan.spoken_reply
                            or f"I lost sight of the {action.item_type} after retrying — could you place it back in view?"
                        )
                        return False
                    reacquired = True
                    action, t_cur, rebuilt = resolved_new
                    action_contact = resolve_action_contact_cfg(contact_cfg, action.item_type, self.mode)
                    use_tactile = bool(action_contact and action_contact.get("enabled", False))
                    p20 = scfg.get("pitched_20")
                    has_pitched_servo = isinstance(p20, dict) and bool(p20.get("enabled", False)) and bool(p20.get("pinch_uv"))
                    run_nudge = wrist_enabled and (not t_cur.is_bowl_pick) and ((t_cur.pick_pitch_deg <= -89.9) or has_pitched_servo)
                    to_pre, _, _ = self._split_action_waypoints(rebuilt)
                    self.arm.execute_waypoints(to_pre, contact_cfg=action_contact)
                    if run_nudge:
                        t_cur, rebuilt, open_frame = self._wrist_nudge_pick_xy(action, t_cur, rebuilt)
                    _, pick_lift, transit_home = self._split_action_waypoints(rebuilt)
                    grip_res, hit_rock_bottom, probe_checked, probe_held = self._run_pick_and_lift(
                        t_cur,
                        pick_lift,
                        action_contact,
                        use_wrist_pocket=use_wrist_pocket,
                        use_tactile=use_tactile,
                        debug_dir=debug_dir,
                        open_frame=open_frame,
                    )
                    if hit_rock_bottom:
                        return False
                    if probe_checked:
                        held = probe_held
                        if held:
                            break
                    continue

                pre_wp = next((w for w in rebuilt if w.label == "PRE_GRASP"), None)
                if pre_wp is None:
                    break
                self.arm.move_to_joints(pre_wp.joints_deg, duration_s=0.7)
                if run_nudge:
                    t_cur, rebuilt, open_frame = self._wrist_nudge_pick_xy(action, t_cur, rebuilt)
                _, pick_lift, transit_home = self._split_action_waypoints(rebuilt)
                grip_res, hit_rock_bottom, probe_checked, probe_held = self._run_pick_and_lift(
                    t_cur,
                    pick_lift,
                    action_contact,
                    use_wrist_pocket=use_wrist_pocket,
                    use_tactile=use_tactile,
                    debug_dir=debug_dir,
                    open_frame=open_frame,
                )
                if hit_rock_bottom:
                    return False
                held = probe_held if probe_checked else True

            if reacquired and not held:
                held, fill_ratio = self._check_pick_held(
                    grip_res,
                    open_frame,
                    use_wrist_pocket=use_wrist_pocket,
                    use_tactile=use_tactile,
                    debug_dir=debug_dir,
                )
                if not held:
                    grip_dbg = self._format_grip_debug(grip_res)
                    if fill_ratio is not None:
                        logger.warning(
                            "Retry grip check still empty (fill=%.2f, %s); aborting cup drop and returning home.",
                            fill_ratio,
                            grip_dbg,
                        )
                    else:
                        logger.warning(
                            "Retry post-lift torque check still empty (%s); aborting cup drop and returning home.",
                            grip_dbg,
                        )
                    self.arm.move_home()
                    self._speak(
                        f"Sorry, I couldn't get a clean grip on that {action.item_type} on the retry."
                    )
                    return False

        final_pct = getattr(grip_res, "final_pct", None)
        if isinstance(final_pct, (int, float)):
            for wp in transit_home:
                if wp.label.startswith(("TRANSIT_OVER_CUP", "DESCEND_TO_CUP", "CUP_DETOUR")):
                    wp.joints_deg["gripper"] = float(final_pct)
        self.arm.execute_waypoints(transit_home, contact_cfg=action_contact)
        return True

    def _request_alternate_pick(
        self,
        frame: Any,
        request_text: str,
        target_item_type: str,
        rejected: list[tuple[PickDropAction, ResolvedActionTargets, str, str]],
    ) -> PickDropAction | None:
        """Mask blocked picks with red Xs on the current frame and ask Gemini for a valid alternate."""
        if frame is None or self.brain is None:
            return None
        replan_img = frame.copy()
        for r_idx, (r_act, r_t, r_tag, _) in enumerate(rejected, start=1):
            mark_rejected_pick_overlay(
                replan_img,
                r_act,
                self.calibration.image_width,
                self.calibration.image_height,
                label=f"X:{r_tag}",
            )
            if r_tag == "FENCE":
                annotate_action_overlay(
                    replan_img,
                    r_idx,
                    r_act,
                    None,
                    self.calibration.image_width,
                    self.calibration.image_height,
                    calibration=self.calibration,
                    targets=r_t,
                    fence_status="BLOCKED",
                )
        bad_pts = [a.pick_point for a, _, _, _ in rejected]
        last_reason = rejected[-1][3]
        base_req = request_text.strip() or f"put a {target_item_type} in the cup"
        alt_query = (
            f"{base_req}. IMPORTANT: Do NOT pick the blocked {target_item_type}(s) crossed out with a red X "
            f"at {bad_pts} ({last_reason}). Choose a DIFFERENT visible {target_item_type} well clear of the cup "
            "and handle inside the colored reach zones; set feasible=false only if no clear alternative exists."
        )
        try:
            jpeg = self._encode_brain_jpeg(replan_img, "plan")
            alt_plan = self._call_plan_task(jpeg, alt_query)
        except Exception as exc:
            logger.warning("Alternate-pick replan failed (%s)", exc)
            return None
        if not isinstance(alt_plan, PlanResponse) or not alt_plan.feasible or not alt_plan.actions:
            return None
        for cand in alt_plan.actions:
            if not any(math.hypot(cand.pick_point[0] - b[0], cand.pick_point[1] - b[1]) <= 22.0 for b in bad_pts):
                return cand
        return alt_plan.actions[0]

    def _execute_plan(
        self,
        plan: PlanResponse,
        frame: Any = None,
        request_text: str = "",
    ) -> bool:
        ws = self.cfg["workspace"]
        annotated = frame.copy() if frame is not None else None
        contact_cfg = ws.get("gripper_profiles", {}).get("contact_detection") or {}
        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        max_alt_picks = max(0, int((ws.get("cup_fencing") or {}).get("max_alternate_picks", 2)))
        rejected: list[tuple[PickDropAction, ResolvedActionTargets, str, str]] = []
        planned_trajectories: list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]] = []
        last_speak_error = ""
        fresh_bowl_measured = self._maybe_measure_bowl(plan.actions, frame)

        for idx, initial_action in enumerate(plan.actions, start=1):
            cand_action: PickDropAction | None = self._apply_measured_bowl(
                initial_action, override_item_center=fresh_bowl_measured
            )
            slot_resolved = False
            for alt_try in range(max_alt_picks + 1):
                if cand_action is None:
                    break
                if any(
                    math.hypot(cand_action.pick_point[0] - ra.pick_point[0], cand_action.pick_point[1] - ra.pick_point[1])
                    <= 22.0
                    for ra, _, _, _ in rejected
                ):
                    logger.warning("Alternate pick repeated already-rejected point %s.", cand_action.pick_point)
                    break

                t = compute_action_targets(self.cfg, self.calibration, cand_action, mode=self.mode)
                bowl_log = (
                    f" | bowl_rim={(t.bowl_rim_z_m or 0.0) * 1000.0:.0f}mm "
                    f"center_z={(t.item_center_z_m or 0.0) * 1000.0:.0f}mm "
                    f"bowl_r={(t.bowl_radius_m or 0.0) * 1000.0:.0f}mm"
                    if t.is_bowl_pick
                    else ""
                )
                logger.info(
                    "Action %d/%d [%s/%s]: pick_px=(%.0f,%.0f) gnd=(%.3f,%.3f) xyz=%s "
                    "w=%.0fmm h_est=%dmm roll=%.1fdeg grip=%.1f->%.1f%%%s | cup_px=(%.0f,%.0f) gnd=(%.3f,%.3f) xyz=%s cup_r=%.0fmm(fence=%.0fmm) cup_h=%smm drop_z=%.3f",
                    idx,
                    len(plan.actions),
                    self.mode,
                    cand_action.item_type,
                    t.pick_px[0],
                    t.pick_px[1],
                    t.gnd_pick_xy[0],
                    t.gnd_pick_xy[1],
                    tuple(round(v, 3) for v in t.pick_xyz),
                    t.width_m * 1000.0,
                    cand_action.estimated_height_mm,
                    t.wrist_roll_deg,
                    t.open_pct,
                    t.close_pct,
                    bowl_log,
                    t.cup_px[0],
                    t.cup_px[1],
                    t.gnd_cup_xy[0],
                    t.gnd_cup_xy[1],
                    tuple(round(v, 3) for v in t.cup_xyz),
                    t.cup_radius_m * 1000.0,
                    t.cup_fence_radius_m * 1000.0,
                    cand_action.cup_height_mm if cand_action.cup_height_mm is not None else "cfg",
                    t.cup_drop_z_m,
                )

                reject_tag = ""
                reject_reason = ""
                speak_msg = ""
                can_replan = True
                plan_res = None
                if t.too_wide:
                    reject_tag = "WIDE"
                    reject_reason = f"wider than {t.open_jaw_limit_m * 1000.0:.0f}mm open gripper"
                    speak_msg = (
                        f"That item looks about {t.width_m * 1000.0:.0f} millimeters wide, "
                        f"which is wider than my {t.open_jaw_limit_m * 1000.0:.0f} millimeter open gripper!"
                    )
                else:
                    try:
                        effective_ws = {
                            **ws,
                            "cup_rim_z_m": t.cup_xyz[2],
                            "cup_drop_z_m": t.cup_drop_z_m,
                            "transit_z_m": t.transit_z_m,
                        }
                        plan_res = resolve_cup_safe_plan(
                            ik=self.kinematics,
                            pick_xyz=t.pick_xyz,
                            cup_xyz=t.cup_xyz,
                            item_type=cand_action.item_type,
                            workspace_cfg=effective_ws,
                            home_pose_deg=self.arm.home_pose_deg,
                            close_pct_override=t.close_pct,
                            open_pct_override=t.open_pct,
                            wrist_roll_deg=t.wrist_roll_deg,
                            joint_limits_deg=joint_limits,
                            cup_radius_m=t.cup_radius_m,
                            cup_fence_xy=t.cup_fence_xy,
                            bowl_rim_z_m=t.bowl_rim_z_m,
                            bowl_radius_m=t.bowl_radius_m,
                            bowl_fence_xy=t.bowl_fence_xy,
                        )
                    except CupFenceViolation as exc:
                        logger.warning("Target blocked by safety fence: %s", exc)
                        reject_tag = "FENCE"
                        if "bowl" in str(exc).lower():
                            reject_reason = "too close to the bowl wall/rim"
                            speak_msg = (
                                "That treat is tucked right against the inside wall of the bowl. "
                                "Could you nudge the bowl or leave one near the center?"
                            )
                        else:
                            reject_reason = "too close to the cup safety fence"
                            speak_msg = (
                                "That treat is tucked right against the cup safety fence. "
                                "Could you nudge it a couple centimeters away from the cup?"
                            )
                    except ValueError as exc:
                        logger.warning("Target out of safe IK reach: %s", exc)
                        reject_tag = "REACH"
                        if "Cup target" in str(exc):
                            can_replan = False
                            reject_reason = "cup position is outside safe arm IK reach"
                            speak_msg = (
                                "The cup looks slightly out of reach at that angle and height. "
                                "Could you slide the cup a touch into range?"
                            )
                        elif "Bowl target" in str(exc):
                            reject_reason = "bowl target is too tall or far for steep vertical reach"
                            speak_msg = (
                                "The bowl looks a bit too tall or far for a straight reach. "
                                "Could you slide the bowl a touch closer?"
                            )
                        else:
                            reject_reason = "outside safe arm IK reach"
                            speak_msg = (
                                "Pardon me, either the cup or that item is slightly beyond my arm's reach. "
                                "Could you nudge it a touch closer?"
                            )

                if plan_res is None:
                    rejected.append((cand_action, t, reject_tag, reject_reason))
                    last_speak_error = speak_msg
                    if can_replan and alt_try < max_alt_picks and frame is not None and self.brain is not None:
                        logger.info("Searching for an alternate valid pick after %s block (%d/%d)...", reject_tag, alt_try + 1, max_alt_picks)
                        cand_action = self._request_alternate_pick(
                            frame, request_text, cand_action.item_type, rejected
                        )
                        continue
                    break

                fence_status = "DETOUR" if plan_res.detour_applied else None
                if annotated is not None:
                    annotate_action_overlay(
                        annotated,
                        idx,
                        cand_action,
                        t.width_m * 1000.0,
                        self.calibration.image_width,
                        self.calibration.image_height,
                        calibration=self.calibration,
                        targets=t,
                        fence_status=fence_status,
                    )
                if plan_res.min_cup_clearance_m is not None:
                    logger.info(
                        "Cup fence min clearance: +%.1fmm (detour=%s)",
                        plan_res.min_cup_clearance_m * 1000.0,
                        plan_res.detour_applied,
                    )
                t_planned = replace(
                    t,
                    wrist_roll_deg=plan_res.wrist_roll_deg,
                    pick_pitch_deg=plan_res.pick_pitch_deg,
                    cup_pitch_deg=plan_res.cup_pitch_deg,
                )
                if plan_res.pick_pitch_deg > -89.9 or plan_res.cup_pitch_deg > -89.9:
                    logger.info(
                        "Auto-pitch reach active: pick_pitch=%.1fdeg, cup_pitch=%.1fdeg (wrist_roll=%.1fdeg)",
                        plan_res.pick_pitch_deg,
                        plan_res.cup_pitch_deg,
                        plan_res.wrist_roll_deg,
                    )
                planned_trajectories.append((cand_action, t_planned, plan_res.waypoints))
                slot_resolved = True
                break

            if not slot_resolved and not planned_trajectories:
                break

        if annotated is not None:
            for r_idx, (r_act, r_t, r_tag, _) in enumerate(rejected, start=1):
                mark_rejected_pick_overlay(
                    annotated,
                    r_act,
                    self.calibration.image_width,
                    self.calibration.image_height,
                    label=f"X:{r_tag}",
                )
                if r_tag == "FENCE" and not planned_trajectories:
                    annotate_action_overlay(
                        annotated,
                        r_idx,
                        r_act,
                        r_t.width_m * 1000.0,
                        self.calibration.image_width,
                        self.calibration.image_height,
                        calibration=self.calibration,
                        targets=r_t,
                        fence_status="BLOCKED",
                    )
            save_debug_overlay(annotated)

        if not planned_trajectories:
            self._speak(
                last_speak_error
                or "Pardon me, either the cup or that item is slightly beyond my arm's reach. Could you nudge it a touch closer?"
            )
            return False

        joke_thread: threading.Thread | None = None
        if self.gatekeeper is not None and planned_trajectories:
            gk = self.gatekeeper
            first_type = planned_trajectories[0][0].item_type
            item_query = request_text or first_type

            def _tell_item_joke() -> None:
                joke = gk.generate_item_joke(item_query, item_type=first_type)
                print(f"[ROBOT] {joke}")
                gk.speak(joke)

            joke_thread = threading.Thread(
                target=_tell_item_joke,
                daemon=True,
                name="ItemJoke",
            )
            joke_thread.start()

        success = True
        try:
            for action, t, waypoints in planned_trajectories:
                if not self._execute_action_with_wrist(
                    action, t, waypoints, contact_cfg=contact_cfg, request_text=request_text
                ):
                    success = False
                    break
        finally:
            if joke_thread is not None:
                joke_thread.join(timeout=20.0)
        return success

    def _encode_brain_jpeg(self, frame: Any, kind: Literal["plan", "verify"]) -> bytes:
        brain_cfg = self.cfg.get("brain", {})
        if kind == "verify":
            q = int(brain_cfg.get("verify_jpeg_quality", 72))
            w = brain_cfg.get("verify_image_max_width", 640)
        else:
            q = int(brain_cfg.get("plan_jpeg_quality", 78))
            w = brain_cfg.get("plan_image_max_width", 800)
        return self.cameras.encode_jpeg(frame, quality=q, max_width=int(w) if w else None)

    def handle_request(self, request_text: str, pre_speak: str = "") -> bool:
        """Run one complete on-demand plan -> execute -> verify cycle for a request."""
        try:
            return self._handle_request_inner(request_text, pre_speak=pre_speak)
        finally:
            if hasattr(self.arm, "relax_at_home"):
                self.arm.relax_at_home()

    def _handle_request_inner(self, request_text: str, pre_speak: str = "") -> bool:
        try:
            return self._handle_request_flow(request_text, pre_speak=pre_speak)
        except _LensCoverBlockedError as exc:
            self._speak(str(exc))
            return False

    def _handle_request_flow(self, request_text: str, pre_speak: str = "") -> bool:
        pre_thread: threading.Thread | None = None
        if pre_speak and self.gatekeeper is not None:
            gk = self.gatekeeper

            def _speak_ack() -> None:
                print(f"[ROBOT] {pre_speak}")
                gk.speak(pre_speak)

            # Speak confirmation concurrently while capturing the overhead frame and planning
            with self.gatekeeper.suppress_listening():
                pre_thread = threading.Thread(target=_speak_ack, daemon=True, name="PreSpeakAck")
                pre_thread.start()
                try:
                    frame = self.cameras.capture_overhead()
                    self._assert_frame_uncovered(frame, "overhead")
                    overhead_jpeg = self._encode_brain_jpeg(frame, "plan")
                    plan = self._call_plan_task(overhead_jpeg, request_text)
                except _LensCoverBlockedError:
                    pre_thread.join(timeout=15.0)
                    raise
                except Exception as exc:
                    pre_thread.join(timeout=15.0)
                    logger.warning("Failed to capture or plan request '%s': %s", request_text, exc)
                    self._speak("Beg pardon, I had trouble checking the tabletop camera just now.")
                    return False
                pre_thread.join(timeout=15.0)
        else:
            if pre_speak:
                self._speak(pre_speak)
            try:
                frame = self.cameras.capture_overhead()
                self._assert_frame_uncovered(frame, "overhead")
                overhead_jpeg = self._encode_brain_jpeg(frame, "plan")
                plan = self._call_plan_task(overhead_jpeg, request_text)
            except _LensCoverBlockedError:
                raise
            except Exception as exc:
                logger.warning("Failed to capture or plan request '%s': %s", request_text, exc)
                self._speak("Beg pardon, I had trouble checking the tabletop camera just now.")
                return False

        if not plan.feasible or not plan.actions:
            self._speak(
                plan.spoken_reply
                or "Beg pardon, I cannot see both that item and a cup on the mat right now."
            )
            return False

        max_retries = int(self.cfg["brain"].get("max_retries", 1))
        for attempt in range(max_retries + 1):
            if self.gatekeeper is not None:
                with self.gatekeeper.suppress_listening():
                    executed = self._execute_plan(plan, frame=frame, request_text=request_text)
            else:
                executed = self._execute_plan(plan, frame=frame, request_text=request_text)

            if not executed:
                return False

            if not self.verify_drops:
                reply = (plan.spoken_reply or "").strip()
                if not reply or reply.lower().startswith(("i'll ", "i will ", "let me ", "i'm going to ")):
                    reply = "There you are, all done!"
                self._speak(reply)
                return True

            try:
                verify_frame = self.cameras.capture_overhead()
                self._assert_frame_uncovered(verify_frame, "overhead")
                verify = self.brain.verify_drop(self._encode_brain_jpeg(verify_frame, "verify"), request_text)
            except _LensCoverBlockedError:
                raise
            except Exception as exc:
                logger.warning("Verification check failed: %s", exc)
                self._speak(plan.spoken_reply or "There you are, enjoy!")
                return True

            if verify.success:
                self._speak(verify.spoken_reply or plan.spoken_reply)
                return True

            logger.warning("Verification failed (attempt %d): %s", attempt + 1, verify.reason)
            if attempt < max_retries:
                try:
                    replan = self.brain.plan_task(
                        self._encode_brain_jpeg(verify_frame, "plan"), request_text, mode=self.mode
                    )
                    if replan.feasible and replan.actions:
                        plan = replan
                        continue
                except Exception as exc:
                    logger.warning("Replan attempt failed: %s", exc)
            self._speak(verify.spoken_reply or "Sorry, I had trouble dropping that into the cup.")
            return False

        return False


def run_cli(orchestrator: DrinkAssistantOrchestrator) -> None:
    """Interactive text CLI loop for tabletop pick-and-place requests."""
    print("SO-101 Marshmallow Butler CLI ready. Type a request or 'quit'.")
    while True:
        try:
            text = input("\nRequest> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        low = text.lower()
        if not text or low in {"q", "quit", "exit"}:
            break
        orchestrator.handle_request(text)


def handle_voice_transcript(
    orchestrator: DrinkAssistantOrchestrator,
    gatekeeper: VoiceGatekeeper,
    transcript: str,
) -> bool:
    """Evaluate one transcript with local Gemma and dispatch if actionable. Returns True if handled."""
    text = transcript.strip()
    if not text or gatekeeper.is_muted:
        return False

    logger.info("Heard transcript: %s", text)
    decision = fast_match_transcript(text)
    if decision is not None:
        logger.info("Fast-matched command -> %s", decision)
    else:
        try:
            decision = gatekeeper.evaluate_transcript(text)
        except Exception as exc:
            logger.warning("Local Gemma gatekeeper request failed (%s); ignoring transcript.", exc)
            return False

    if not decision.dispatch:
        if decision.reply:
            gatekeeper.speak(decision.reply)
        logger.debug("Ignored non-dispatch chatter: %s", text)
        return False

    orchestrator.handle_request(decision.request_text or text, pre_speak=decision.reply)
    return True


def run_voice_loop(
    orchestrator: DrinkAssistantOrchestrator,
    gatekeeper: VoiceGatekeeper,
    use_stdin: bool = False,
) -> None:
    """Listen via live Whisper ASR (or stdin), gate with local Gemma, and dispatch."""
    voice_cfg = orchestrator.cfg["voice"]
    gatekeeper.warmup_tts()
    gatekeeper.warmup_llm()
    ready_greeting = "At your service. Mr. S More here, ready to help."
    print(f"[ROBOT] {ready_greeting}")
    gatekeeper.speak(ready_greeting)

    if use_stdin:
        print("Voice gatekeeper active (stdin mode). Waiting for transcripts...")
        while True:
            try:
                transcript = input().strip()
            except (EOFError, KeyboardInterrupt):
                break
            handle_voice_transcript(orchestrator, gatekeeper, transcript)
        return

    print(
        f"Voice gatekeeper active (mic={voice_cfg.get('capture_device', 'default')}, "
        f"speaker={voice_cfg.get('playback_device', 'default')}). Listening..."
    )
    asr = WhisperASRClient(voice_cfg)
    stop_event = threading.Event()
    try:
        for transcript in asr.iter_utterances(lambda: gatekeeper.is_muted, stop_event=stop_event):
            handle_voice_transcript(orchestrator, gatekeeper, transcript)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()


def check_startup_lens_covers(
    cfg: dict[str, Any],
    cameras: DualCameraRig,
    gatekeeper: VoiceGatekeeper | None = None,
    *,
    sleep_fn: Any = time.sleep,
) -> bool:
    """Check overhead (and enabled wrist) cameras at startup and wait if any lens cover is on.

    Returns True when checked cameras are clear (or check disabled), or False if skipped via Ctrl+C.
    """
    cover_cfg = (cfg.get("cameras") or {}).get("lens_cover_check") or {}
    if not bool(cover_cfg.get("enabled", True)):
        return True

    wrist_enabled = bool(((cfg.get("workspace") or {}).get("wrist_servo") or {}).get("enabled", False))
    targets = ["overhead", "wrist"] if wrist_enabled else ["overhead"]
    poll_s = max(0.2, float(cover_cfg.get("poll_interval_s", 2.0)))
    reminder_every_s = max(poll_s, float(cover_cfg.get("reminder_interval_s", 15.0)))

    warned = False
    last_spoken_t = 0.0
    try:
        while True:
            covered: list[LensCoverCheckResult] = []
            for cam_name in targets:
                try:
                    frame = (
                        cameras.capture_overhead()
                        if cam_name == "overhead"
                        else cameras.capture_wrist()
                    )
                except Exception as exc:
                    logger.warning("Startup camera check skipped for %s (%s)", cam_name, exc)
                    continue
                res = detect_lens_cover(frame, cam_name, cover_cfg)
                if res.covered:
                    covered.append(res)

            if not covered:
                if warned:
                    clear_msg = "Thank you, all camera lenses are clear."
                    print(f"[ROBOT] {clear_msg}")
                    if gatekeeper is not None:
                        gatekeeper.speak(clear_msg)
                return True

            names = " and ".join(r.camera_name for r in covered)
            noun = "lens cover is" if len(covered) == 1 else "lens covers are"
            stats = "; ".join(
                f"{r.camera_name}={r.reason}(mean={r.mean_luma:.1f}, std={r.std_luma:.1f}, "
                f"range={r.dynamic_range:.1f}, lap={r.laplacian_var:.1f})"
                for r in covered
            )
            logger.warning("Startup lens-cover check detected blocked camera(s): %s", stats)
            now = time.monotonic()
            if not warned or (now - last_spoken_t) >= reminder_every_s:
                msg = f"Pardon me, it looks like the {names} camera {noun} still on. Please remove it so I can see."
                print(f"[CAMERA CHECK] {msg} (Waiting... press Ctrl+C to skip.)")
                if gatekeeper is not None:
                    gatekeeper.speak(msg)
                last_spoken_t = now
            warned = True
            sleep_fn(poll_s)
    except KeyboardInterrupt:
        logger.warning("Startup camera lens-cover check skipped via Ctrl+C; continuing.")
        print("\n[CAMERA CHECK] Skipped; continuing startup.")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 + VENTUNO Q Marshmallow Butler & Toy Manipulator")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--calibration", default="config/calibration.yaml")
    parser.add_argument("--mode", choices=["cli", "voice"], default="cli")
    parser.add_argument("--toy-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stdin", action="store_true", help="In voice mode, read transcripts from stdin instead of mic/Whisper ASR.")
    parser.add_argument("--dry-run", action="store_true", help="Plan and solve IK without moving hardware.")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-drop Gemini verification.")
    parser.add_argument(
        "--no-wrist-servo",
        action="store_true",
        help="Disable wrist-camera visual centering and pocket checks (rely on overhead + post-lift torque).",
    )
    parser.add_argument(
        "--grip-check-logic",
        choices=["and", "or"],
        default=None,
        help="Override combined wrist-pocket + tactile hold check logic ('or' or 'and').",
    )
    parser.add_argument(
        "--skip-camera-check",
        action="store_true",
        help="Skip startup and per-pick camera lens-cover checks.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cfg = load_hardware_config(args.config)
    if args.skip_camera_check:
        cfg.setdefault("cameras", {}).setdefault("lens_cover_check", {})["enabled"] = False
    if args.no_wrist_servo:
        cfg.setdefault("workspace", {}).setdefault("wrist_servo", {})["enabled"] = False
    if args.grip_check_logic is not None:
        cfg.setdefault("workspace", {}).setdefault("wrist_servo", {})["grip_check_logic"] = args.grip_check_logic
    calibration = MatCalibration.load(args.calibration)
    brain_cfg = cfg["brain"]
    brain = GeminiHydrogenBrain(
        model=brain_cfg["model"],
        thinking_level=brain_cfg["thinking_level"],
        verify_thinking_level=brain_cfg.get("verify_thinking_level", "low"),
        media_resolution=brain_cfg.get("media_resolution", "medium"),
        verify_media_resolution=brain_cfg.get("verify_media_resolution", "low"),
    )
    cameras = DualCameraRig(cfg["cameras"])
    gatekeeper = VoiceGatekeeper(cfg["voice"]) if args.mode == "voice" else None

    with SafeSO101Arm(cfg["arm"], dry_run=args.dry_run) as arm:
        arm.move_home()
        if not args.dry_run and not args.skip_camera_check:
            check_startup_lens_covers(cfg, cameras, gatekeeper=gatekeeper)
        arm.relax_at_home()
        orchestrator = DrinkAssistantOrchestrator(
            cfg=cfg,
            calibration=calibration,
            brain=brain,
            cameras=cameras,
            arm=arm,
            gatekeeper=gatekeeper,
            verify_drops=bool(brain_cfg.get("verify_drops", True)) and not args.no_verify,
        )
        if args.mode == "voice":
            assert gatekeeper is not None
            run_voice_loop(
                orchestrator,
                gatekeeper,
                use_stdin=args.stdin,
            )
        else:
            run_cli(orchestrator)


if __name__ == "__main__":
    main()
