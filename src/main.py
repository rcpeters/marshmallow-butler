"""Main orchestrator bridging local voice gatekeeper -> Gemini 4 Hydrogen -> SO-101."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
import logging
import math
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Literal

import cv2

from src.brain.gemini_hydrogen import (
    BowlMeasureResponse,
    CupMeasureResponse,
    GeminiHydrogenBrain,
    PickDropAction,
    PlanResponse,
    norm_box_to_pixels,
)
from src.config import load_hardware_config
from src.hardware.arm import SafeSO101Arm
from src.hardware.cameras import DualCameraRig, LensCoverCheckResult, detect_lens_cover
from src.web_monitor import WebMonitorServer
from src.skills.calibration import MatCalibration, refresh_calibration_from_frame
from src.skills.cup_fence import (
    CupFenceViolation,
    check_joint_segment_bowl_fence,
    check_joint_segment_cup_fence,
    enforce_cup_fence,
    resolve_bowl_fence_spec,
    resolve_cup_fence_spec,
)
from src.skills.ik_controller import (
    SO101Kinematics,
    Waypoint,
    _try_solve_ik_within_limits,
    build_cup_safe_waypoints,
    parse_joint_limits,
    resolve_cup_safe_plan,
    solve_bowl_pocket_check_waypoints,
    solve_bowl_view_waypoints,
    solve_cup_view_waypoints,
)
from src.skills.pick_planner import (
    CupVisualSignature,
    ResolvedActionTargets,
    annotate_action_overlay,
    compute_action_targets,
    cup_visual_changed,
    extract_cup_visual_signature,
    mark_rejected_pick_overlay,
    resolve_action_contact_cfg,
    save_debug_overlay,
)
from src.skills.wrist_vision import (
    check_pocket_occupied,
    detect_target_in_wrist_frame,
    grip_delta_to_base_xy,
    resolve_wrist_servo_cfg,
    save_pocket_debug_image,
)
from src.voice.audio_pipeline import WhisperASRClient
from src.voice.gatekeeper import VoiceGatekeeper, fast_match_transcript
from src.voice.prompts import normalize_marshmallow_aliases

logger = logging.getLogger(__name__)


_MAX_MARSHMALLOWS_PER_RUN = 5
_MARSHMALLOW_BACKUP_COUNT = 3
_MAX_CONSECUTIVE_PICK_FAILS = 3
_MAX_MARSHMALLOWS_REPLY = "Sorry, the maximum is 5 marshmallows. I'm fetching five for you now."
_RETRY_PLAN_REPLY = "Oh dear, please let me try again."
_COMPLETION_REPLY = "Will there be anything else, sir or madam?"
_NO_VALID_MARSHMALLOW_PICK_REPLY = (
    "Oh my, I can't serve any marshmallows right now. Please be a dear and add some "
    "to the bowl or place a few on the mat away from any cups or bowls."
)
_MARSHMALLOW_OUT_OF_REACH_REPLY = (
    "I do beg your pardon, but the marshmallows appear to be just beyond my reach. "
    "Might I trouble you to place them a little closer, and well clear of the cups?"
)
_NUM_WORDS_GT_FIVE: dict[str, int] = {
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "dozen": 12,
}
_NUM_WORDS_LE_FIVE: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "a": 1,
    "an": 1,
    "another": 1,
    "single": 1,
}


def _cap_marshmallow_request(
    request_text: str,
    max_count: int = _MAX_MARSHMALLOWS_PER_RUN,
) -> tuple[str, bool]:
    """If request asks for > max_count marshmallows, rewrite count to max_count and return (text, True)."""
    text = request_text or ""
    if "marshmallow" not in text.lower():
        return text, False

    pattern = re.compile(
        r"(?i)\b(?:"
        r"(?:a\s+|two\s+|three\s+|four\s+|five\s+|\d+\s+)?dozen|"
        r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?|"
        r"six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"(?:a\s+)?hundred|"
        r"\d+"
        r")\b(?!\s*(?:mm|cm|m|deg|%|g|grams?)\b)"
    )
    capped = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal capped
        token = match.group(0).strip().lower()
        if token.isdigit():
            val = int(token)
        elif "dozen" in token:
            val = 12
        elif "hundred" in token:
            val = 100
        else:
            parts = [p for p in re.split(r"[-\s]+", token) if p]
            val = sum(_NUM_WORDS_GT_FIVE.get(p, 0) for p in parts)
        if val > max_count:
            capped = True
            return str(max_count)
        return match.group(0)

    rewritten = pattern.sub(_replace, text)
    return rewritten, capped


def _is_marshmallow_request(
    request_text: str = "",
    actions: list[PickDropAction] | None = None,
) -> bool:
    """Return True when the request or any planned action targets marshmallows."""
    if "marshmallow" in (request_text or "").lower():
        return True
    return bool(actions and any(a.item_type == "marshmallow" for a in actions))


def _is_cup_missing_reply(reply: str | None) -> bool:
    """Return True when Gemini's refusal indicates the target cup itself is missing."""
    low = (reply or "").lower()
    if "cup" not in low:
        return False
    return any(tok in low for tok in ("no cup", "cannot see a cup", "can't see a cup", "missing", "cup is"))


def _request_asks_for_many_marshmallows(request_text: str) -> bool:
    """Return True only when request explicitly asks for all/lots/many marshmallows."""
    low = (request_text or "").lower()
    if "marshmallow" not in low:
        return False
    return bool(re.search(r"(?i)\b(?:all|every|lots|bunch|tons?|handful|whole|rest|as\s+many)\b", low))


def _prepare_marshmallow_request(
    request_text: str,
    max_count: int = _MAX_MARSHMALLOWS_PER_RUN,
    backup_extra: int = _MARSHMALLOW_BACKUP_COUNT,
) -> tuple[str, str, int | None, bool]:
    """Parse marshmallow request, returning `(clean_req, plan_query, target_drops, was_capped)`."""
    normalized_req = normalize_marshmallow_aliases(request_text)
    clean_req, capped = _cap_marshmallow_request(normalized_req, max_count=max_count)
    low = clean_req.lower()
    if "marshmallow" not in low:
        return clean_req, clean_req, None, False

    target_drops: int | None = None
    count_pat = re.compile(
        r"(?i)\b(?P<tok>\d+|one|two|three|four|five|another|single|a|an)\b"
        r"(?!\s*(?:mm|cm|m|deg|%|g|grams?)\b)(?:[\s,]+\w+){0,4}\s+marshmallows?\b"
    )
    m_cnt = count_pat.search(clean_req)
    if m_cnt:
        tok = m_cnt.group("tok").lower()
        val = int(tok) if tok.isdigit() else _NUM_WORDS_LE_FIVE.get(tok, 1)
        target_drops = min(max_count, max(1, val))
    elif not re.search(r"(?i)\b(?:all|every|lots|bunch|several|marshmallows)\b", low):
        # Singular "marshmallow" (e.g. "marshmallow from bowl", "more marshmallow") defaults to 1
        target_drops = 1

    if backup_extra <= 0:
        return clean_req, clean_req, target_drops, capped

    if target_drops is not None:
        ask_total = target_drops + backup_extra
        plan_query = (
            f"{clean_req} (Also include up to {backup_extra} extra distinct backup marshmallow actions "
            f"if visible — up to {ask_total} total ordered best-first — so the robot can skip straight "
            f"to a backup if a pick misses; it will stop after delivering {target_drops}.)"
        )
    else:
        plan_query = (
            f"{clean_req} (Order candidates best-first; maximum {max_count} delivered plus up to "
            f"{backup_extra} extra distinct backup candidates if visible.)"
        )
    return clean_req, plan_query, target_drops, capped


def _cap_plan_marshmallow_actions(
    plan: PlanResponse,
    max_count: int = _MAX_MARSHMALLOWS_PER_RUN,
    *,
    backup_extra: int = 0,
    target_count: int | None = None,
    explicit_many: bool = False,
) -> tuple[PlanResponse, bool]:
    """Limit marshmallow actions to `target + backup_extra`, flagging cap only when > `max_count` was requested."""
    raw_m = sum(1 for a in plan.actions if a.item_type == "marshmallow")
    eff_target = min(max_count, target_count) if target_count is not None else min(max_count, raw_m)
    keep_limit = eff_target + max(0, backup_extra)
    if target_count is not None:
        exceeded_max = target_count > max_count
    elif explicit_many:
        exceeded_max = raw_m > max_count
    else:
        exceeded_max = raw_m > keep_limit

    kept: list[PickDropAction] = []
    seen = 0
    for act in plan.actions:
        if act.item_type == "marshmallow":
            seen += 1
            if seen > keep_limit:
                continue
        kept.append(act)
    trimmed_plan = plan if len(kept) == len(plan.actions) else plan.model_copy(update={"actions": kept})
    return trimmed_plan, exceeded_max


@dataclass(frozen=True)
class MeasuredBowl:
    """Cached physical bowl dimensions measured from an angled wrist-camera glance."""

    center_xy: tuple[float, float]
    rim_height_mm: int
    diameter_mm: int | None
    radius_m: float
    item_center_z_mm: int | None = None


@dataclass(frozen=True)
class MeasuredCup:
    """Cached physical cup dimensions + outer visual signature measured from wrist side-view."""

    center_xy: tuple[float, float]
    height_mm: int
    diameter_mm: int | None
    radius_m: float
    visual_sig: CupVisualSignature | None = None


@dataclass
class _PendingCupMeasure:
    """In-flight background Gemini cup measurement pipelined behind Action 1's pick."""

    future: Future[CupMeasureResponse]
    pool: ThreadPoolExecutor
    cup_xy: tuple[float, float]
    est_cup_r: float
    cur_cup_sig: CupVisualSignature | None
    speak_thread: threading.Thread | None = None


@dataclass
class _RequestTiming:
    """Per-stage monotonic durations (s) from request start to first pick descent/grasp."""

    t_start: float
    capture_s: float = 0.0
    plan_s: float = 0.0
    measure_move_s: float = 0.0
    measure_wait_s: float = 0.0
    ik_s: float = 0.0
    pre_move_s: float = 0.0
    emitted: bool = False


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
        web_monitor: WebMonitorServer | None = None,
    ) -> None:
        del mode
        self.cfg = cfg
        self.calibration = calibration
        self.brain = brain
        self.cameras = cameras
        self.arm = arm
        self.gatekeeper = gatekeeper
        self.web_monitor = web_monitor
        brain_cfg = cfg.get("brain") or {}
        self.verify_drops = (
            bool(brain_cfg.get("verify_drops", True))
            if verify_drops is None
            else bool(verify_drops)
        )
        self.mode: str = "toy"
        self.kinematics = SO101Kinematics(cfg["kinematics"])
        self._measured_bowl: MeasuredBowl | None = None
        self._measured_cup: MeasuredCup | None = None
        self._last_inspect_end_pose: dict[str, float] | None = None
        self._pending_cup_measure: _PendingCupMeasure | None = None
        self._active_timing: _RequestTiming | None = None
        self._pre_speak_thread: threading.Thread | None = None
        self._active_obstacle_bowl: tuple[list[int] | None, int | None] = (None, None)
        self.marshmallow_drops_total: int = 0
        self.last_request_marshmallow_drops: int = 0
        self._last_plan_attempts: int = 0

    def _record_drop(self, action: PickDropAction) -> None:
        """Increment explicit drop counters after completing a verified pick-and-release."""
        if action.item_type != "marshmallow":
            return
        self.last_request_marshmallow_drops += 1
        self.marshmallow_drops_total += 1
        logger.info(
            "Recorded marshmallow cup drop #%d for request (session total >= %d).",
            self.last_request_marshmallow_drops,
            self.marshmallow_drops_total,
        )

    def _refresh_overhead_calibration(self, frame: Any) -> bool:
        """Detect ArUco markers on an uncovered overhead frame and refresh self.calibration."""
        new_cal, updated, note = refresh_calibration_from_frame(
            frame, self.calibration, self.cfg.get("aruco")
        )
        if updated:
            self.calibration = new_cal
            logger.info("Overhead ArUco auto-calibration solved (%s).", note)
        elif note not in ("no_aruco_cfg", "disabled", "invalid_frame", "frame_too_small"):
            logger.info("Overhead ArUco calibration kept existing (%s).", note)
        return updated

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
            if camera_name == "overhead":
                self._refresh_overhead_calibration(frame)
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
        return (
            f"Known supply bowl measurement (if the bowl is still in the same spot): "
            f"rim height = {b.rim_height_mm} mm{diam_str}. "
            "Use this measured bowl_rim_height_mm if picking from this bowl, and estimate current "
            "item_center_z_mm freshly from this overhead view (1 bottom layer of ~15 mm mini "
            "marshmallows is ~11-14 mm center height; 2 layers ~20-25 mm)."
        )

    def _cup_context_prompt(self) -> str:
        """Return cached cup measurement hint for subsequent single-image Gemini calls."""
        c = self._measured_cup
        if c is None:
            return ""
        diam_str = f", outer rim diameter ~{c.diameter_mm} mm" if c.diameter_mm else ""
        return (
            f"Known target cup measurement (if the same cup is still in the same spot): "
            f"rim height = {c.height_mm} mm{diam_str}. Use this measured cup_height_mm."
        )

    def _call_plan_task(self, overhead_jpeg: bytes, query: str) -> PlanResponse:
        bowl_ctx = self._bowl_context_prompt()
        cup_ctx = self._cup_context_prompt()
        kwargs: dict[str, Any] = {"mode": self.mode}
        if bowl_ctx:
            kwargs["bowl_context"] = bowl_ctx
        if cup_ctx:
            kwargs["cup_context"] = cup_ctx
        plan = self.brain.plan_task(overhead_jpeg, query, **kwargs)
        if isinstance(plan, PlanResponse) and plan.feasible and not plan.actions:
            logger.warning(
                "Gemini returned contradictory feasible=True with actions=[]; retrying planning once."
            )
            retry_query = (
                f"{query} (CRITICAL: previous response had feasible=true with actions=[]; "
                f"you MUST populate actions with coordinates for every item/cup, or set feasible=false.)"
            )
            plan = self.brain.plan_task(overhead_jpeg, retry_query, **kwargs)
        return plan

    def _apply_measured_cup(self, action: PickDropAction) -> PickDropAction:
        """Apply cached measured cup rim height to a PickDropAction."""
        c = self._measured_cup
        if c is None:
            return action
        return action.model_copy(update={"cup_height_mm": c.height_mm})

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

    def _extract_plan_obstacle_bowl(
        self, plan: PlanResponse
    ) -> tuple[list[int] | None, int | None]:
        """Return `(bowl_box, rim_height_mm)` for any supply bowl visible on the mat."""
        obs_box = getattr(plan, "obstacle_bowl_box", None)
        obs_rim = getattr(plan, "obstacle_bowl_rim_height_mm", None)
        if obs_box is None:
            for act in plan.actions:
                if act.bowl_box is not None:
                    obs_box = act.bowl_box
                    if obs_rim is None:
                        obs_rim = act.bowl_rim_height_mm
                    break
        if obs_box is not None and self._measured_bowl is not None:
            ws = self.cfg.get("workspace") or {}
            bcfg = ws.get("bowl_picking") or {}
            move_thresh = float(bcfg.get("remeasure_distance_m", 0.045))
            est_rim_m = (
                max(0.020, min(0.160, float(obs_rim) / 1000.0))
                if obs_rim is not None
                else float(bcfg.get("default_bowl_rim_z_m", 0.080))
            )
            try:
                bu0, bv0, bu1, bv1 = norm_box_to_pixels(
                    obs_box, self.calibration.image_width, self.calibration.image_height
                )
                bx, by, _ = self.calibration.pixel_to_base_xyz(
                    0.5 * (bu0 + bu1), 0.5 * (bv0 + bv1), z_target_m=0.5 * est_rim_m
                )
                if math.hypot(
                    bx - self._measured_bowl.center_xy[0], by - self._measured_bowl.center_xy[1]
                ) <= move_thresh:
                    obs_rim = self._measured_bowl.rim_height_mm
            except Exception:
                pass
        return obs_box, obs_rim

    def _maybe_measure_bowl(
        self,
        actions: list[PickDropAction],
        frame: Any,
    ) -> bool:
        """Slide the wrist camera to a side view to measure a new or moved supply bowl."""
        return self._maybe_measure_cup_and_bowl(
            PlanResponse(feasible=True, spoken_reply="", actions=list(actions)),
            frame,
            allow_cup=False,
        )

    def _cup_fence_rim_z_m(self, t: ResolvedActionTargets) -> float:
        """Use conservative tall-cup clearance while background cup measurement is still in flight."""
        if self._pending_cup_measure is not None:
            min_h = float((self.cfg.get("workspace") or {}).get("cup_inspect_min_height_m", 0.145))
            return max(float(t.cup_xyz[2]), min_h)
        return float(t.cup_xyz[2])

    def _store_measured_cup(
        self,
        cup_meas: Any,
        *,
        cup_xy: tuple[float, float],
        est_cup_r: float,
        cur_cup_sig: CupVisualSignature | None,
    ) -> bool:
        if not isinstance(cup_meas, CupMeasureResponse):
            return False
        diam_r = (cup_meas.cup_diameter_mm / 2000.0) if cup_meas.cup_diameter_mm else est_cup_r
        safe_r = max(est_cup_r, diam_r)  # Keep handle-safe radius from cup_box
        self._measured_cup = MeasuredCup(
            center_xy=cup_xy,
            height_mm=cup_meas.cup_height_mm,
            diameter_mm=cup_meas.cup_diameter_mm,
            radius_m=safe_r,
            visual_sig=cur_cup_sig,
        )
        logger.info(
            "Measured cup at (%.3f, %.3f): height=%dmm, diam=%smm, safe_r=%.0fmm (%s)",
            cup_xy[0],
            cup_xy[1],
            cup_meas.cup_height_mm,
            cup_meas.cup_diameter_mm if cup_meas.cup_diameter_mm is not None else "n/a",
            safe_r * 1000.0,
            cup_meas.reason,
        )
        return True

    def _finalize_pending_cup_measure(self) -> bool:
        """Await any background cup measurement, populate `_measured_cup`, and clean up its pool/speech."""
        pending = self._pending_cup_measure
        self._pending_cup_measure = None
        if pending is None:
            return False
        try:
            t_join0 = time.monotonic()
            cup_meas = pending.future.result()
            logger.info("[TIMING] cup_measure_join_wait=%.2fs", time.monotonic() - t_join0)
            return self._store_measured_cup(
                cup_meas,
                cup_xy=pending.cup_xy,
                est_cup_r=pending.est_cup_r,
                cur_cup_sig=pending.cur_cup_sig,
            )
        except Exception as exc:
            logger.warning("Gemini cup measurement failed (%s); using overhead estimate.", exc)
            return False
        finally:
            pending.pool.shutdown(wait=True)
            if pending.speak_thread is not None:
                pending.speak_thread.join(timeout=15.0)

    def _refresh_primary_queue_for_measured_cup(
        self,
        primary_queue: list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]],
        ws: dict[str, Any],
        joint_limits: Any,
    ) -> list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]]:
        """Re-resolve remaining queued actions once background cup measurement completes."""
        refreshed: list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]] = []
        obs_box, obs_rim = self._active_obstacle_bowl
        for act, _old_t, _old_wps in primary_queue:
            resolved = self._resolve_backup_candidate(
                act,
                ws,
                joint_limits,
                obstacle_bowl_box=obs_box,
                obstacle_bowl_rim_height_mm=obs_rim,
            )
            if resolved is not None:
                refreshed.append(resolved)
        return refreshed

    def _maybe_measure_cup_and_bowl(
        self,
        plan: PlanResponse,
        frame: Any,
        *,
        allow_cup: bool = True,
        announce: bool = False,
        return_home: bool = True,
        defer_cup_result: bool = False,
    ) -> bool:
        """Slide wrist camera to angled side views for new/moved/swapped cup and/or bowl in one trip.

        Returns True if a fresh bowl measurement was performed on this call.
        """
        self._finalize_pending_cup_measure()
        self._last_inspect_end_pose = None
        actions = list(plan.actions)
        if frame is None or self.brain is None or not actions:
            return False
        ws = self.cfg.get("workspace") or {}
        bcfg = ws.get("bowl_picking") or {}
        joint_limits = parse_joint_limits(self.cfg.get("arm"))

        cup_enabled = allow_cup and bool(ws.get("cup_side_measure_enabled", False))
        bowl_enabled = bool(bcfg.get("side_measure_enabled", True))
        if not cup_enabled and not bowl_enabled:
            return False

        obs_box, obs_rim = self._extract_plan_obstacle_bowl(plan)
        first_act = actions[0]
        first_bowl = next(
            (a for a in actions if a.bowl_box is not None or a.bowl_rim_height_mm is not None),
            None,
        )

        # 1. Decide whether the cup is new / moved / visually swapped
        need_cup = False
        cup_xy: tuple[float, float] = (0.0, 0.0)
        est_cup_rim_z = float(ws.get("cup_rim_z_m", 0.078))
        est_cup_r = float((ws.get("cup_fencing") or {}).get("default_cup_radius_m", 0.050))
        cur_cup_sig: CupVisualSignature | None = None
        t_cup0: ResolvedActionTargets | None = None
        if cup_enabled:
            t_cup0 = compute_action_targets(
                self.cfg,
                self.calibration,
                first_act,
                mode=self.mode,
                obstacle_bowl_box=obs_box,
                obstacle_bowl_rim_height_mm=obs_rim,
            )
            cup_xy = t_cup0.cup_fence_xy
            est_cup_rim_z = t_cup0.cup_xyz[2]
            est_cup_r = t_cup0.cup_radius_m
            cur_cup_sig = extract_cup_visual_signature(
                frame, first_act.cup_box, self.calibration.image_width, self.calibration.image_height
            )
            if self._measured_cup is None:
                logger.info(
                    "Cup cache miss (no prior measurement); measuring cup at (%.3f, %.3f).",
                    cup_xy[0],
                    cup_xy[1],
                )
                need_cup = True
            else:
                cup_thresh = float(ws.get("cup_remeasure_distance_m", 0.045))
                cup_dist = math.hypot(
                    cup_xy[0] - self._measured_cup.center_xy[0],
                    cup_xy[1] - self._measured_cup.center_xy[1],
                )
                hist_thresh = float(ws.get("cup_visual_change_threshold", 0.35))
                if cup_dist > cup_thresh:
                    logger.info(
                        "Cup cache miss (shift=%.1fmm > %.0fmm); re-measuring cup at (%.3f, %.3f).",
                        cup_dist * 1000.0,
                        cup_thresh * 1000.0,
                        cup_xy[0],
                        cup_xy[1],
                    )
                    need_cup = True
                elif cup_visual_changed(self._measured_cup.visual_sig, cur_cup_sig, hist_thresh=hist_thresh):
                    logger.info(
                        "Cup cache miss (visual signature changed at same spot, shift=%.1fmm); re-measuring cup.",
                        cup_dist * 1000.0,
                    )
                    need_cup = True
                else:
                    logger.info(
                        "Using cached cup measurement (height=%dmm, diam=%smm, shift=%.1fmm <= %.0fmm).",
                        self._measured_cup.height_mm,
                        self._measured_cup.diameter_mm if self._measured_cup.diameter_mm is not None else "n/a",
                        cup_dist * 1000.0,
                        cup_thresh * 1000.0,
                    )

        # 2. Decide whether the bowl is new / moved
        need_bowl = False
        bowl_xy: tuple[float, float] | None = None
        est_bowl_rim_z = float(bcfg.get("default_bowl_rim_z_m", 0.080))
        est_bowl_r = float(bcfg.get("default_bowl_radius_m", 0.065))
        t_bowl0: ResolvedActionTargets | None = None
        if bowl_enabled and first_bowl is not None:
            t_bowl0 = compute_action_targets(self.cfg, self.calibration, first_bowl, mode=self.mode)
            bowl_xy = t_bowl0.bowl_fence_xy or (t_bowl0.pick_xyz[0], t_bowl0.pick_xyz[1])
            est_bowl_rim_z = t_bowl0.bowl_rim_z_m or est_bowl_rim_z
            est_bowl_r = t_bowl0.bowl_radius_m or est_bowl_r
            move_thresh = float(bcfg.get("remeasure_distance_m", 0.045))
            if self._measured_bowl is None:
                need_bowl = True
            else:
                bowl_dist = math.hypot(
                    bowl_xy[0] - self._measured_bowl.center_xy[0],
                    bowl_xy[1] - self._measured_bowl.center_xy[1],
                )
                if bowl_dist > move_thresh:
                    need_bowl = True
                else:
                    logger.info(
                        "Using cached bowl measurement (rim=%dmm, diam=%smm, shift=%.1fmm <= %.0fmm).",
                        self._measured_bowl.rim_height_mm,
                        self._measured_bowl.diameter_mm if self._measured_bowl.diameter_mm is not None else "n/a",
                        bowl_dist * 1000.0,
                        move_thresh * 1000.0,
                    )

        if not need_cup and not need_bowl:
            return False

        # 3. Solve fence-safe side-view standoffs BEFORE moving
        obs_bowl_xy = t_cup0.bowl_fence_xy if t_cup0 is not None else bowl_xy
        obs_bowl_rim_z = t_cup0.bowl_rim_z_m if t_cup0 is not None else (est_bowl_rim_z if first_bowl is not None else None)
        obs_bowl_r = t_cup0.bowl_radius_m if t_cup0 is not None else (est_bowl_r if first_bowl is not None else None)

        cup_view_res: tuple[list[Waypoint], float] | None = None
        if need_cup:
            cup_view_res = solve_cup_view_waypoints(
                self.kinematics,
                cup_xy=cup_xy,
                cup_radius_m=est_cup_r,
                est_cup_rim_z_m=est_cup_rim_z,
                home_pose_deg=self.arm.home_pose_deg,
                workspace_cfg=ws,
                joint_limits_deg=joint_limits,
                bowl_xy=obs_bowl_xy,
                bowl_rim_z_m=obs_bowl_rim_z,
                bowl_radius_m=obs_bowl_r,
            )
            if cup_view_res is None:
                logger.warning("No fence-safe side-view standoff reachable for cup at %s; using overhead estimate.", cup_xy)
                need_cup = False

        bowl_view_res: tuple[list[Waypoint], float] | None = None
        direct_cup_to_bowl = False
        if need_bowl:
            assert bowl_xy is not None
            bowl_cup_xy = t_bowl0.cup_fence_xy if t_bowl0 is not None else cup_xy
            bowl_cup_r = t_bowl0.cup_radius_m if t_bowl0 is not None else est_cup_r
            bowl_cup_rim = (
                max(est_cup_rim_z, float(ws.get("cup_inspect_min_height_m", 0.145)))
                if need_cup
                else (
                    float(self._measured_cup.height_mm) / 1000.0
                    if self._measured_cup is not None
                    else (t_bowl0.cup_xyz[2] if t_bowl0 is not None else est_cup_rim_z)
                )
            )
            if need_cup and cup_view_res is not None:
                bowl_view_res = solve_bowl_view_waypoints(
                    self.kinematics,
                    bowl_xy=bowl_xy,
                    bowl_radius_m=est_bowl_r,
                    est_bowl_rim_z_m=est_bowl_rim_z,
                    home_pose_deg=self.arm.home_pose_deg,
                    workspace_cfg=ws,
                    from_joints_deg=cup_view_res[0][-1].joints_deg,
                    joint_limits_deg=joint_limits,
                    cup_xy=bowl_cup_xy,
                    cup_rim_z_m=bowl_cup_rim,
                    cup_radius_m=bowl_cup_r,
                )
                direct_cup_to_bowl = bowl_view_res is not None
            if bowl_view_res is None:
                bowl_view_res = solve_bowl_view_waypoints(
                    self.kinematics,
                    bowl_xy=bowl_xy,
                    bowl_radius_m=est_bowl_r,
                    est_bowl_rim_z_m=est_bowl_rim_z,
                    home_pose_deg=self.arm.home_pose_deg,
                    workspace_cfg=ws,
                    joint_limits_deg=joint_limits,
                    cup_xy=bowl_cup_xy,
                    cup_rim_z_m=bowl_cup_rim,
                    cup_radius_m=bowl_cup_r,
                )
            if bowl_view_res is None:
                logger.warning("No fence-safe side-view standoff reachable for bowl at %s; using overhead estimate.", bowl_xy)
                need_bowl = False

        if not need_cup and not need_bowl:
            return False

        # 4. Run arm inspection + Gemini measure_cup / measure_bowl (silent by default since item joke already speaks), then return home cleanly
        if need_cup and need_bowl:
            measure_msg = "One moment, I'm measuring the cup and bowl."
        elif need_cup:
            measure_msg = "One moment, I'm measuring the cup."
        else:
            measure_msg = "One moment, I'm measuring the bowl."

        speak_thread: threading.Thread | None = None
        if announce:
            if self.gatekeeper is not None:
                speak_thread = threading.Thread(
                    target=self._speak,
                    args=(measure_msg,),
                    daemon=True,
                    name="MeasureAnnounce",
                )
                speak_thread.start()
            else:
                self._speak(measure_msg)

        debug_dir = Path(str((ws.get("wrist_servo") or {}).get("debug_dir", "data")))
        overhead_jpeg = self._encode_brain_jpeg(frame, "verify")
        pool = ThreadPoolExecutor(max_workers=2)
        cup_future: Future[CupMeasureResponse] | None = None
        bowl_future: Future[BowlMeasureResponse] | None = None
        moved_from_home = False
        last_inspect_pose: dict[str, float] | None = None
        last_inspect_label = ""
        capture_failed = False
        lens_blocked_exc: _LensCoverBlockedError | None = None
        deferred_cup = False

        def _run_cup_measure(
            side_frame: Any, side_jpeg: bytes, cam_z_m: float
        ) -> CupMeasureResponse:
            try:
                debug_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug_dir / "cup_measure_debug.jpg"), side_frame)
            except Exception:
                pass
            return self.brain.measure_cup(
                overhead_jpeg,
                side_jpeg,
                camera_z_mm=int(round(cam_z_m * 1000.0)),
            )

        def _run_bowl_measure(
            side_frame: Any, side_jpeg: bytes, cam_z_m: float, item_type: str
        ) -> BowlMeasureResponse:
            try:
                debug_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(debug_dir / "bowl_measure_debug.jpg"), side_frame)
            except Exception:
                pass
            return self.brain.measure_bowl(
                overhead_jpeg,
                side_jpeg,
                camera_z_mm=int(round(cam_z_m * 1000.0)),
                item_type=item_type,
            )

        try:
            t_mm0 = time.monotonic()
            try:
                if need_cup and cup_view_res is not None:
                    self._measured_cup = None
                    cup_wps, cup_cam_z_m = cup_view_res
                    self.arm.execute_waypoints(cup_wps)
                    moved_from_home = True
                    last_inspect_pose = dict(cup_wps[-1].joints_deg)
                    last_inspect_label = cup_wps[-1].label
                    cup_side_frame = self.cameras.capture_wrist()
                    self._assert_frame_uncovered(cup_side_frame, "wrist")
                    cup_side_jpeg = self._encode_brain_jpeg(cup_side_frame, "verify")
                    cup_future = pool.submit(_run_cup_measure, cup_side_frame, cup_side_jpeg, cup_cam_z_m)
                if need_bowl and bowl_view_res is not None and first_bowl is not None:
                    bowl_wps, bowl_cam_z_m = bowl_view_res
                    if moved_from_home and not direct_cup_to_bowl:
                        self.arm.move_home()
                        moved_from_home = False
                        last_inspect_pose = None
                        last_inspect_label = ""
                    self.arm.execute_waypoints(bowl_wps)
                    moved_from_home = True
                    last_inspect_pose = dict(bowl_wps[-1].joints_deg)
                    last_inspect_label = bowl_wps[-1].label
                    bowl_side_frame = self.cameras.capture_wrist()
                    self._assert_frame_uncovered(bowl_side_frame, "wrist")
                    bowl_side_jpeg = self._encode_brain_jpeg(bowl_side_frame, "verify")
                    bowl_future = pool.submit(
                        _run_bowl_measure, bowl_side_frame, bowl_side_jpeg, bowl_cam_z_m, first_bowl.item_type
                    )
            except _LensCoverBlockedError as exc:
                capture_failed = True
                lens_blocked_exc = exc
                raise
            except Exception as exc:
                capture_failed = True
                logger.warning("Side-view measurement capture failed (%s); falling back to overhead estimate.", exc)
            finally:
                if moved_from_home:
                    if return_home or capture_failed or last_inspect_pose is None:
                        self.arm.move_home()
                    else:
                        self._last_inspect_end_pose = last_inspect_pose
                        logger.info(
                            "Holding at %s pose for direct transition to Action 1 (skipping home fold).",
                            last_inspect_label or "INSPECT",
                        )
                if self._active_timing is not None:
                    self._active_timing.measure_move_s += time.monotonic() - t_mm0

            bowl_fresh = False
            if bowl_future is not None:
                assert bowl_xy is not None
                t_mw0 = time.monotonic()
                try:
                    meas = bowl_future.result()
                    if isinstance(meas, BowlMeasureResponse):
                        meas_r = (meas.bowl_diameter_mm / 2000.0) if meas.bowl_diameter_mm else est_bowl_r
                        self._measured_bowl = MeasuredBowl(
                            center_xy=bowl_xy,
                            rim_height_mm=meas.bowl_rim_height_mm,
                            diameter_mm=meas.bowl_diameter_mm,
                            radius_m=meas_r,
                            item_center_z_mm=meas.item_center_z_mm,
                        )
                        bowl_fresh = True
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
                except Exception as exc:
                    logger.warning("Gemini bowl measurement failed (%s); using overhead estimate.", exc)
                finally:
                    if self._active_timing is not None:
                        self._active_timing.measure_wait_s += time.monotonic() - t_mw0

            if cup_future is not None:
                if defer_cup_result and lens_blocked_exc is None and not cup_future.done():
                    self._pending_cup_measure = _PendingCupMeasure(
                        future=cup_future,
                        pool=pool,
                        cup_xy=cup_xy,
                        est_cup_r=est_cup_r,
                        cur_cup_sig=cur_cup_sig,
                        speak_thread=speak_thread,
                    )
                    deferred_cup = True
                    logger.info("Pipelining Gemini measure_cup in background behind Action 1 pick.")
                else:
                    t_mw0 = time.monotonic()
                    try:
                        cup_meas = cup_future.result()
                        self._store_measured_cup(
                            cup_meas,
                            cup_xy=cup_xy,
                            est_cup_r=est_cup_r,
                            cur_cup_sig=cur_cup_sig,
                        )
                    except Exception as exc:
                        logger.warning("Gemini cup measurement failed (%s); using overhead estimate.", exc)
                    finally:
                        if self._active_timing is not None:
                            self._active_timing.measure_wait_s += time.monotonic() - t_mw0
            return bowl_fresh
        finally:
            if not deferred_cup:
                if lens_blocked_exc is not None:
                    pool.shutdown(wait=False, cancel_futures=True)
                else:
                    pool.shutdown(wait=True)
                if speak_thread is not None:
                    speak_thread.join(timeout=15.0)

    def premeasure_scene(self, *, announce: bool = False) -> bool:
        """Silently detect and side-measure any visible cup/bowl at startup before requests arrive."""
        if self.brain is None or getattr(self.arm, "dry_run", False) is True:
            return False
        ws = self.cfg.get("workspace") or {}
        bcfg = ws.get("bowl_picking") or {}
        if not bool(ws.get("cup_side_measure_enabled", False)) and not bool(
            bcfg.get("side_measure_enabled", True)
        ):
            return False

        t0 = time.monotonic()
        try:
            frame = self.cameras.capture_overhead()
            self._assert_frame_uncovered(frame, "overhead")
            overhead_jpeg = self._encode_brain_jpeg(frame, "plan")
            plan = self._call_plan_task(
                overhead_jpeg,
                "locate 1 marshmallow and the cup so I can measure the cup and bowl",
            )
        except Exception as exc:
            logger.warning("Startup cup/bowl pre-measure planning failed (%s); continuing.", exc)
            return False

        if not isinstance(plan, PlanResponse) or not plan.actions:
            logger.info("Startup pre-measure found no tabletop target actions; skipping.")
            return False

        prescan_plan = plan
        obs_box, obs_rim = self._extract_plan_obstacle_bowl(plan)
        if obs_box is not None and not any(
            a.bowl_box is not None or a.bowl_rim_height_mm is not None for a in plan.actions
        ):
            first_with_bowl = plan.actions[0].model_copy(
                update={
                    "bowl_box": list(obs_box),
                    "bowl_rim_height_mm": obs_rim if obs_rim is not None else plan.actions[0].bowl_rim_height_mm,
                }
            )
            prescan_plan = plan.model_copy(update={"actions": [first_with_bowl, *plan.actions[1:]]})

        measured = False
        try:
            bowl_fresh = self._maybe_measure_cup_and_bowl(
                prescan_plan,
                frame,
                allow_cup=True,
                announce=announce,
            )
            measured = bowl_fresh or self._measured_cup is not None or self._measured_bowl is not None
        finally:
            try:
                self.arm.relax_at_home()
            except Exception as exc:
                logger.warning("Failed to relax arm after startup pre-measure: %s", exc)
        logger.info(
            "Startup scene pre-measure finished in %.2fs (cup=%s, bowl=%s).",
            time.monotonic() - t0,
            "cached" if self._measured_cup is not None else "none",
            "cached" if self._measured_bowl is not None else "none",
        )
        return measured

    def _join_pre_speak_thread(self, timeout_s: float = 15.0) -> None:
        """Wait for any concurrent acknowledgement/joke speech thread before speaking again or returning."""
        thread = self._pre_speak_thread
        if thread is not None and threading.current_thread() is not thread:
            thread.join(timeout=timeout_s)
            if not thread.is_alive():
                self._pre_speak_thread = None

    def record_heard(self, text: str) -> None:
        """Forward a heard phrase to the web monitor transcript box when active."""
        if self.web_monitor is not None:
            self.web_monitor.record_heard(text)

    def record_say(self, text: str) -> None:
        """Forward a spoken phrase to the web monitor transcript box when active."""
        if self.web_monitor is not None:
            self.web_monitor.record_say(text)

    def _publish_live_plan_overlay(
        self,
        action: PickDropAction,
        t: ResolvedActionTargets,
        waypoints: list[Waypoint],
        *,
        queued_actions: list[PickDropAction] = (),
        rejected: list[tuple[PickDropAction, str]] = (),
    ) -> None:
        """Project active targets and key FK waypoints to the live web monitor without blocking."""
        if self.web_monitor is None:
            return
        path_labels = {
            "PRE_GRASP",
            "DESCEND_TO_ITEM",
            "LIFT_CLEAR",
            "POCKET_CHECK",
            "TRANSIT_OVER_CUP",
            "DESCEND_TO_CUP_DROP",
        }
        path_uv: list[tuple[int, int]] = []
        if hasattr(self.calibration, "base_xyz_to_pixel"):
            for wp in waypoints:
                if wp.label not in path_labels and not wp.label.startswith("CUP_DETOUR"):
                    continue
                try:
                    wx, wy, wz = self.kinematics.solve_fk(wp.joints_deg)
                    u, v = self.calibration.base_xyz_to_pixel(wx, wy, wz)
                    path_uv.append((int(round(u)), int(round(v))))
                except Exception:
                    pass
        status = f"ACTIVE: {action.item_type} ({t.pick_pitch_deg:.0f}deg, cup={t.cup_pitch_deg:.0f}deg)"
        self.web_monitor.set_plan_overlay(
            active_action=action,
            active_targets=t,
            calibration=self.calibration,
            path_uv=path_uv,
            queued_actions=list(queued_actions),
            rejected=list(rejected),
            status_label=status,
        )
        self.web_monitor.set_wrist_overlay(
            pitch_deg=t.pick_pitch_deg,
            status_label=f"WRIST {t.pick_pitch_deg:.0f}deg | {action.item_type}",
        )

    def _speak(self, message: str) -> None:
        if not message:
            return
        self._join_pre_speak_thread()
        print(f"[ROBOT] {message}")
        if self.gatekeeper is not None:
            self.gatekeeper.speak(message)
        else:
            self.record_say(message)

    def _split_action_waypoints(self, waypoints: list[Waypoint]) -> tuple[list[Waypoint], list[Waypoint], list[Waypoint]]:
        """Split a pick-and-drop sequence into pre-grasp, pick-and-lift, and transit-home stages."""
        pre_idx = next((i for i, w in enumerate(waypoints) if w.label == "PRE_GRASP"), None)
        transit_idx = next((i for i, w in enumerate(waypoints) if w.label == "TRANSIT_OVER_CUP"), None)
        if pre_idx is None or transit_idx is None or transit_idx <= pre_idx:
            return waypoints, [], []
        return waypoints[: pre_idx + 1], waypoints[pre_idx + 1 : transit_idx], waypoints[transit_idx:]

    def _reroute_to_pre_from_pose(
        self,
        to_pre: list[Waypoint],
        t: ResolvedActionTargets,
        start_pose_deg: dict[str, float],
    ) -> list[Waypoint] | None:
        """Verify/detour `to_pre` from an intermediate cup/bowl pose without folding home."""
        core_pre = [w for w in to_pre if not w.label.startswith(("CUP_DETOUR", "HOME_DETOUR"))]
        if not core_pre:
            return to_pre
        ws = self.cfg["workspace"]
        cup_rim_z = self._cup_fence_rim_z_m(t)
        effective_ws = {
            **ws,
            "cup_rim_z_m": cup_rim_z,
            "cup_drop_z_m": max(t.cup_drop_z_m, cup_rim_z + float(ws.get("cup_drop_clearance_m", 0.014))),
            "transit_z_m": max(t.transit_z_m, cup_rim_z + float(ws.get("cup_transit_clearance_m", 0.035))),
        }
        spec = resolve_cup_fence_spec(
            t.cup_fence_xy,
            cup_rim_z,
            effective_ws,
            cup_radius_m=t.cup_radius_m,
        )
        bowl_spec = resolve_bowl_fence_spec(
            t.bowl_fence_xy,
            t.bowl_rim_z_m,
            effective_ws,
            bowl_radius_m=t.bowl_radius_m,
            as_obstacle=not t.is_bowl_pick,
        )
        if spec is None and bowl_spec is None:
            return core_pre
        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        if len(core_pre) > 1 and core_pre[-1].label == "PRE_GRASP":
            try:
                direct_res = enforce_cup_fence(
                    self.kinematics,
                    [core_pre[-1]],
                    start_pose_deg,
                    spec,
                    joint_limits,
                    bowl_spec=bowl_spec,
                    allow_bowl_pick_mouth=t.is_bowl_pick,
                )
                if not direct_res.detour_applied:
                    return direct_res.waypoints
            except CupFenceViolation:
                pass
        try:
            fres = enforce_cup_fence(
                self.kinematics,
                core_pre,
                start_pose_deg,
                spec,
                joint_limits,
                bowl_spec=bowl_spec,
                allow_bowl_pick_mouth=t.is_bowl_pick,
            )
            return fres.waypoints
        except CupFenceViolation as exc:
            logger.debug("Direct transition to next pick blocked (%s); falling back via home.", exc)
            return None

    def _move_bowl_pick_to_pocket_check(
        self,
        t_cur: ResolvedActionTargets,
        pick_lift: list[Waypoint],
        grip_res: Any,
    ) -> dict[str, float] | None:
        """Move closed jaws to an open-mat POCKET_CHECK pose (not over bowl or cup) before wrist pocket check."""
        if not t_cur.is_bowl_pick or not pick_lift:
            return None
        ws = self.cfg["workspace"]
        bcfg = ws.get("bowl_picking") or {}
        bowl_xy = t_cur.bowl_fence_xy or (t_cur.pick_xyz[0], t_cur.pick_xyz[1])
        bowl_r = float(t_cur.bowl_radius_m or bcfg.get("default_bowl_radius_m", 0.065))
        cup_xy = t_cur.cup_fence_xy or (t_cur.cup_xyz[0], t_cur.cup_xyz[1])
        cup_r = float(t_cur.cup_radius_m)
        cup_rim_z = self._cup_fence_rim_z_m(t_cur)
        z_check = max(
            float(t_cur.transit_z_m),
            (float(t_cur.bowl_rim_z_m) + float(bcfg.get("rim_transit_clearance_m", 0.035)))
            if t_cur.bowl_rim_z_m is not None
            else 0.0,
            cup_rim_z + 0.035,
        )
        raw_pct = getattr(grip_res, "final_pct", None)
        grip_pct = (
            float(raw_pct)
            if isinstance(raw_pct, (int, float))
            else float(pick_lift[-1].joints_deg.get("gripper", t_cur.close_pct))
        )
        from_pose = dict(pick_lift[-1].joints_deg)
        from_pose["gripper"] = grip_pct
        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        check_wps = solve_bowl_pocket_check_waypoints(
            self.kinematics,
            bowl_xy=bowl_xy,
            bowl_radius_m=bowl_r,
            cup_xy=cup_xy,
            cup_radius_m=cup_r,
            z_check_m=z_check,
            gripper_pct=grip_pct,
            from_joints_deg=from_pose,
            workspace_cfg=ws,
            bowl_rim_z_m=t_cur.bowl_rim_z_m,
            cup_rim_z_m=cup_rim_z,
            joint_limits_deg=joint_limits,
            preferred_pitch_deg=t_cur.pick_pitch_deg,
        )
        if not check_wps:
            logger.debug("No off-bowl POCKET_CHECK pose reachable; checking pocket at LIFT_CLEAR.")
            return None
        self.arm.execute_waypoints(check_wps, contact_cfg=None)
        return dict(check_wps[-1].joints_deg)

    def _reroute_transit_from_pose(
        self,
        transit_wps: list[Waypoint],
        t: ResolvedActionTargets,
        start_pose_deg: dict[str, float],
        *,
        strict: bool = False,
    ) -> list[Waypoint] | None:
        """Re-verify/detour cup transit when starting from a POCKET_CHECK or LIFT_CLEAR pose."""
        core_transit = [w for w in transit_wps if not w.label.startswith("CUP_DETOUR")]
        if not core_transit:
            return transit_wps
        ws = self.cfg["workspace"]
        effective_ws = {
            **ws,
            "cup_rim_z_m": t.cup_xyz[2],
            "cup_drop_z_m": t.cup_drop_z_m,
            "transit_z_m": t.transit_z_m,
        }
        spec = resolve_cup_fence_spec(
            t.cup_fence_xy,
            t.cup_xyz[2],
            effective_ws,
            cup_radius_m=t.cup_radius_m,
        )
        bowl_spec = resolve_bowl_fence_spec(
            t.bowl_fence_xy,
            t.bowl_rim_z_m,
            effective_ws,
            bowl_radius_m=t.bowl_radius_m,
            as_obstacle=not t.is_bowl_pick,
        )
        if spec is None and bowl_spec is None:
            out = core_transit
        else:
            joint_limits = parse_joint_limits(self.cfg.get("arm"))
            try:
                fres = enforce_cup_fence(
                    self.kinematics,
                    core_transit,
                    start_pose_deg,
                    spec,
                    joint_limits,
                    bowl_spec=bowl_spec,
                    allow_bowl_pick_mouth=t.is_bowl_pick,
                )
                out = fres.waypoints
            except CupFenceViolation as exc:
                if strict:
                    logger.warning("Measured cup transit reroute blocked by safety fence (%s).", exc)
                    return None
                logger.debug("Cup transit reroute from POCKET_CHECK failed (%s); keeping planned transit.", exc)
                return transit_wps

        if out and out[0].label == "TRANSIT_OVER_CUP":
            try:
                sx, sy, _ = self.kinematics.solve_fk(start_pose_deg)
                dist_to_cup = math.hypot(t.cup_xyz[0] - sx, t.cup_xyz[1] - sy)
                cur_dur = float(out[0].duration_s) if out[0].duration_s is not None else 1.1
                scaled_dur = round(max(0.55, min(cur_dur, 0.45 + 2.5 * dist_to_cup)), 2)
                out = [Waypoint(out[0].label, dict(out[0].joints_deg), duration_s=scaled_dur), *out[1:]]
            except Exception:
                pass
        return out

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
            if self.web_monitor is not None and det.found and det.centroid_uv is not None:
                self.web_monitor.set_wrist_overlay(
                    pitch_deg=t_cur.pick_pitch_deg,
                    status_label=f"WRIST {t_cur.pick_pitch_deg:.0f}deg | {action.item_type}",
                    centroid_uv=det.centroid_uv,
                    update_centroid=True,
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
                    bowl_rim_z_m=t_cur.bowl_rim_z_m,
                    bowl_radius_m=t_cur.bowl_radius_m,
                    bowl_fence_xy=t_cur.bowl_fence_xy,
                    is_bowl_pick=t_cur.is_bowl_pick,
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
            cup_rim_z = self._cup_fence_rim_z_m(t_cur)
            fspec = resolve_cup_fence_spec(
                t_cur.cup_fence_xy,
                cup_rim_z,
                effective_ws,
                cup_radius_m=t_cur.cup_radius_m,
            )
            bspec = resolve_bowl_fence_spec(
                t_cur.bowl_fence_xy,
                t_cur.bowl_rim_z_m,
                effective_ws,
                bowl_radius_m=t_cur.bowl_radius_m,
                as_obstacle=not t_cur.is_bowl_pick,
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
            if cur_pre is not None and nudge_wp is not None and bspec is not None:
                cb_step = check_joint_segment_bowl_fence(
                    self.kinematics,
                    cur_pre.joints_deg,
                    nudge_wp.joints_deg,
                    bspec,
                    allow_pick_mouth=t_cur.is_bowl_pick,
                )
                if cb_step < 0.0:
                    logger.warning(
                        "Wrist nudge spline (%.1f, %.1f)mm dips into bowl fence (%.1fmm); keeping current target.",
                        dx_m * 1000.0,
                        dy_m * 1000.0,
                        cb_step * 1000.0,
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
            if self.web_monitor is not None:
                self._publish_live_plan_overlay(action, t_cur, rebuilt)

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
            retry_query = (
                f"put 1 {prev_action.item_type} in the cup"
                if prev_action.item_type == "marshmallow"
                else f"put the {prev_action.item_type} in the cup"
            )
            new_plan = self._call_plan_task(overhead_jpeg, retry_query)
        except _LensCoverBlockedError:
            raise
        except Exception as exc:
            logger.warning("Overhead retry re-acquire failed (%s)", exc)
            return None
        if not isinstance(new_plan, PlanResponse):
            return None
        if not new_plan.feasible or not new_plan.actions:
            self._save_infeasible_plan_debug(frame, new_plan, "retry_relocate")
            return new_plan, None

        picked = next(
            (a for a in new_plan.actions if a.item_type == prev_action.item_type),
            new_plan.actions[0],
        )
        picked = self._apply_measured_cup(picked)
        obs_box, obs_rim = self._extract_plan_obstacle_bowl(new_plan)
        if obs_box is None:
            obs_box, obs_rim = self._active_obstacle_bowl
        t_new = compute_action_targets(
            self.cfg,
            self.calibration,
            picked,
            mode=self.mode,
            obstacle_bowl_box=obs_box,
            obstacle_bowl_rim_height_mm=obs_rim,
            measured_cup_radius_m=self._measured_cup.radius_m if self._measured_cup is not None else None,
        )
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
                is_bowl_pick=t_new.is_bowl_pick,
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

    @staticmethod
    def _is_item_type_allowed(scfg: dict, key: str, item_type: str | None) -> bool:
        raw_types = scfg.get(key, ["marshmallow"])
        if raw_types is None:
            return True
        if isinstance(raw_types, str):
            allowed = {t.strip().lower() for t in raw_types.split(",") if t.strip()}
        else:
            allowed = {str(t).strip().lower() for t in raw_types if str(t).strip()}
        if not allowed:
            return True
        norm_type = str(item_type or "marshmallow").strip().lower()
        return norm_type in allowed

    def _should_verify_pocket(self, item_type: str | None = None) -> bool:
        """Return True when the wrist camera should check the closed pocket for `item_type`."""
        scfg = (self.cfg.get("workspace") or {}).get("wrist_servo") or {}
        if not bool(scfg.get("enabled", False)) or not bool(scfg.get("verify_pocket", True)):
            return False
        return self._is_item_type_allowed(scfg, "verify_pocket_item_types", item_type)

    def _should_wrist_nudge(self, item_type: str | None, t: ResolvedActionTargets) -> bool:
        """Return True when the wrist camera should run pre-grasp XY centering for `item_type`."""
        scfg = (self.cfg.get("workspace") or {}).get("wrist_servo") or {}
        if not bool(scfg.get("enabled", False)):
            return False
        if not self._is_item_type_allowed(scfg, "nudge_item_types", item_type):
            return False
        p20 = scfg.get("pitched_20")
        has_pitched_servo = isinstance(p20, dict) and bool(p20.get("enabled", False)) and bool(p20.get("pinch_uv"))
        return (t.pick_pitch_deg <= -89.9) or (has_pitched_servo and not t.is_bowl_pick)

    def _resolve_grip_check_logic(
        self, item_type: str | None = None
    ) -> Literal["and", "or", "wrist_only", "none"]:
        """Resolve hold verification mode ('wrist_only', 'and', 'or', or 'none') by item type."""
        scfg = (self.cfg.get("workspace") or {}).get("wrist_servo") or {}
        raw = str(scfg.get("grip_check_logic", "or")).strip().lower()
        base: Literal["and", "or", "wrist_only", "none"]
        if raw in {"and", "or", "wrist_only", "none"}:
            base = raw  # type: ignore[assignment]
        else:
            logger.warning("Unknown wrist_servo.grip_check_logic=%r; defaulting to 'or'.", raw)
            base = "or"

        if item_type is not None and item_type != "marshmallow":
            non_marsh_raw = scfg.get("non_marshmallow_grip_check_logic")
            if non_marsh_raw is not None:
                non_marsh = str(non_marsh_raw).strip().lower()
                if non_marsh in {"and", "or", "wrist_only", "none"}:
                    return non_marsh  # type: ignore[return-value]
                logger.warning(
                    "Unknown wrist_servo.non_marshmallow_grip_check_logic=%r; defaulting to 'or'.",
                    non_marsh_raw,
                )
                return "or"
            if base == "wrist_only":
                return "or"
        return base

    def _check_pick_held(
        self,
        grip_res: Any,
        open_frame: Any,
        *,
        use_wrist_pocket: bool,
        use_tactile: bool,
        debug_dir: Path,
        item_type: str | None = None,
    ) -> tuple[bool, float | None]:
        """Check whether the gripped object is held using wrist vision and/or post-lift torque."""
        tactile_held = bool(grip_res and grip_res.contact_detected)
        grip_dbg = self._format_grip_debug(grip_res)
        logic = self._resolve_grip_check_logic(item_type=item_type)
        if logic == "none":
            logger.debug("Grip check skipped (mode=none, %s).", grip_dbg)
            return True, None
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
            prefer_bright=(item_type is None or item_type == "marshmallow"),
        )
        scfg = resolve_wrist_servo_cfg(self.cfg)
        max_history = max(0, int(scfg.get("pocket_history_max", 100)))
        save_pocket_debug_image(
            debug_dir,
            vis_chk,
            occupied=chk.occupied,
            fill_ratio=chk.fill_ratio,
            max_history=max_history,
        )

        if logic == "wrist_only" or not use_tactile:
            held = bool(chk.occupied)
            mode_tag = "wrist_only"
        elif logic == "and":
            held = bool(chk.occupied and tactile_held)
            mode_tag = "and"
        else:
            held = bool(chk.occupied or tactile_held)
            mode_tag = "or"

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

    def _resolve_exec_contact_cfg(
        self,
        contact_cfg: dict[str, Any] | None,
        item_type: str,
        *,
        use_wrist_pocket: bool,
    ) -> dict[str, Any] | None:
        """Resolve tactile grip config, skipping redundant LIFT_CLEAR torque re-check for marshmallows when pocket vision verifies."""
        action_contact = resolve_action_contact_cfg(contact_cfg, item_type, self.mode)
        if (
            action_contact is not None
            and use_wrist_pocket
            and item_type == "marshmallow"
            and "recheck_after_lift" not in action_contact
        ):
            return {**action_contact, "recheck_after_lift": False}
        return action_contact

    def _execute_action_with_wrist(
        self,
        action: PickDropAction,
        t: ResolvedActionTargets,
        waypoints: list[Waypoint],
        contact_cfg: dict[str, Any],
        request_text: str = "",
        *,
        return_home_on_drop: bool = True,
        skip_empty_retry: bool = False,
        prior_drops: int = 0,
        start_pose_deg: dict[str, float] | None = None,
        speak_on_failure: bool = True,
    ) -> tuple[bool, dict[str, float] | None]:
        """Execute one pick-and-drop sequence, skipping return-home between picks when more picks follow."""
        ws = self.cfg["workspace"]
        scfg = ws.get("wrist_servo") or {}
        wrist_enabled = bool(scfg.get("enabled", False))
        use_wrist_pocket = self._should_verify_pocket(action.item_type)
        action_contact = self._resolve_exec_contact_cfg(
            contact_cfg, action.item_type, use_wrist_pocket=use_wrist_pocket
        )
        use_tactile = bool(action_contact and action_contact.get("enabled", False))

        to_pre, pick_lift, transit_home = self._split_action_waypoints(waypoints)
        if not pick_lift or not transit_home:
            if self._pending_cup_measure is not None:
                self._finalize_pending_cup_measure()
            if start_pose_deg is not None:
                self.arm.move_home()
            self.arm.execute_waypoints(waypoints, contact_cfg=action_contact)
            return True, None

        t_pre0 = time.monotonic()
        exec_to_pre = to_pre
        if start_pose_deg is not None:
            rerouted = self._reroute_to_pre_from_pose(to_pre, t, start_pose_deg)
            if rerouted is not None:
                exec_to_pre = rerouted
            else:
                self.arm.move_home()

        run_nudge = self._should_wrist_nudge(action.item_type, t)
        self.arm.execute_waypoints(exec_to_pre, contact_cfg=action_contact)
        if run_nudge:
            t_cur, rebuilt, open_frame = self._wrist_nudge_pick_xy(action, t, waypoints)
        else:
            if wrist_enabled:
                if t.pick_pitch_deg <= -89.9:
                    logger.info(
                        "Skipping wrist XY centering nudge for item_type=%s (using overhead pick target).",
                        action.item_type,
                    )
                elif use_wrist_pocket:
                    logger.info(
                        "Pitched pick (pitch=%.1fdeg, cup=%.1fdeg): skipping wrist XY centering nudge; checking pocket at LIFT_CLEAR.",
                        t.pick_pitch_deg,
                        t.cup_pitch_deg,
                    )
                else:
                    logger.info(
                        "Pitched pick (pitch=%.1fdeg, cup=%.1fdeg, item_type=%s): skipping wrist XY centering nudge.",
                        t.pick_pitch_deg,
                        t.cup_pitch_deg,
                        action.item_type,
                    )
            t_cur, rebuilt, open_frame = t, waypoints, None

        debug_dir = Path(str(scfg.get("debug_dir", "data")))
        max_regrabs = int(scfg.get("max_regrab_attempts", 1))
        _, pick_lift, transit_home = self._split_action_waypoints(rebuilt)
        if self._active_timing is not None and not self._active_timing.emitted:
            self._active_timing.pre_move_s = time.monotonic() - t_pre0
            self._active_timing.emitted = True
            logger.info(
                "[TIMING] total=%.2fs | capture=%.2fs plan=%.2fs measure_move=%.2fs measure_wait=%.2fs ik=%.2fs move=%.2fs",
                time.monotonic() - self._active_timing.t_start,
                self._active_timing.capture_s,
                self._active_timing.plan_s,
                self._active_timing.measure_move_s,
                self._active_timing.measure_wait_s,
                self._active_timing.ik_s,
                self._active_timing.pre_move_s,
            )
        grip_res = self.arm.execute_waypoints(pick_lift, contact_cfg=action_contact)
        check_pose: dict[str, float] | None = None
        if use_wrist_pocket and t_cur.is_bowl_pick:
            check_pose = self._move_bowl_pick_to_pocket_check(t_cur, pick_lift, grip_res)
        lift_end_pose = check_pose or (dict(pick_lift[-1].joints_deg) if pick_lift else None)

        reacquired = False
        held = True
        if (use_wrist_pocket or use_tactile) and (skip_empty_retry or max_regrabs > 0 or t_cur.is_bowl_pick):
            held, fill_ratio = self._check_pick_held(
                grip_res,
                open_frame,
                use_wrist_pocket=use_wrist_pocket,
                use_tactile=use_tactile,
                debug_dir=debug_dir,
                item_type=action.item_type,
            )
            if not held:
                grip_dbg = self._format_grip_debug(grip_res)
                if skip_empty_retry:
                    logger.warning(
                        "Pick empty (%s); moving on without retrying this spot.",
                        grip_dbg,
                    )
                    return False, lift_end_pose

                if max_regrabs > 0:
                    for attempt in range(max_regrabs):
                        if attempt > 0:
                            held, fill_ratio = self._check_pick_held(
                                grip_res,
                                open_frame,
                                use_wrist_pocket=use_wrist_pocket,
                                use_tactile=use_tactile,
                                debug_dir=debug_dir,
                                item_type=action.item_type,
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
                                if prior_drops == 0 and speak_on_failure:
                                    self._speak(
                                        new_plan.spoken_reply
                                        or f"I lost sight of the {action.item_type} after retrying — could you place it back in view?"
                                    )
                                return False, None
                            reacquired = True
                            action, t_cur, rebuilt = resolved_new
                            use_wrist_pocket = self._should_verify_pocket(action.item_type)
                            action_contact = self._resolve_exec_contact_cfg(
                                contact_cfg, action.item_type, use_wrist_pocket=use_wrist_pocket
                            )
                            use_tactile = bool(action_contact and action_contact.get("enabled", False))
                            run_nudge = self._should_wrist_nudge(action.item_type, t_cur)
                            to_pre, _, _ = self._split_action_waypoints(rebuilt)
                            self.arm.execute_waypoints(to_pre, contact_cfg=action_contact)
                            if run_nudge:
                                t_cur, rebuilt, open_frame = self._wrist_nudge_pick_xy(action, t_cur, rebuilt)
                            _, pick_lift, transit_home = self._split_action_waypoints(rebuilt)
                            grip_res = self.arm.execute_waypoints(pick_lift, contact_cfg=action_contact)
                            check_pose = (
                                self._move_bowl_pick_to_pocket_check(t_cur, pick_lift, grip_res)
                                if (use_wrist_pocket and t_cur.is_bowl_pick)
                                else None
                            )
                            continue

                        pre_wp = next((w for w in rebuilt if w.label == "PRE_GRASP"), None)
                        if pre_wp is None:
                            break
                        self.arm.move_to_joints(pre_wp.joints_deg, duration_s=0.7)
                        if run_nudge:
                            t_cur, rebuilt, open_frame = self._wrist_nudge_pick_xy(action, t_cur, rebuilt)
                        _, pick_lift, transit_home = self._split_action_waypoints(rebuilt)
                        grip_res = self.arm.execute_waypoints(pick_lift, contact_cfg=action_contact)
                        held = True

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
                            "Grip check empty at LIFT_CLEAR (fill=%.2f, %s); aborting cup drop and returning home.",
                            fill_ratio,
                            grip_dbg,
                        )
                    else:
                        logger.warning(
                            "Post-lift torque check empty (%s); aborting cup drop and returning home.",
                            grip_dbg,
                        )
                    self.arm.move_home()
                    if prior_drops == 0 and speak_on_failure:
                        self._speak(
                            f"Sorry, I couldn't get a clean grip on that {action.item_type}."
                        )
                    return False, None

        cup_just_measured = False
        if self._pending_cup_measure is not None:
            cup_just_measured = self._finalize_pending_cup_measure()
            measured_action = self._apply_measured_cup(action)
            obs_box, obs_rim = self._active_obstacle_bowl
            t_measured = compute_action_targets(
                self.cfg,
                self.calibration,
                measured_action,
                mode=self.mode,
                obstacle_bowl_box=obs_box,
                obstacle_bowl_rim_height_mm=obs_rim,
                measured_cup_radius_m=self._measured_cup.radius_m if self._measured_cup is not None else None,
            )
            t_measured = replace(t_measured, pick_xyz=t_cur.pick_xyz)
            try:
                t_rebuilt, wps_rebuilt = self._resolve_action_plan(
                    measured_action,
                    t_measured,
                    ws,
                    parse_joint_limits(self.cfg.get("arm")),
                )
            except (CupFenceViolation, ValueError) as exc:
                logger.warning(
                    "Measured cup dimensions block/exceed safe drop for pick (%s); aborting cup drop and returning home.",
                    exc,
                )
                self.arm.move_home()
                if prior_drops == 0 and speak_on_failure:
                    self._speak(
                        f"Sorry, once I measured the cup, that {action.item_type} path was too close to the cup safety fence."
                    )
                return False, None
            _, _, rebuilt_transit = self._split_action_waypoints(wps_rebuilt)
            if rebuilt_transit:
                transit_home = rebuilt_transit
            t_cur = t_rebuilt

        exec_transit = (
            transit_home
            if return_home_on_drop
            else [w for w in transit_home if w.label != "RETURN_HOME" and not w.label.startswith("HOME_DETOUR")]
        )
        if not exec_transit:
            exec_transit = transit_home
        transit_start_pose = (
            check_pose
            if check_pose is not None
            else (lift_end_pose if cup_just_measured else None)
        )
        if transit_start_pose is not None:
            rerouted_transit = self._reroute_transit_from_pose(
                exec_transit,
                t_cur,
                transit_start_pose,
                strict=cup_just_measured,
            )
            if rerouted_transit is None:
                self.arm.move_home()
                if prior_drops == 0 and speak_on_failure:
                    self._speak(
                        f"Sorry, once I measured the cup, that {action.item_type} path was blocked by the cup safety fence."
                    )
                return False, None
            exec_transit = rerouted_transit

        final_pct = getattr(grip_res, "final_pct", None)
        if isinstance(final_pct, (int, float)):
            for wp in exec_transit:
                if wp.label.startswith(("TRANSIT_OVER_CUP", "DESCEND_TO_CUP", "CUP_DETOUR")):
                    wp.joints_deg["gripper"] = float(final_pct)
        self.arm.execute_waypoints(exec_transit, contact_cfg=action_contact)
        end_pose = None if return_home_on_drop else (dict(exec_transit[-1].joints_deg) if exec_transit else None)
        return True, end_pose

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
            f"at {bad_pts} ({last_reason}). Choose a DIFFERENT visible {target_item_type} well clear of the cup/handle "
            "and any bowl walls inside the colored reach zones (preferring closer inner -90 deg reach zone items over "
            "far outer -20 deg items); set feasible=false only if no clear alternative exists."
        )
        try:
            jpeg = self._encode_brain_jpeg(replan_img, "plan")
            alt_plan = self._call_plan_task(jpeg, alt_query)
        except Exception as exc:
            logger.warning("Alternate-pick replan failed (%s)", exc)
            return None
        if not isinstance(alt_plan, PlanResponse) or not alt_plan.feasible or not alt_plan.actions:
            return None
        obs_box, obs_rim = self._active_obstacle_bowl
        prioritized_alts = self._prioritize_topdown_actions(
            list(alt_plan.actions),
            self.cfg["workspace"],
            parse_joint_limits(self.cfg.get("arm")),
            obstacle_bowl_box=obs_box,
            obstacle_bowl_rim_height_mm=obs_rim,
        )
        for cand in prioritized_alts:
            if not any(math.hypot(cand.pick_point[0] - b[0], cand.pick_point[1] - b[1]) <= 22.0 for b in bad_pts):
                return cand
        return prioritized_alts[0]

    def _resolve_action_plan(
        self,
        action: PickDropAction,
        t: ResolvedActionTargets,
        ws: dict[str, Any],
        joint_limits: Any,
    ) -> tuple[ResolvedActionTargets, list[Waypoint]]:
        """Solve cup-safe / fence-safe waypoints for one resolved target."""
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
            item_type=action.item_type,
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
            is_bowl_pick=t.is_bowl_pick,
        )
        t_planned = replace(
            t,
            wrist_roll_deg=plan_res.wrist_roll_deg,
            pick_pitch_deg=plan_res.pick_pitch_deg,
            cup_pitch_deg=plan_res.cup_pitch_deg,
        )
        return t_planned, plan_res.waypoints

    def _prioritize_topdown_actions(
        self,
        actions: list[PickDropAction],
        ws: dict[str, Any],
        joint_limits: Any,
        *,
        obstacle_bowl_box: list[int] | None = None,
        obstacle_bowl_rim_height_mm: int | None = None,
    ) -> list[PickDropAction]:
        """Keep reachable -90 deg and -20 deg picks in Tier 0 ahead of steep bowl (Tier 1) and unreachable/too-wide (Tier 3) picks."""
        if len(actions) <= 1 or not bool((ws.get("pitched_reach") or {}).get("enabled", False)):
            return list(actions)

        measured_cup_r = self._measured_cup.radius_m if self._measured_cup is not None else None
        ranked: list[tuple[int, int, PickDropAction]] = []
        for idx, act in enumerate(actions):
            try:
                t = compute_action_targets(
                    self.cfg,
                    self.calibration,
                    act,
                    mode=self.mode,
                    obstacle_bowl_box=obstacle_bowl_box,
                    obstacle_bowl_rim_height_mm=obstacle_bowl_rim_height_mm,
                    measured_cup_radius_m=measured_cup_r,
                )
            except Exception:
                ranked.append((3, idx, act))
                continue

            if t.too_wide:
                tier = 3
            elif t.pick_pitch_deg <= -89.9:
                can_90 = (
                    _try_solve_ik_within_limits(
                        self.kinematics,
                        t.pick_xyz,
                        t.close_pct,
                        t.wrist_roll_deg,
                        -90.0,
                        joint_limits,
                    )
                    is not None
                )
                tier = 0 if can_90 else 3
            elif t.pick_pitch_deg <= -50.0:
                tier = 1
            else:
                tier = 0
            ranked.append((tier, idx, act))

        ranked.sort(key=lambda item: (item[0], item[1]))
        ordered = [item[2] for item in ranked]
        if [item[1] for item in ranked] != list(range(len(actions))):
            logger.info(
                "Prioritized reachable Tier-0 (-90/-20deg) pick candidate(s) ahead of lower-tier fallback(s) (%d actions).",
                len(ordered),
            )
        return ordered

    def _prioritize_plan_topdown(self, plan: PlanResponse) -> PlanResponse:
        """Stably demote lower-tier candidates while keeping reachable `-90 deg` and `-20 deg` picks in Tier 0."""
        if len(plan.actions) <= 1:
            return plan
        obs_box, obs_rim = self._extract_plan_obstacle_bowl(plan)
        prioritized = self._prioritize_topdown_actions(
            list(plan.actions),
            self.cfg["workspace"],
            parse_joint_limits(self.cfg.get("arm")),
            obstacle_bowl_box=obs_box,
            obstacle_bowl_rim_height_mm=obs_rim,
        )
        return plan if prioritized == list(plan.actions) else plan.model_copy(update={"actions": prioritized})

    def _resolve_backup_candidate(
        self,
        action: PickDropAction,
        ws: dict[str, Any],
        joint_limits: Any,
        *,
        obstacle_bowl_box: list[int] | None = None,
        obstacle_bowl_rim_height_mm: int | None = None,
    ) -> tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]] | None:
        """Lazily resolve a backup candidate's IK and fences without extra Gemini alternate replans."""
        action = self._apply_measured_cup(action)
        t = compute_action_targets(
            self.cfg,
            self.calibration,
            action,
            mode=self.mode,
            obstacle_bowl_box=obstacle_bowl_box,
            obstacle_bowl_rim_height_mm=obstacle_bowl_rim_height_mm,
            measured_cup_radius_m=self._measured_cup.radius_m if self._measured_cup is not None else None,
        )
        if t.too_wide:
            logger.debug("Lazy backup candidate skipped (too wide): %s", action.pick_point)
            return None
        try:
            t_planned, waypoints = self._resolve_action_plan(action, t, ws, joint_limits)
            return action, t_planned, waypoints
        except (CupFenceViolation, ValueError) as exc:
            logger.debug("Lazy backup candidate %s skipped (%s).", action.pick_point, exc)
            return None

    def _recapture_plan_from_overhead(
        self,
        item_type: str,
        *,
        remaining_count: int,
        backup_extra: int,
        ws: dict[str, Any],
        joint_limits: Any,
    ) -> tuple[list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]], list[PickDropAction]] | None:
        """Capture a fresh overhead frame after consecutive misses and return `(primaries, lazy_backups)`."""
        if self.brain is None:
            return None
        try:
            frame = self.cameras.capture_overhead()
            self._assert_frame_uncovered(frame, "overhead")
            if item_type == "marshmallow":
                ask_total = remaining_count + backup_extra
                query = (
                    f"put {remaining_count} marshmallows in the cup "
                    f"(Also include up to {backup_extra} extra distinct backup marshmallow actions if visible "
                    f"— up to {ask_total} total ordered best-first — so the robot can skip straight to a "
                    f"backup if a pick misses; it will stop after delivering {remaining_count}.)"
                )
            else:
                query = f"put the {item_type} in the cup"
            jpeg = self._encode_brain_jpeg(frame, "plan")
            new_plan = self._call_plan_task(jpeg, query)
        except _LensCoverBlockedError:
            raise
        except Exception as exc:
            logger.warning("Fresh overhead recapture planning failed (%s)", exc)
            return None
        if not isinstance(new_plan, PlanResponse) or not new_plan.feasible or not new_plan.actions:
            if isinstance(new_plan, PlanResponse):
                self._save_infeasible_plan_debug(frame, new_plan, "replan_remaining")
            return None

        self._maybe_measure_cup_and_bowl(new_plan, frame)
        obs_box, obs_rim = self._extract_plan_obstacle_bowl(new_plan)
        self._active_obstacle_bowl = (obs_box, obs_rim)
        measured_new_actions = [
            self._apply_measured_cup(self._apply_measured_bowl(raw_act, override_item_center=False))
            for raw_act in new_plan.actions
        ]
        prioritized_new_actions = self._prioritize_topdown_actions(
            measured_new_actions,
            ws,
            joint_limits,
            obstacle_bowl_box=obs_box,
            obstacle_bowl_rim_height_mm=obs_rim,
        )
        primaries: list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]] = []
        backups: list[PickDropAction] = []
        for act in prioritized_new_actions:
            if len(primaries) < remaining_count:
                res = self._resolve_backup_candidate(
                    act,
                    ws,
                    joint_limits,
                    obstacle_bowl_box=obs_box,
                    obstacle_bowl_rim_height_mm=obs_rim,
                )
                if res is not None:
                    primaries.append(res)
            elif len(backups) < backup_extra and act.item_type == "marshmallow":
                backups.append(act)
        if not primaries:
            return None
        return primaries, backups

    def _execute_plan(
        self,
        plan: PlanResponse,
        frame: Any = None,
        request_text: str = "",
        *,
        target_marshmallow_drops: int | None = None,
        _reset_request_count: bool = True,
        _announce_cap: bool = True,
        _tell_joke: bool = True,
        _speak_on_zero_drop_failure: bool = True,
    ) -> bool:
        self._last_plan_attempts = 0
        if _reset_request_count:
            self.last_request_marshmallow_drops = 0
        ws = self.cfg["workspace"]
        max_m = max(1, int(ws.get("max_marshmallows_per_request", _MAX_MARSHMALLOWS_PER_RUN)))
        backup_extra = max(0, int(ws.get("marshmallow_backup_candidates", _MARSHMALLOW_BACKUP_COUNT)))
        max_consec_fails = max(1, int(ws.get("max_consecutive_fails", _MAX_CONSECUTIVE_PICK_FAILS)))
        max_fresh_recaptures = max(0, int(ws.get("max_reacquire_captures", 2)))

        joint_limits = parse_joint_limits(self.cfg.get("arm"))
        obs_bowl_box, obs_bowl_rim_mm = self._extract_plan_obstacle_bowl(plan)
        prioritized_raw = self._prioritize_topdown_actions(
            list(plan.actions),
            ws,
            joint_limits,
            obstacle_bowl_box=obs_bowl_box,
            obstacle_bowl_rim_height_mm=obs_bowl_rim_mm,
        )
        if prioritized_raw != list(plan.actions):
            plan = plan.model_copy(update={"actions": prioritized_raw})

        plan, plan_capped = _cap_plan_marshmallow_actions(
            plan,
            max_count=max_m,
            backup_extra=backup_extra,
            target_count=target_marshmallow_drops,
            explicit_many=_request_asks_for_many_marshmallows(request_text),
        )
        if plan_capped and _announce_cap:
            self._speak(_MAX_MARSHMALLOWS_REPLY)

        raw_m_count = sum(1 for a in plan.actions if a.item_type == "marshmallow")
        eff_target_m = (
            min(max_m, target_marshmallow_drops)
            if target_marshmallow_drops is not None
            else min(max_m, raw_m_count)
        )

        annotated = frame.copy() if frame is not None else None
        contact_cfg = ws.get("gripper_profiles", {}).get("contact_detection") or {}
        max_alt_picks = max(0, int((ws.get("cup_fencing") or {}).get("max_alternate_picks", 2)))
        rejected: list[tuple[PickDropAction, ResolvedActionTargets, str, str]] = []
        planned_trajectories: list[tuple[PickDropAction, ResolvedActionTargets, list[Waypoint]]] = []
        backup_actions: list[PickDropAction] = []
        planned_m_slots = 0
        last_speak_error = ""
        fresh_bowl_measured = self._maybe_measure_cup_and_bowl(
            plan,
            frame,
            return_home=False,
            defer_cup_result=True,
        )
        cur_pose: dict[str, float] | None = self._last_inspect_end_pose
        self._last_inspect_end_pose = None
        joke_thread: threading.Thread | None = None
        obs_bowl_box, obs_bowl_rim_mm = self._extract_plan_obstacle_bowl(plan)
        self._active_obstacle_bowl = (obs_bowl_box, obs_bowl_rim_mm)
        t_ik0 = time.monotonic()

        try:
            def _try_resolve_candidate(
                cand_action: PickDropAction,
                overlay_idx: int,
            ) -> tuple[bool, bool, str]:
                nonlocal last_speak_error, planned_m_slots
                t = compute_action_targets(
                    self.cfg,
                    self.calibration,
                    cand_action,
                    mode=self.mode,
                    obstacle_bowl_box=obs_bowl_box,
                    obstacle_bowl_rim_height_mm=obs_bowl_rim_mm,
                    measured_cup_radius_m=self._measured_cup.radius_m if self._measured_cup is not None else None,
                )
                if t.is_bowl_pick:
                    bowl_log = (
                        f" | bowl_rim={(t.bowl_rim_z_m or 0.0) * 1000.0:.0f}mm "
                        f"center_z={(t.item_center_z_m or 0.0) * 1000.0:.0f}mm "
                        f"bowl_r={(t.bowl_radius_m or 0.0) * 1000.0:.0f}mm"
                    )
                elif t.bowl_fence_xy is not None:
                    bowl_log = (
                        f" | obs_bowl_rim={(t.bowl_rim_z_m or 0.0) * 1000.0:.0f}mm "
                        f"bowl_r={(t.bowl_radius_m or 0.0) * 1000.0:.0f}mm"
                    )
                else:
                    bowl_log = ""
                logger.info(
                    "Action %d/%d [%s/%s]: pick_px=(%.0f,%.0f) gnd=(%.3f,%.3f) xyz=%s "
                    "w=%.0fmm h_est=%dmm roll=%.1fdeg grip=%.1f->%.1f%%%s | cup_px=(%.0f,%.0f) gnd=(%.3f,%.3f) xyz=%s cup_r=%.0fmm(fence=%.0fmm) cup_h=%smm drop_z=%.3f",
                    overlay_idx,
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
                plan_res_pair: tuple[ResolvedActionTargets, list[Waypoint]] | None = None
                if t.too_wide:
                    reject_tag = "WIDE"
                    reject_reason = f"wider than {t.open_jaw_limit_m * 1000.0:.0f}mm open gripper"
                    speak_msg = (
                        f"That item looks about {t.width_m * 1000.0:.0f} millimeters wide, "
                        f"which is wider than my {t.open_jaw_limit_m * 1000.0:.0f} millimeter open gripper!"
                    )
                else:
                    try:
                        plan_res_pair = self._resolve_action_plan(cand_action, t, ws, joint_limits)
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

                if plan_res_pair is None:
                    rejected.append((cand_action, t, reject_tag, reject_reason))
                    last_speak_error = speak_msg
                    return False, can_replan, reject_tag

                t_planned, wps_planned = plan_res_pair
                if annotated is not None:
                    annotate_action_overlay(
                        annotated,
                        overlay_idx,
                        cand_action,
                        t.width_m * 1000.0,
                        self.calibration.image_width,
                        self.calibration.image_height,
                        calibration=self.calibration,
                        targets=t,
                    )
                if t_planned.pick_pitch_deg > -89.9 or t_planned.cup_pitch_deg > -89.9:
                    logger.info(
                        "Auto-pitch reach active: pick_pitch=%.1fdeg, cup_pitch=%.1fdeg (wrist_roll=%.1fdeg)",
                        t_planned.pick_pitch_deg,
                        t_planned.cup_pitch_deg,
                        t_planned.wrist_roll_deg,
                    )
                planned_trajectories.append((cand_action, t_planned, wps_planned))
                if cand_action.item_type == "marshmallow":
                    planned_m_slots += 1
                return True, can_replan, ""

            # Phase A: Exhaust all candidates already in plan.actions locally before calling Gemini for alternates
            any_can_replan = False
            replan_item_type = "marshmallow"
            last_reject_tag = "FENCE"
            measured_candidates = self._prioritize_topdown_actions(
                [
                    self._apply_measured_cup(
                        self._apply_measured_bowl(initial_action, override_item_center=fresh_bowl_measured)
                    )
                    for initial_action in plan.actions
                ],
                ws,
                joint_limits,
                obstacle_bowl_box=obs_bowl_box,
                obstacle_bowl_rim_height_mm=obs_bowl_rim_mm,
            )
            for idx, measured_act in enumerate(measured_candidates, start=1):
                if measured_act.item_type == "marshmallow" and planned_m_slots >= eff_target_m:
                    if len(backup_actions) < backup_extra:
                        backup_actions.append(measured_act)
                    continue
                if any(
                    math.hypot(measured_act.pick_point[0] - ra.pick_point[0], measured_act.pick_point[1] - ra.pick_point[1])
                    <= 22.0
                    for ra, _, _, _ in rejected
                ):
                    logger.warning("Plan candidate repeated already-rejected point %s.", measured_act.pick_point)
                    continue

                resolved, can_replan, reject_tag = _try_resolve_candidate(measured_act, idx)
                if not resolved:
                    if can_replan and not any_can_replan:
                        replan_item_type = measured_act.item_type
                    any_can_replan = any_can_replan or can_replan
                    if reject_tag:
                        last_reject_tag = reject_tag

            # Phase B: Ask Gemini for alternate picks only when local candidates could not fill the request
            alt_calls = 0
            while (
                ((not planned_trajectories) or (eff_target_m > 0 and planned_m_slots < eff_target_m))
                and alt_calls < max_alt_picks
                and any_can_replan
                and frame is not None
                and self.brain is not None
            ):
                alt_calls += 1
                logger.info(
                    "Searching for an alternate valid pick after %s block (%d/%d)...",
                    last_reject_tag,
                    alt_calls,
                    max_alt_picks,
                )
                alt_cand = self._request_alternate_pick(
                    frame, request_text, replan_item_type, rejected
                )
                if alt_cand is None:
                    break
                alt_act = self._apply_measured_cup(
                    self._apply_measured_bowl(alt_cand, override_item_center=fresh_bowl_measured)
                )
                if any(
                    math.hypot(alt_act.pick_point[0] - ra.pick_point[0], alt_act.pick_point[1] - ra.pick_point[1])
                    <= 22.0
                    for ra, _, _, _ in rejected
                ):
                    logger.warning("Alternate pick repeated already-rejected point %s.", alt_act.pick_point)
                    break
                _, _, reject_tag = _try_resolve_candidate(alt_act, len(planned_trajectories) + 1)
                if reject_tag:
                    last_reject_tag = reject_tag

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
                if (
                    _is_marshmallow_request(request_text, plan.actions)
                    and "cup looks slightly out of reach" not in (last_speak_error or "").lower()
                ):
                    if any(r_tag == "REACH" for _, _, r_tag, _ in rejected):
                        self._speak(_MARSHMALLOW_OUT_OF_REACH_REPLY)
                    else:
                        self._speak(_NO_VALID_MARSHMALLOW_PICK_REPLY)
                else:
                    self._speak(
                        last_speak_error
                        or "Pardon me, either the cup or that item is slightly beyond my arm's reach. Could you nudge it a touch closer?"
                    )
                return False

            if self._active_timing is not None and not self._active_timing.emitted:
                self._active_timing.ik_s += time.monotonic() - t_ik0

            if _tell_joke and self.gatekeeper is not None and planned_trajectories:
                gk = self.gatekeeper
                first_type = planned_trajectories[0][0].item_type
                item_query = request_text or first_type

                def _tell_item_joke() -> None:
                    joke = gk.generate_item_joke(item_query, item_type=first_type)
                    pending = self._pending_cup_measure
                    if pending is not None and pending.speak_thread is not None:
                        pending.speak_thread.join(timeout=15.0)
                    print(f"[ROBOT] {joke}")
                    gk.speak(joke)

                joke_thread = threading.Thread(
                    target=_tell_item_joke,
                    daemon=True,
                    name="ItemJoke",
                )
                joke_thread.start()

            prior_req_drops = 0 if _reset_request_count else self.last_request_marshmallow_drops
            m_dropped = 0
            non_m_dropped = 0
            consec_fails = 0
            fresh_recaptures = 0
            had_blocking_failure = False
            total_initial_primary = len(planned_trajectories)
            primary_queue = list(planned_trajectories)
            backup_queue = list(backup_actions)

            while primary_queue or (m_dropped < eff_target_m and backup_queue):
                cup_was_pending = self._pending_cup_measure is not None
                if (
                    cup_was_pending
                    and self._pending_cup_measure is not None
                    and self._pending_cup_measure.future.done()
                ):
                    self._finalize_pending_cup_measure()
                    if primary_queue:
                        primary_queue = self._refresh_primary_queue_for_measured_cup(
                            primary_queue, ws, joint_limits
                        )
                        if not primary_queue:
                            continue
                    cup_was_pending = False
                if primary_queue:
                    action, t, waypoints = primary_queue.pop(0)
                else:
                    cand_bak = backup_queue.pop(0)
                    resolved_bak = self._resolve_backup_candidate(
                        cand_bak,
                        ws,
                        joint_limits,
                        obstacle_bowl_box=self._active_obstacle_bowl[0],
                        obstacle_bowl_rim_height_mm=self._active_obstacle_bowl[1],
                    )
                    if resolved_bak is None:
                        consec_fails += 1
                        if consec_fails >= max_consec_fails:
                            if cur_pose is not None:
                                self.arm.move_home()
                                cur_pose = None
                            if fresh_recaptures < max_fresh_recaptures and self.brain is not None:
                                fresh_recaptures += 1
                                consec_fails = 0
                                rem_m = max(1, eff_target_m - m_dropped)
                                self._speak(_RETRY_PLAN_REPLY)
                                refreshed = self._recapture_plan_from_overhead(
                                    cand_bak.item_type,
                                    remaining_count=rem_m,
                                    backup_extra=backup_extra,
                                    ws=ws,
                                    joint_limits=joint_limits,
                                )
                                if refreshed is not None:
                                    primary_queue, backup_queue = refreshed
                                    continue
                            if (m_dropped + non_m_dropped) == 0:
                                had_blocking_failure = True
                            break
                        continue
                    action, t, waypoints = resolved_bak

                has_more_cands = bool(primary_queue) or (
                    action.item_type == "marshmallow" and m_dropped < eff_target_m and bool(backup_queue)
                )
                if action.item_type == "marshmallow":
                    has_more_for_m = bool(primary_queue) or ((m_dropped + 1) < eff_target_m and bool(backup_queue))
                    need_more_after_success = has_more_for_m and (
                        (m_dropped + 1) < eff_target_m or any(a.item_type != "marshmallow" for a, _, _ in primary_queue)
                    )
                else:
                    need_more_after_success = bool(primary_queue) or (
                        m_dropped < eff_target_m and bool(backup_queue)
                    )
                prior_total_drops = prior_req_drops + m_dropped + non_m_dropped

                self._last_plan_attempts += 1
                if self.web_monitor is not None:
                    self._publish_live_plan_overlay(
                        action,
                        t,
                        waypoints,
                        queued_actions=[a for a, _, _ in primary_queue] + list(backup_queue),
                        rejected=[(ra, rtag) for ra, _, rtag, _ in rejected],
                    )
                ok, end_pose = self._execute_action_with_wrist(
                    action,
                    t,
                    waypoints,
                    contact_cfg=contact_cfg,
                    request_text=request_text,
                    return_home_on_drop=not need_more_after_success,
                    skip_empty_retry=(
                        has_more_cands
                        or (consec_fails + 1 >= max_consec_fails)
                    ),
                    prior_drops=prior_total_drops,
                    start_pose_deg=cur_pose,
                    speak_on_failure=_speak_on_zero_drop_failure,
                )
                cur_pose = end_pose
                if cup_was_pending and self._pending_cup_measure is None and primary_queue:
                    primary_queue = self._refresh_primary_queue_for_measured_cup(
                        primary_queue, ws, joint_limits
                    )
                if ok:
                    consec_fails = 0
                    if action.item_type == "marshmallow":
                        m_dropped += 1
                    else:
                        non_m_dropped += 1
                    self._record_drop(action)
                    if action.item_type == "marshmallow" and m_dropped >= eff_target_m:
                        primary_queue = [it for it in primary_queue if it[0].item_type != "marshmallow"]
                        backup_queue.clear()
                    continue

                consec_fails += 1
                if consec_fails >= max_consec_fails:
                    if cur_pose is not None:
                        self.arm.move_home()
                        cur_pose = None
                    if fresh_recaptures < max_fresh_recaptures and self.brain is not None:
                        fresh_recaptures += 1
                        consec_fails = 0
                        rem_m = max(1, eff_target_m - m_dropped) if action.item_type == "marshmallow" else 1
                        logger.warning(
                            "%d consecutive pick misses; captured fresh overhead frame (%d/%d) for %d remaining item(s).",
                            max_consec_fails,
                            fresh_recaptures,
                            max_fresh_recaptures,
                            rem_m,
                        )
                        self._speak(_RETRY_PLAN_REPLY)
                        refreshed = self._recapture_plan_from_overhead(
                            action.item_type,
                            remaining_count=rem_m,
                            backup_extra=backup_extra,
                            ws=ws,
                            joint_limits=joint_limits,
                        )
                        if refreshed is not None:
                            primary_queue, backup_queue = refreshed
                            continue
                    if prior_total_drops == 0:
                        had_blocking_failure = True
                        if _speak_on_zero_drop_failure:
                            self._speak(f"Sorry, I couldn't get a clean grip on that {action.item_type}.")
                    break

                if has_more_cands:
                    continue

                if prior_total_drops == 0:
                    had_blocking_failure = True
                break
        finally:
            if self.web_monitor is not None:
                self.web_monitor.mark_plan_idle()
            self._finalize_pending_cup_measure()
            if cur_pose is not None:
                self.arm.move_home()
            if joke_thread is not None:
                joke_thread.join(timeout=20.0)
        return (not had_blocking_failure) and ((prior_req_drops + m_dropped + non_m_dropped) > 0 or total_initial_primary == 0)

    def _encode_brain_jpeg(self, frame: Any, kind: Literal["plan", "verify"]) -> bytes:
        brain_cfg = self.cfg.get("brain", {})
        if kind == "verify":
            q = int(brain_cfg.get("verify_jpeg_quality", 72))
            w = brain_cfg.get("verify_image_max_width", 640)
        else:
            q = int(brain_cfg.get("plan_jpeg_quality", 78))
            w = brain_cfg.get("plan_image_max_width", 800)
        return self.cameras.encode_jpeg(frame, quality=q, max_width=int(w) if w else None)

    def _save_infeasible_plan_debug(self, frame: Any, plan: PlanResponse, context: str) -> None:
        """Save the exact overhead frame to last_plan_debug.png when Gemini returns no usable actions."""
        if frame is None or not hasattr(frame, "copy") or getattr(frame, "size", 0) == 0:
            return
        vis = frame.copy()
        gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY) if getattr(vis, "ndim", 0) == 3 else vis
        mean_arr, std_arr = cv2.meanStdDev(gray)
        mean_luma = float(mean_arr[0][0])
        std_luma = float(std_arr[0][0])
        reply_snippet = (plan.spoken_reply or "").strip().replace("\n", " ")[:90]
        logger.warning(
            "Infeasible/empty Gemini plan (%s): feasible=%s actions=%d luma=(mean=%.1f, std=%.1f) reply=%r",
            context,
            plan.feasible,
            len(plan.actions),
            mean_luma,
            std_luma,
            plan.spoken_reply,
        )
        w = vis.shape[1] if len(vis.shape) >= 2 else 640
        cv2.rectangle(vis, (0, 0), (w, 56), (16, 16, 16), -1)
        cv2.putText(
            vis,
            f"NO PLAN ({context}): {reply_snippet}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            vis,
            f"luma mean={mean_luma:.1f} std={std_luma:.1f} feasible={plan.feasible} actions={len(plan.actions)}",
            (10, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
        )
        save_debug_overlay(vis)

    def handle_request(self, request_text: str, pre_speak: str = "") -> bool:
        """Run one complete on-demand plan -> execute -> verify cycle for a request."""
        try:
            return self._handle_request_inner(request_text, pre_speak=pre_speak)
        finally:
            self._join_pre_speak_thread()
            self._active_timing = None
            if hasattr(self.arm, "relax_at_home"):
                self.arm.relax_at_home()

    def _capture_overhead_and_plan(self, plan_req: str) -> tuple[Any, PlanResponse]:
        """Capture and validate one overhead frame, encode it, and request a task plan."""
        t_cap0 = time.monotonic()
        frame = self.cameras.capture_overhead()
        self._assert_frame_uncovered(frame, "overhead")
        overhead_jpeg = self._encode_brain_jpeg(frame, "plan")
        t_cap1 = time.monotonic()
        plan = self._call_plan_task(overhead_jpeg, plan_req)
        t_plan1 = time.monotonic()
        if self._active_timing is not None:
            self._active_timing.capture_s += t_cap1 - t_cap0
            self._active_timing.plan_s += t_plan1 - t_cap1
        return frame, plan

    def _handle_request_inner(self, request_text: str, pre_speak: str = "") -> bool:
        try:
            return self._handle_request_flow(request_text, pre_speak=pre_speak)
        except _LensCoverBlockedError as exc:
            self._speak(str(exc))
            return False

    def _handle_request_flow(self, request_text: str, pre_speak: str = "") -> bool:
        self._active_timing = _RequestTiming(t_start=time.monotonic())
        self.last_request_marshmallow_drops = 0
        ws = self.cfg.get("workspace") or {}
        max_m = max(1, int(ws.get("max_marshmallows_per_request", _MAX_MARSHMALLOWS_PER_RUN)))
        backup_extra = max(0, int(ws.get("marshmallow_backup_candidates", _MARSHMALLOW_BACKUP_COUNT)))
        clean_req, plan_req, target_m_drops, req_capped = _prepare_marshmallow_request(
            request_text, max_count=max_m, backup_extra=backup_extra
        )
        announced_cap = False
        effective_pre_speak = pre_speak
        if req_capped:
            effective_pre_speak = _MAX_MARSHMALLOWS_REPLY
            announced_cap = True
            logger.info("Request capped at %d marshmallows: '%s' -> '%s'", max_m, request_text, clean_req)

        pre_thread: threading.Thread | None = None
        joke_told_early = False
        if effective_pre_speak and self.gatekeeper is not None:
            gk = self.gatekeeper
            inferred_type = (
                "marshmallow"
                if _is_marshmallow_request(clean_req)
                else ("sugar_cube" if "sugar" in clean_req.lower() else "rigid_object")
            )
            joke_query = clean_req or inferred_type

            def _speak_ack_and_joke() -> None:
                joke_box: list[str] = []

                def _gen_joke() -> None:
                    try:
                        joke_box.append(gk.generate_item_joke(joke_query, item_type=inferred_type))
                    except Exception as exc:
                        logger.debug("Item joke generation failed (%s)", exc)

                joke_gen_thread = threading.Thread(target=_gen_joke, daemon=True, name="ItemJokeGen")
                joke_gen_thread.start()
                print(f"[ROBOT] {effective_pre_speak}")
                gk.speak(effective_pre_speak)
                joke_gen_thread.join(timeout=10.0)
                joke = joke_box[0].strip() if joke_box else ""
                if joke:
                    print(f"[ROBOT] {joke}")
                    gk.speak(joke)

            # Speak confirmation + item joke concurrently while capturing overhead frame and planning
            with self.gatekeeper.suppress_listening():
                pre_thread = threading.Thread(target=_speak_ack_and_joke, daemon=True, name="PreSpeakAck")
                self._pre_speak_thread = pre_thread
                joke_told_early = True
                pre_thread.start()
                try:
                    frame, plan = self._capture_overhead_and_plan(plan_req)
                except _LensCoverBlockedError:
                    self._join_pre_speak_thread()
                    raise
                except Exception as exc:
                    self._join_pre_speak_thread()
                    logger.warning("Failed to capture or plan request '%s': %s", plan_req, exc)
                    self._speak("Beg pardon, I had trouble checking the tabletop camera just now.")
                    return False
        else:
            if effective_pre_speak:
                self._speak(effective_pre_speak)
            try:
                frame, plan = self._capture_overhead_and_plan(plan_req)
            except _LensCoverBlockedError:
                raise
            except Exception as exc:
                logger.warning("Failed to capture or plan request '%s': %s", plan_req, exc)
                self._speak("Beg pardon, I had trouble checking the tabletop camera just now.")
                return False

        if not plan.feasible or not plan.actions:
            self._save_infeasible_plan_debug(frame, plan, "initial_plan")
            if _is_marshmallow_request(clean_req, plan.actions) and not _is_cup_missing_reply(plan.spoken_reply):
                self._speak(_NO_VALID_MARSHMALLOW_PICK_REPLY)
            else:
                self._speak(
                    plan.spoken_reply
                    or "Beg pardon, I cannot see both that item and a cup on the mat right now."
                )
            return False

        plan, plan_capped = _cap_plan_marshmallow_actions(
            self._prioritize_plan_topdown(plan),
            max_count=max_m,
            backup_extra=backup_extra,
            target_count=target_m_drops,
            explicit_many=_request_asks_for_many_marshmallows(clean_req),
        )
        if plan_capped and not announced_cap:
            self._speak(_MAX_MARSHMALLOWS_REPLY)
            announced_cap = True

        max_retries = int(self.cfg["brain"].get("max_retries", 1))
        iter_target_m = target_m_drops
        for attempt in range(max_retries + 1):
            is_final_attempt = attempt >= max_retries
            if self.gatekeeper is not None:
                with self.gatekeeper.suppress_listening():
                    executed = self._execute_plan(
                        plan,
                        frame=frame,
                        request_text=clean_req,
                        target_marshmallow_drops=iter_target_m,
                        _reset_request_count=False,
                        _announce_cap=not announced_cap,
                        _tell_joke=(not joke_told_early) and (attempt == 0),
                        _speak_on_zero_drop_failure=is_final_attempt,
                    )
            else:
                executed = self._execute_plan(
                    plan,
                    frame=frame,
                    request_text=clean_req,
                    target_marshmallow_drops=iter_target_m,
                    _reset_request_count=False,
                    _announce_cap=not announced_cap,
                    _tell_joke=(not joke_told_early) and (attempt == 0),
                    _speak_on_zero_drop_failure=is_final_attempt,
                )

            has_marshmallow_actions = any(a.item_type == "marshmallow" for a in plan.actions)
            shortfall_m = (
                max(0, target_m_drops - self.last_request_marshmallow_drops)
                if target_m_drops is not None
                else (
                    1
                    if (not executed and self._last_plan_attempts > 0 and has_marshmallow_actions)
                    else 0
                )
            )
            if shortfall_m > 0 and attempt < max_retries and (executed or self._last_plan_attempts > 0):
                self._speak(_RETRY_PLAN_REPLY)
                logger.warning(
                    "Plan finished short of requested marshmallows (%d/%s drops); asking Gemini for %d remaining.",
                    self.last_request_marshmallow_drops,
                    target_m_drops if target_m_drops is not None else "requested",
                    shortfall_m,
                )
                replan_spoken_error = ""
                replan_success = False
                try:
                    frame = self.cameras.capture_overhead()
                    self._assert_frame_uncovered(frame, "overhead")
                    noun = "marshmallow" if shortfall_m == 1 else "marshmallows"
                    _, retry_plan_req, _, _ = _prepare_marshmallow_request(
                        f"put {shortfall_m} {noun} in the cup",
                        max_count=max_m,
                        backup_extra=backup_extra,
                    )
                    replan = self._call_plan_task(
                        self._encode_brain_jpeg(frame, "plan"), retry_plan_req
                    )
                    if isinstance(replan, PlanResponse) and replan.feasible and replan.actions:
                        plan, _ = _cap_plan_marshmallow_actions(
                            self._prioritize_plan_topdown(replan),
                            max_count=max_m,
                            backup_extra=backup_extra,
                            target_count=shortfall_m,
                            explicit_many=False,
                        )
                        iter_target_m = shortfall_m
                        replan_success = True
                    elif isinstance(replan, PlanResponse):
                        self._save_infeasible_plan_debug(frame, replan, "shortfall_replan")
                        if replan.spoken_reply:
                            replan_spoken_error = replan.spoken_reply
                except _LensCoverBlockedError:
                    raise
                except Exception as exc:
                    logger.warning("Shortfall replan attempt failed (%s)", exc)
                if replan_success:
                    continue
                if not executed and self.last_request_marshmallow_drops == 0:
                    if replan_spoken_error:
                        if _is_marshmallow_request(clean_req, plan.actions) and not _is_cup_missing_reply(
                            replan_spoken_error
                        ):
                            self._speak(_NO_VALID_MARSHMALLOW_PICK_REPLY)
                        else:
                            self._speak(replan_spoken_error)
                    else:
                        self._speak("Sorry, I couldn't get a clean grip on that marshmallow.")
                    return False

            if not executed:
                if self.last_request_marshmallow_drops > 0:
                    self._speak(_COMPLETION_REPLY)
                return False

            if not self.verify_drops:
                self._speak(_COMPLETION_REPLY)
                return True

            try:
                verify_frame = self.cameras.capture_overhead()
                self._assert_frame_uncovered(verify_frame, "overhead")
                verify = self.brain.verify_drop(self._encode_brain_jpeg(verify_frame, "verify"), clean_req)
            except _LensCoverBlockedError:
                raise
            except Exception as exc:
                logger.warning("Verification check failed: %s", exc)
                self._speak(_COMPLETION_REPLY)
                return True

            if verify.success:
                self._speak(_COMPLETION_REPLY)
                return True

            logger.warning("Verification failed (attempt %d): %s", attempt + 1, verify.reason)
            if attempt < max_retries:
                try:
                    replan = self.brain.plan_task(
                        self._encode_brain_jpeg(verify_frame, "plan"), plan_req, mode=self.mode
                    )
                    if replan.feasible and replan.actions:
                        plan, replan_capped = _cap_plan_marshmallow_actions(
                            self._prioritize_plan_topdown(replan),
                            max_count=max_m,
                            backup_extra=backup_extra,
                            target_count=target_m_drops,
                            explicit_many=_request_asks_for_many_marshmallows(clean_req),
                        )
                        if replan_capped and not announced_cap:
                            self._speak(_MAX_MARSHMALLOWS_REPLY)
                            announced_cap = True
                        continue
                except Exception as exc:
                    logger.warning("Replan attempt failed: %s", exc)
            self._speak(verify.spoken_reply or "Sorry, I had trouble dropping that into the cup.")
            return False

        return False


def run_cli(orchestrator: DrinkAssistantOrchestrator) -> None:
    """Interactive text CLI loop for tabletop pick-and-place requests."""
    print("SO-101 Marshmallow Butler CLI ready. Type a request or 'quit'.")
    web_monitor = orchestrator.web_monitor
    while True:
        try:
            text = input("\nRequest> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        low = text.lower()
        if not text or low in {"q", "quit", "exit"}:
            break
        if web_monitor is not None and not web_monitor.try_begin_command(text):
            print("[BUSY] A web monitor command is currently running; please wait.")
            continue
        try:
            orchestrator.record_heard(text)
            orchestrator.handle_request(text)
        finally:
            if web_monitor is not None:
                web_monitor.end_command()


def handle_voice_transcript(
    orchestrator: DrinkAssistantOrchestrator,
    gatekeeper: VoiceGatekeeper,
    transcript: str,
    *,
    ignore_mute: bool = False,
) -> bool:
    """Evaluate one transcript with local Gemma and dispatch if actionable. Returns True if handled."""
    text = transcript.strip()
    if not text or (not ignore_mute and gatekeeper.is_muted):
        return False

    logger.info("Heard transcript: %s", text)
    orchestrator.record_heard(text)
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

    req = decision.request_text or text
    _, _, raw_tgt, raw_cap = _prepare_marshmallow_request(text)
    _, _, req_tgt, req_cap = _prepare_marshmallow_request(req)
    if (raw_cap and not req_cap) or (raw_tgt is not None and req_tgt != raw_tgt):
        req = text

    orchestrator.handle_request(req, pre_speak=decision.reply)
    return True


def run_voice_loop(
    orchestrator: DrinkAssistantOrchestrator,
    gatekeeper: VoiceGatekeeper,
    use_stdin: bool = False,
) -> None:
    """Listen via live Whisper ASR (or stdin), gate with local Gemma, and dispatch."""
    voice_cfg = orchestrator.cfg["voice"]
    ws_cfg = orchestrator.cfg.get("workspace") or {}
    asr: WhisperASRClient | None = None
    asr_queue: queue.Queue[str] | None = None
    asr_thread: threading.Thread | None = None
    stop_event = threading.Event()

    with gatekeeper.suppress_listening():
        if not use_stdin:
            asr = WhisperASRClient(voice_cfg)
            asr_queue, asr_thread, stop_event = asr.start_background(
                lambda: gatekeeper.is_muted,
                stop_event=stop_event,
            )
        gatekeeper.warmup_tts()
        gatekeeper.warmup_llm()
        if bool(ws_cfg.get("startup_premeasure", False)):
            try:
                orchestrator.premeasure_scene(announce=False)
            except Exception as exc:
                logger.warning("Startup scene pre-measure failed (%s); continuing.", exc)
        ready_greeting = "At your service. Mr. S More here, ready to help."
        print(f"[ROBOT] {ready_greeting}")
        gatekeeper.speak(ready_greeting)

    web_monitor = orchestrator.web_monitor
    if use_stdin:
        print("Voice gatekeeper active (stdin mode). Waiting for transcripts...")
        while True:
            try:
                transcript = input().strip()
            except (EOFError, KeyboardInterrupt):
                break
            if web_monitor is not None:
                while not web_monitor.try_begin_command(transcript):
                    time.sleep(0.1)
            try:
                handle_voice_transcript(orchestrator, gatekeeper, transcript)
            finally:
                if web_monitor is not None:
                    web_monitor.end_command()
        return

    print(
        f"Voice gatekeeper active (mic={voice_cfg.get('capture_device', 'default')}, "
        f"speaker={voice_cfg.get('playback_device', 'default')}). Listening..."
    )
    assert asr_queue is not None
    try:
        while not stop_event.is_set():
            try:
                transcript = asr_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if web_monitor is not None and not web_monitor.try_begin_command(transcript):
                logger.debug("Skipping mic transcript while busy with web command: %s", transcript)
                continue
            try:
                handle_voice_transcript(orchestrator, gatekeeper, transcript)
            finally:
                if web_monitor is not None:
                    web_monitor.end_command()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if asr_thread is not None:
            asr_thread.join(timeout=3.0)


def check_startup_lens_covers(
    cfg: dict[str, Any],
    cameras: DualCameraRig,
    gatekeeper: VoiceGatekeeper | None = None,
    *,
    sleep_fn: Any = time.sleep,
    on_overhead_clear: Any = None,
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
            last_overhead_frame: Any = None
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
                if cam_name == "overhead":
                    last_overhead_frame = frame
                res = detect_lens_cover(frame, cam_name, cover_cfg)
                if res.covered:
                    covered.append(res)

            if not covered:
                if warned:
                    clear_msg = "Thank you, all camera lenses are clear."
                    print(f"[ROBOT] {clear_msg}")
                    if gatekeeper is not None:
                        gatekeeper.speak(clear_msg)
                if last_overhead_frame is not None and on_overhead_clear is not None:
                    on_overhead_clear(last_overhead_frame)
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
        choices=["and", "or", "wrist_only", "none"],
        default=None,
        help="Override hold verification logic when wrist camera is enabled ('wrist_only', 'and', 'or', or 'none').",
    )
    parser.add_argument(
        "--skip-camera-check",
        action="store_true",
        help="Skip startup and per-pick camera lens-cover checks.",
    )
    parser.add_argument(
        "--no-premeasure",
        action="store_true",
        help="Skip startup silent cup/bowl pre-measurement in voice mode.",
    )
    parser.add_argument(
        "--no-web-monitor",
        action="store_true",
        help="Disable the background webcam/debug HTTP monitor.",
    )
    parser.add_argument(
        "--web-monitor-port",
        type=int,
        default=None,
        help="Override HTTP port for the webcam/debug web monitor.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cfg = load_hardware_config(args.config)
    if args.skip_camera_check:
        cfg.setdefault("cameras", {}).setdefault("lens_cover_check", {})["enabled"] = False
    if args.no_premeasure:
        cfg.setdefault("workspace", {})["startup_premeasure"] = False
    if args.no_wrist_servo:
        cfg.setdefault("workspace", {}).setdefault("wrist_servo", {})["enabled"] = False
    if args.no_web_monitor:
        cfg.setdefault("web_monitor", {})["enabled"] = False
    if args.web_monitor_port is not None:
        cfg.setdefault("web_monitor", {})["port"] = args.web_monitor_port
    if args.grip_check_logic is not None:
        scfg_cli = cfg.setdefault("workspace", {}).setdefault("wrist_servo", {})
        scfg_cli["grip_check_logic"] = args.grip_check_logic
        scfg_cli["non_marshmallow_grip_check_logic"] = args.grip_check_logic
    calibration = MatCalibration.load(args.calibration)
    brain_cfg = cfg["brain"]
    brain = GeminiHydrogenBrain(
        model=brain_cfg["model"],
        thinking_level=brain_cfg["thinking_level"],
        verify_thinking_level=brain_cfg.get("verify_thinking_level", "low"),
        media_resolution=brain_cfg.get("media_resolution", "medium"),
        verify_media_resolution=brain_cfg.get("verify_media_resolution", "low"),
    )
    gatekeeper = VoiceGatekeeper(cfg["voice"]) if args.mode == "voice" else None

    with DualCameraRig(cfg["cameras"]) as cameras:
        web_monitor: WebMonitorServer | None = None
        if not args.dry_run and bool((cfg.get("web_monitor") or {}).get("enabled", True)):
            web_monitor = WebMonitorServer(
                cameras,
                cfg.get("web_monitor"),
                wrist_cfg=(cfg.get("workspace") or {}).get("wrist_servo"),
            )
            if web_monitor.start() and gatekeeper is not None:
                gatekeeper.on_speak = web_monitor.record_say
        try:
            with SafeSO101Arm(cfg["arm"], dry_run=args.dry_run) as arm:
                arm.move_home()
                if not args.dry_run and not args.skip_camera_check:
                    def _refresh_startup_cal(overhead_frame: Any) -> None:
                        nonlocal calibration
                        new_cal, updated, note = refresh_calibration_from_frame(
                            overhead_frame, calibration, cfg.get("aruco")
                        )
                        if updated:
                            calibration = new_cal
                            logger.info("Startup overhead ArUco auto-calibration solved (%s).", note)
                        elif note not in ("no_aruco_cfg", "disabled", "invalid_frame", "frame_too_small"):
                            logger.info("Startup overhead ArUco calibration kept existing (%s).", note)

                    check_startup_lens_covers(
                        cfg,
                        cameras,
                        gatekeeper=gatekeeper,
                        on_overhead_clear=_refresh_startup_cal,
                    )
                arm.relax_at_home()
                orchestrator = DrinkAssistantOrchestrator(
                    cfg=cfg,
                    calibration=calibration,
                    brain=brain,
                    cameras=cameras,
                    arm=arm,
                    gatekeeper=gatekeeper,
                    verify_drops=bool(brain_cfg.get("verify_drops", True)) and not args.no_verify,
                    web_monitor=web_monitor,
                )
                if web_monitor is not None:
                    if args.mode == "voice" and gatekeeper is not None:
                        def _run_web_voice_command(cmd_text: str) -> None:
                            with gatekeeper.suppress_listening():
                                handle_voice_transcript(orchestrator, gatekeeper, cmd_text, ignore_mute=True)

                        web_monitor.configure_controls(
                            on_command=_run_web_voice_command,
                            get_mic_muted=lambda: gatekeeper.manual_muted,
                            set_mic_muted=gatekeeper.set_manual_muted,
                            get_speaker_muted=lambda: gatekeeper.speaker_muted,
                            set_speaker_muted=gatekeeper.set_speaker_muted,
                        )
                    else:
                        def _run_web_cli_command(cmd_text: str) -> None:
                            orchestrator.record_heard(cmd_text)
                            orchestrator.handle_request(cmd_text)

                        web_monitor.configure_controls(on_command=_run_web_cli_command)
                if args.mode == "voice":
                    assert gatekeeper is not None
                    run_voice_loop(
                        orchestrator,
                        gatekeeper,
                        use_stdin=args.stdin,
                    )
                else:
                    run_cli(orchestrator)
        finally:
            if web_monitor is not None:
                web_monitor.stop()


if __name__ == "__main__":
    main()
