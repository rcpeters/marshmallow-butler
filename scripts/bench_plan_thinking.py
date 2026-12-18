"""Interleaved A/B benchmark for Gemini plan_task thinking_level on fixed overhead snapshots."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from src.brain.gemini_hydrogen import GeminiHydrogenBrain, PlanResponse
from src.config import load_hardware_config
from src.hardware.cameras import DualCameraRig
from src.main import _prepare_marshmallow_request
from src.skills.calibration import MatCalibration
from src.skills.cup_fence import CupFenceViolation
from src.skills.ik_controller import (
    ARM_JOINTS,
    SO101Kinematics,
    parse_joint_limits,
    resolve_cup_safe_plan,
)
from src.skills.pick_planner import annotate_action_overlay, compute_action_targets


@dataclass
class TrialResult:
    """Single interleaved Gemini plan_task benchmark measurement."""

    image_label: str
    request_text: str
    level: str
    run_idx: int
    latency_s: float
    error: str | None = None
    thoughts_tokens: int | None = None
    output_tokens: int | None = None
    feasible: bool = False
    num_actions: int = 0
    num_in_bowl: int = 0
    has_bowl_fence: bool = False
    ik_status: str = "NONE"
    pick_xyz: tuple[float, float, float] | None = None
    cup_xyz: tuple[float, float, float] | None = None
    pick_pitch_deg: float | None = None
    cup_pitch_deg: float | None = None


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:36] or "scene"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


def _extract_tokens(usage: Any) -> tuple[int | None, int | None]:
    if usage is None:
        return None, None
    return (
        getattr(usage, "thoughts_token_count", None),
        getattr(usage, "candidates_token_count", None),
    )


def _score_plan_action1(
    plan: PlanResponse,
    cfg: dict[str, Any],
    cal: MatCalibration,
    ik: SO101Kinematics,
    joint_limits: dict[str, tuple[float, float]],
    home_pose: dict[str, float],
    frame_bgr: Any,
    overlay_path: Path | None,
) -> tuple[str, tuple[float, float, float] | None, tuple[float, float, float] | None, float | None, float | None]:
    if not plan.feasible or not plan.actions:
        return "INFEASIBLE", None, None, None, None

    ws = cfg["workspace"]
    act1 = plan.actions[0]
    t = compute_action_targets(
        cfg,
        cal,
        act1,
        obstacle_bowl_box=plan.obstacle_bowl_box,
        obstacle_bowl_rim_height_mm=plan.obstacle_bowl_rim_height_mm,
    )
    eff_ws = {
        **ws,
        "cup_rim_z_m": t.cup_xyz[2],
        "cup_drop_z_m": t.cup_drop_z_m,
        "transit_z_m": t.transit_z_m,
    }
    status = "OK"
    pick_pitch: float | None = None
    cup_pitch: float | None = None
    try:
        solved = resolve_cup_safe_plan(
            ik=ik,
            pick_xyz=t.pick_xyz,
            cup_xyz=t.cup_xyz,
            item_type=act1.item_type,
            workspace_cfg=eff_ws,
            home_pose_deg=home_pose,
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
        pick_pitch = solved.pick_pitch_deg
        cup_pitch = solved.cup_pitch_deg
    except CupFenceViolation as exc:
        status = f"FENCE({exc.reason[:24]})"
    except ValueError as exc:
        status = f"IK_ERR({str(exc)[:24]})"

    if overlay_path is not None:
        vis = frame_bgr.copy()
        h_px, w_px = vis.shape[:2]
        for idx, act in enumerate(plan.actions, start=1):
            t_i = compute_action_targets(
                cfg,
                cal,
                act,
                obstacle_bowl_box=plan.obstacle_bowl_box,
                obstacle_bowl_rim_height_mm=plan.obstacle_bowl_rim_height_mm,
            )
            annotate_action_overlay(
                vis,
                idx,
                act,
                t_i.width_m * 1000.0,
                w_px,
                h_px,
                calibration=cal,
                targets=t_i,
                fence_status="OK" if idx > 1 or status == "OK" else status,
            )
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(overlay_path), vis)

    return status, t.pick_xyz, t.cup_xyz, pick_pitch, cup_pitch


def _resolve_variant_specs(
    models_arg: str | None,
    levels_arg: str,
    default_model: str,
    default_level: str,
) -> list[tuple[str, str, str]]:
    """Build ordered `(label, model_name, thinking_level)` variants from CLI flags."""
    if models_arg:
        specs: list[tuple[str, str, str]] = []
        for raw in models_arg.split(","):
            tok = raw.strip()
            if not tok:
                continue
            if ":" in tok:
                model_name, lvl = [p.strip() for p in tok.split(":", 1)]
            else:
                model_name, lvl = tok, default_level
            specs.append((f"{model_name}:{lvl}", model_name, lvl))
        return specs

    return [(lvl.strip(), default_model, lvl.strip()) for lvl in levels_arg.split(",") if lvl.strip()]


def run_benchmark(
    image_paths: list[Path],
    requests: list[str],
    levels: list[str],
    runs: int,
    cfg_path: str,
    cal_path: str,
    save_dir: Path,
    models: str | None = None,
) -> tuple[list[TrialResult], list[str]]:
    """Run interleaved A/B benchmark across overhead snapshots, requests, and (model, thinking_level) variants."""
    cfg = load_hardware_config(cfg_path)
    cal = MatCalibration.load(cal_path)
    ws = cfg["workspace"]
    brain_cfg = cfg["brain"]
    ik = SO101Kinematics(cfg["kinematics"])
    joint_limits = parse_joint_limits(cfg.get("arm"))
    home_default = {j: 0.0 for j in ARM_JOINTS}
    home_pose = (cfg.get("arm") or {}).get("home_pose_deg") or home_default

    plan_q = int(brain_cfg.get("plan_jpeg_quality", 78))
    plan_w = brain_cfg.get("plan_image_max_width", 800)
    max_m = max(1, int(ws.get("max_marshmallows_per_request", 5)))
    backup_extra = max(0, int(ws.get("marshmallow_backup_candidates", 3)))

    specs = _resolve_variant_specs(
        models,
        ",".join(levels),
        default_model=brain_cfg["model"],
        default_level=brain_cfg.get("thinking_level", "low"),
    )
    variant_labels = [label for label, _m, _l in specs]
    label_w = max((len(lbl) for lbl in variant_labels), default=7)

    brains = {
        label: GeminiHydrogenBrain(
            model=model_name,
            thinking_level=lvl,
            verify_thinking_level=brain_cfg.get("verify_thinking_level", "low"),
            media_resolution=brain_cfg.get("media_resolution", "medium"),
            verify_media_resolution=brain_cfg.get("verify_media_resolution", "low"),
        )
        for label, model_name, lvl in specs
    }

    results: list[TrialResult] = []
    for img_path in image_paths:
        frame = cv2.imread(str(img_path))
        if frame is None or getattr(frame, "size", 0) == 0:
            raise FileNotFoundError(f"Could not read overhead image: {img_path}")
        jpeg_bytes = DualCameraRig.encode_jpeg(
            frame,
            quality=plan_q,
            max_width=int(plan_w) if plan_w else None,
        )

        for raw_req in requests:
            _clean_req, plan_query, _target_m, _capped = _prepare_marshmallow_request(
                raw_req, max_count=max_m, backup_extra=backup_extra
            )
            print(f"\n=== Scene: {img_path.name} | Request: {raw_req!r} (interleaved x{runs}) ===")
            for run_idx in range(1, runs + 1):
                for label in variant_labels:
                    brain = brains[label]
                    t0 = time.perf_counter()
                    try:
                        plan = brain.plan_task(jpeg_bytes, plan_query, mode="toy")
                        dt = time.perf_counter() - t0
                        th_tok, out_tok = _extract_tokens(brain.last_usage_metadata)
                        safe_lbl = label.replace(":", "_")
                        overlay_path = (
                            save_dir / f"{img_path.stem}_{_slugify(raw_req)}_{safe_lbl}_r1.png"
                            if run_idx == 1
                            else None
                        )
                        status, pick_xyz, cup_xyz, pick_pitch, cup_pitch = _score_plan_action1(
                            plan, cfg, cal, ik, joint_limits, home_pose, frame, overlay_path
                        )
                        in_bowl_cnt = sum(1 for a in plan.actions if a.bowl_box is not None or a.in_bowl is True)
                        tr = TrialResult(
                            image_label=img_path.name,
                            request_text=raw_req,
                            level=label,
                            run_idx=run_idx,
                            latency_s=dt,
                            thoughts_tokens=th_tok,
                            output_tokens=out_tok,
                            feasible=bool(plan.feasible),
                            num_actions=len(plan.actions),
                            num_in_bowl=in_bowl_cnt,
                            has_bowl_fence=(plan.obstacle_bowl_box is not None or plan.bowl_box is not None),
                            ik_status=status,
                            pick_xyz=pick_xyz,
                            cup_xyz=cup_xyz,
                            pick_pitch_deg=pick_pitch,
                            cup_pitch_deg=cup_pitch,
                        )
                    except Exception as exc:
                        dt = time.perf_counter() - t0
                        tr = TrialResult(
                            image_label=img_path.name,
                            request_text=raw_req,
                            level=label,
                            run_idx=run_idx,
                            latency_s=dt,
                            error=f"{type(exc).__name__}: {exc}",
                            ik_status="ERROR",
                        )
                    results.append(tr)
                    if tr.error:
                        print(f"  r{run_idx} [{label:<{label_w}}] {tr.latency_s:5.2f}s | ERROR: {tr.error}")
                    else:
                        p_str = (
                            f"({tr.pick_xyz[0]:.3f},{tr.pick_xyz[1]:.3f},{tr.pick_xyz[2]:.3f})"
                            if tr.pick_xyz
                            else "none"
                        )
                        print(
                            f"  r{run_idx} [{label:<{label_w}}] {tr.latency_s:5.2f}s | "
                            f"tok(th={tr.thoughts_tokens},out={tr.output_tokens}) | "
                            f"feas={tr.feasible} acts={tr.num_actions} bowl={tr.num_in_bowl} fence={tr.has_bowl_fence} | "
                            f"a1={p_str} p={tr.pick_pitch_deg} {tr.ik_status}"
                        )
    return results, variant_labels


def print_summary(results: list[TrialResult], labels: list[str]) -> None:
    """Print per-variant summary metrics and XYZ shift relative to the control variant."""
    if not results:
        return
    control = labels[0]
    label_w = max((len(lbl) for lbl in labels), default=8)
    print("\n=== Summary by Variant ===")
    ctrl_picks: dict[tuple[str, str], tuple[float, float, float]] = {}
    ctrl_cups: dict[tuple[str, str], tuple[float, float, float]] = {}
    for lbl in labels:
        rows = [r for r in results if r.level == lbl]
        ok_rows = [r for r in rows if r.error is None]
        if not ok_rows:
            errs = "; ".join(sorted({r.error or "unknown" for r in rows}))
            print(f"  {lbl:<{label_w}}: 0/{len(rows)} succeeded | errors={errs}")
            continue
        lats = [r.latency_s for r in ok_rows]
        med = statistics.median(lats)
        p90 = _percentile(lats, 0.90)
        th_vals = [float(r.thoughts_tokens) for r in ok_rows if r.thoughts_tokens is not None]
        out_vals = [float(r.output_tokens) for r in ok_rows if r.output_tokens is not None]
        ik_ok_cnt = sum(1 for r in ok_rows if r.ik_status == "OK")
        th_mean = f"{statistics.mean(th_vals):.0f}" if th_vals else "n/a"
        out_mean = f"{statistics.mean(out_vals):.0f}" if out_vals else "n/a"

        pick_deltas_mm: list[float] = []
        cup_deltas_mm: list[float] = []
        for r in ok_rows:
            key = (r.image_label, r.request_text)
            if lbl == control:
                if r.pick_xyz and key not in ctrl_picks:
                    ctrl_picks[key] = r.pick_xyz
                if r.cup_xyz and key not in ctrl_cups:
                    ctrl_cups[key] = r.cup_xyz
            else:
                if r.pick_xyz and key in ctrl_picks:
                    cp = ctrl_picks[key]
                    pick_deltas_mm.append(1000.0 * math.dist(r.pick_xyz, cp))
                if r.cup_xyz and key in ctrl_cups:
                    cc = ctrl_cups[key]
                    cup_deltas_mm.append(1000.0 * math.dist(r.cup_xyz, cc))

        delta_note = ""
        if lbl != control and pick_deltas_mm:
            delta_note = (
                f" | pick_delta_mean={statistics.mean(pick_deltas_mm):.1f}mm"
                + (f", cup_delta_mean={statistics.mean(cup_deltas_mm):.1f}mm" if cup_deltas_mm else "")
            )
        print(
            f"  {lbl:<{label_w}}: n={len(ok_rows)}/{len(rows)} | med={med:.2f}s p90={p90:.2f}s | "
            f"mean_tok(th={th_mean}, out={out_mean}) | ik_ok={ik_ok_cnt}/{len(ok_rows)}{delta_note}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B benchmark for Gemini plan_task model and thinking_level.")
    parser.add_argument("--image", action="append", required=True, help="Overhead snapshot path (repeatable).")
    parser.add_argument("--config", default="config/hardware.yaml")
    parser.add_argument("--calibration", default="config/calibration.yaml")
    parser.add_argument("--levels", default="low,minimal", help="Comma-separated thinking levels (control first).")
    parser.add_argument(
        "--models",
        default=None,
        help="Optional comma-separated model or model:level variants (overrides --levels, control first).",
    )
    parser.add_argument(
        "--requests",
        action="append",
        default=None,
        help="Request text to plan (repeatable; defaults to 'put 2 marshmallows in the cup').",
    )
    parser.add_argument("--runs", type=int, default=3, help="Interleaved runs per variant and request.")
    parser.add_argument("--save-dir", default="data/ab_thinking", help="Directory for Run 1 overlay PNGs.")
    args = parser.parse_args()

    levels = [s.strip() for s in args.levels.split(",") if s.strip()]
    if not args.models and not levels:
        raise SystemExit("At least one thinking level or --models variant is required.")
    requests = args.requests or ["put 2 marshmallows in the cup"]
    images = [Path(p) for p in args.image]
    results, variant_labels = run_benchmark(
        image_paths=images,
        requests=requests,
        levels=levels,
        runs=max(1, args.runs),
        cfg_path=args.config,
        cal_path=args.calibration,
        save_dir=Path(args.save_dir),
        models=args.models,
    )
    print_summary(results, variant_labels)


if __name__ == "__main__":
    main()
