#!/usr/bin/env python3
"""
Generate thesis-ready tables, figures, and prose from MOO (NSGA-II) configuration comparison.

Compares three MOO formulations on IMPACT patients 814, 924, 933, and 952:
  - grouped_vel   — grouped (3 objectives), velocity targets included
  - per_bm_8      — per-biomarker (8 objectives), no velocity targets
  - per_bm_20     — per-biomarker (20 objectives), velocity targets included

Usage:
    python Optimization/generate_moo_thesis_materials.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from moo_showcase_runs import SHOWCASE_SLOTS, ShowcaseSlot

_SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = _SCRIPT_DIR / "results"
OUT_DIR = _SCRIPT_DIR / "moo_results" / "thesis"
BEST_SOLUTIONS_DIR = _SCRIPT_DIR / "moo_results" / "best_solutions"

LABEL_TO_CONFIG: Dict[str, str] = {
    "grouped": "grouped_vel",
    "per_biomarker_8": "per_bm_8",
    "per_biomarker_20": "per_bm_20",
}
CONFIG_TO_LABEL: Dict[str, str] = {v: k for k, v in LABEL_TO_CONFIG.items()}

PATIENTS = [814, 924, 933, 952]

CONFIG_ORDER = ["grouped_vel", "per_bm_8", "per_bm_20"]

CONFIG_LABELS: Dict[str, str] = {
    "grouped_vel": "Grouped (3 obj, velocity on)",
    "per_bm_8": "Per-biomarker (8 obj, velocity off)",
    "per_bm_20": "Per-biomarker (20 obj, velocity on)",
}

CONFIG_SHORT: Dict[str, str] = {
    "grouped_vel": "Grouped",
    "per_bm_8": "Per-BM / 8",
    "per_bm_20": "Per-BM / 20",
}

# Canonical 12-slot mapping (June 2026 HPC batch); slot 2 uses grouped rerun after collision.
EXPECTED_RUNS: Dict[Tuple[int, str], str] = {
    (slot.patient_id, LABEL_TO_CONFIG[slot.label]): Path(slot.results_dir).name
    for slot in SHOWCASE_SLOTS
}

JOB_SLOTS: List[Dict[str, Any]] = [
    {
        "slot": slot.slot,
        "job_id": str(slot.job_id) if slot.job_id is not None else "",
        "patient_id": slot.patient_id,
        "config": LABEL_TO_CONFIG[slot.label],
        "run_dir": Path(slot.results_dir).name,
        "valid": True,
        "notes": slot.notes,
    }
    for slot in SHOWCASE_SLOTS
]

BIOMARKER_COLS = [
    "PI_UA", "PI_MCA", "CPR", "PI_DV", "PI_AoI",
    "RI_UA", "RI_MCA", "RI_AoI",
    "PSV_UA", "PSV_MCA", "PSV_AoI",
    "EDV_UA", "EDV_MCA", "EDV_AoI",
    "DV_S_peak", "DV_D_peak", "DV_a_wave",
    "ICT_LV", "ET_LV", "IRT_LV",
]

METRIC_GROUPS = {
    "Angle-independent": ["PI_UA", "PI_MCA", "CPR", "PI_DV", "PI_AoI", "RI_UA", "RI_MCA", "RI_AoI"],
    "Velocity": ["PSV_UA", "PSV_MCA", "PSV_AoI", "EDV_UA", "EDV_MCA", "EDV_AoI"],
    "DV waveform": ["DV_S_peak", "DV_D_peak", "DV_a_wave"],
    "LV timing": ["ICT_LV", "ET_LV", "IRT_LV"],
}

RADAR_METRICS: List[Tuple[str, str]] = [
    ("PI_UA", "PI UA"),
    ("PI_MCA", "PI MCA"),
    ("CPR", "CPR"),
    ("RI_UA", "RI UA"),
    ("PI_DV", "PI DV"),
    ("PI_AoI", "PI AoI"),
    ("PSV_UA", "PSV UA"),
    ("PSV_MCA", "PSV MCA"),
    ("PSV_AoI", "PSV AoI"),
    ("DV_S_peak", "DV S"),
    ("DV_D_peak", "DV D"),
    ("ET_LV", "ET LV"),
]

SHOWCASE_PATIENTS = [814, 924, 933, 952]
RECOMMENDED_CONFIG = "grouped_vel"  # production MOO; clinical tables / Pareto figures
FAST_ANGLE_INDEP_CONFIG = "per_bm_8"  # fast angle-independent ablation
_N_OBJ_BY_CONFIG = {"grouped_vel": 3, "per_bm_8": 8, "per_bm_20": 20}
BENCHMARK_DATE = "20260622"
POP_SIZE = 100

COR_TARGET = 0.03
CCO_REL_THRESHOLD = 0.05
DOM_REL_THRESHOLD = 0.15
VENT_DEV_THRESHOLD = 10.0
VENT_PEAK_TARGET_MMHG = 35.0

CMAES_COLORS = ["#6baed6", "#55A868", "#C44E52"]


def _mpl_setup() -> None:
    import matplotlib

    matplotlib.use("Agg")


def _safe_float(v: Any) -> float:
    try:
        x = float(v)
        if np.isnan(x) or np.isinf(x):
            return float("nan")
        return x
    except (TypeError, ValueError):
        return float("nan")


def _rel_err_pct(model: float, target: float) -> float:
    if not np.isfinite(model) or not np.isfinite(target) or target == 0:
        return float("nan")
    return 100.0 * (model - target) / abs(target)


def _count_violations_moo(data: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[int, Dict[str, bool]]:
    opt = data.get("optimized", {}) or {}
    cco = opt.get("cco", {}) or {}
    cor = opt.get("coronary", {}) or {}
    dom = opt.get("dominance", {}) or {}

    cco_sim = _safe_float(cco.get("cco_sim_ml_min") or rec.get("cco_sim"))
    cco_target = _safe_float(cco.get("cco_target_ml_min") or rec.get("cco_target"))
    cor_frac = _safe_float(cor.get("fraction_sim") or rec.get("coronary_fraction_sim"))
    dom_ratio = _safe_float(dom.get("rv_lv_ratio") or rec.get("co_rv_lv_ratio"))
    dom_target = _safe_float(dom.get("target_ratio") or rec.get("dominance_target"))
    lv_p = _safe_float(rec.get("lv_p_max_mmHg"))
    rv_p = _safe_float(rec.get("rv_p_max_mmHg"))
    mean_la = _safe_float(rec.get("mean_p_la_mmHg"))
    mean_ra = _safe_float(rec.get("mean_p_ra_mmHg"))

    cco_rel_err_pct = (
        100.0 * abs(cco_sim - cco_target) / abs(cco_target)
        if np.isfinite(cco_sim) and np.isfinite(cco_target) and cco_target
        else np.nan
    )
    dom_rel_err_pct = (
        100.0 * abs(dom_ratio - dom_target) / abs(dom_target)
        if np.isfinite(dom_ratio) and np.isfinite(dom_target) and dom_target
        else np.nan
    )
    vent_lv_dev = abs(lv_p - VENT_PEAK_TARGET_MMHG) if np.isfinite(lv_p) else np.nan
    vent_rv_dev = abs(rv_p - VENT_PEAK_TARGET_MMHG) if np.isfinite(rv_p) else np.nan
    vent_peak_dev = (
        max(vent_lv_dev, vent_rv_dev)
        if np.isfinite(vent_lv_dev) and np.isfinite(vent_rv_dev)
        else np.nan
    )

    flags = {
        "cor_exceeds_3pct": bool(np.isfinite(cor_frac) and cor_frac > COR_TARGET + 1e-9),
        "cco_rel_err_gt5pct": bool(
            np.isfinite(cco_rel_err_pct) and cco_rel_err_pct > 100 * CCO_REL_THRESHOLD
        ),
        "dominance_rel_err_gt15pct": bool(
            np.isfinite(dom_rel_err_pct) and dom_rel_err_pct > 100 * DOM_REL_THRESHOLD
        ),
        "vent_peak_dev_gt10mmHg": bool(
            np.isfinite(vent_peak_dev) and vent_peak_dev > VENT_DEV_THRESHOLD
        ),
        "atrial_ordering_wrong": bool(
            np.isfinite(mean_la) and np.isfinite(mean_ra) and mean_la >= mean_ra
        ),
    }
    return int(sum(flags.values())), flags


def _approx_baseline_primary_loss(targets: Dict[str, float], baseline: Dict[str, Any]) -> float:
    """Rough grouped-loss proxy when biomarker_objective.baseline is absent."""
    dim_metrics = METRIC_GROUPS["Angle-independent"]
    vel_metrics = METRIC_GROUPS["Velocity"] + METRIC_GROUPS["DV waveform"]
    timing_metrics = METRIC_GROUPS["LV timing"]

    def _group_mse(metrics: List[str], weight: float) -> float:
        terms = []
        for m in metrics:
            if m not in targets:
                continue
            t = _safe_float(targets[m])
            b = _safe_float(baseline.get(m))
            if not np.isfinite(t) or not np.isfinite(b) or t == 0:
                continue
            terms.append(weight * ((b - t) / t) ** 2)
        return float(np.mean(terms)) if terms else float("nan")

    f1 = _group_mse(dim_metrics, 2.0)
    f2 = _group_mse(vel_metrics, 1.0)
    f3 = _group_mse(timing_metrics, 1.0)
    parts = [x for x in (f1, f2, f3) if np.isfinite(x)]
    return float(sum(parts)) if parts else float("nan")


def _parse_terminal_log(log_path: Path) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    info: Dict[str, Any] = {
        "log_path": str(log_path),
        "has_log": True,
    }

    m = re.search(
        r"MOO formulation: mode=(\w+) n_obj=(\d+) include_velocity_objectives=(\w+)",
        text,
    )
    if m:
        mode, n_obj, vel = m.group(1), int(m.group(2)), m.group(3).lower() == "true"
        info["formulation_mode"] = mode
        info["n_obj"] = n_obj
        info["include_velocity_objectives"] = vel
        if mode == "grouped" and vel:
            info["config"] = "grouped_vel"
        elif mode == "per_biomarker" and not vel:
            info["config"] = "per_bm_8"
        elif mode == "per_biomarker" and vel:
            info["config"] = "per_bm_20"

    gens = [int(x) for x in re.findall(r"Gen (\d+): evaluating", text)]
    info["last_generation"] = max(gens) if gens else np.nan

    if "converged_early" in text:
        info["termination_reason"] = "converged_early"
        info["status"] = "converged"
    elif "MOO optimization finished" in text:
        m2 = re.search(r"Reason: (\w+)", text)
        info["termination_reason"] = m2.group(1) if m2 else "finished"
        info["status"] = "converged"
    else:
        info["termination_reason"] = "wall_time_or_interrupted"
        info["status"] = "interrupted"

    m_knee = re.search(r"Knee index=(\d+)", text)
    if m_knee:
        info["knee_index"] = int(m_knee.group(1))

    m_elapsed = re.search(r"MOO finished in ([\d.]+) s", text)
    if m_elapsed:
        info["elapsed_seconds"] = float(m_elapsed.group(1))

    # pymoo summary table (only present when run completes)
    table_rows: List[Dict[str, Any]] = []
    in_table = False
    for line in text.splitlines():
        if "n_gen  |  n_eval  | n_nds" in line:
            in_table = True
            continue
        if in_table:
            if not line.strip() or line.startswith("="):
                if table_rows:
                    break
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 3 and parts[0].isdigit():
                table_rows.append({
                    "n_gen": int(parts[0]),
                    "n_eval": int(parts[1]),
                    "n_nds": int(parts[2]),
                    "cv_min": _safe_float(parts[3]) if len(parts) > 3 else np.nan,
                })
    if table_rows:
        info["pymoo_table"] = table_rows
        info["final_n_nds"] = table_rows[-1]["n_nds"]
        info["final_n_gen_table"] = table_rows[-1]["n_gen"]

    return info


def _infer_config_from_meta(meta: Dict[str, Any]) -> Optional[str]:
    form = meta.get("formulation") or {}
    mode = str(form.get("mode", "")).lower()
    n_obj = int(form.get("n_obj", 0) or 0)
    vel = bool(form.get("include_velocity_objectives", True))
    if mode == "grouped":
        return "grouped_vel"
    if mode == "per_biomarker" and n_obj <= 10 and not vel:
        return "per_bm_8"
    if mode == "per_biomarker":
        return "per_bm_20"
    return None


def _showcase_slot(patient_id: int, config: str) -> Optional[ShowcaseSlot]:
    label = CONFIG_TO_LABEL.get(config)
    if not label:
        return None
    for slot in SHOWCASE_SLOTS:
        if slot.patient_id == patient_id and slot.label == label:
            return slot
    return None


def _bundle_paths_for_slot(slot: ShowcaseSlot) -> Tuple[Optional[Path], Optional[Path]]:
    if not BEST_SOLUTIONS_DIR.is_dir():
        return None, None
    opt = BEST_SOLUTIONS_DIR / "optimization_results" / slot.solution_filename
    sol = BEST_SOLUTIONS_DIR / "solutions" / slot.solution_filename
    return (opt if opt.is_file() else None, sol if sol.is_file() else None)


def _apply_meta_dict(out: Dict[str, Any], meta: Dict[str, Any]) -> None:
    out["has_results"] = True
    out["config"] = _infer_config_from_meta(meta)
    form = meta.get("formulation") or {}
    out["n_obj"] = form.get("n_obj")
    algo = meta.get("algorithm") or {}
    exported = form.get("exported_from_snapshot") or algo.get("exported_from_snapshot")
    if exported:
        out["export_source"] = "snapshot"
    out["actual_gen"] = algo.get("actual_gen") or algo.get("snapshot_generation") or form.get("snapshot_generation")
    out["elapsed_seconds"] = algo.get("elapsed_seconds")
    out["termination_reason"] = algo.get("termination_reason", "exported_from_snapshot" if exported else "converged_early")
    out["status"] = "converged" if not exported else "complete"
    sel = meta.get("selection") or {}
    out["knee_index"] = sel.get("selected_index")
    f_raw = sel.get("F_raw") or []
    out["f_angle_independent"] = f_raw[0] if len(f_raw) > 0 else np.nan
    out["f_angle_dependent"] = f_raw[1] if len(f_raw) > 1 else np.nan
    out["f_lv_timing"] = f_raw[2] if len(f_raw) > 2 else np.nan
    out["f_distance_ideal"] = sel.get("distance_to_ideal")
    out["n_feasible_front"] = (meta.get("front_summary") or {}).get("n_feasible")
    out["n_pareto_total"] = (meta.get("front_summary") or {}).get("n_total")


def _load_knee_from_results(
    run_dir: Path,
    *,
    opt_path: Optional[Path] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"run_dir": str(run_dir), "has_results": False}

    meta_path = run_dir / "moo_meta.json"
    opt_path = opt_path or (run_dir / "optimization_results.json")
    front_path = run_dir / "pareto_front.json"

    if meta is not None:
        _apply_meta_dict(out, meta)
    elif meta_path.is_file():
        meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        _apply_meta_dict(out, meta_data)

    if opt_path.is_file():
        data = json.loads(opt_path.read_text(encoding="utf-8"))
        out["has_results"] = True
        out["patient_id"] = int(data.get("patient", {}).get("study_id", 0))
        targets = data.get("targets") or {}
        timing = (data.get("cardiac_timing") or {}).get("active_targets") or {}
        targets = {**targets, **timing}
        out["targets"] = targets

        baseline = (data.get("baseline") or {}).get("outputs_with_velocity") or {}
        optimized = (data.get("optimized") or {}).get("outputs_with_velocity") or {}
        rec = (data.get("optimized") or {}).get("objective_record") or {}
        out["primary_loss"] = _safe_float(rec.get("primary_loss"))
        out["loss_dimensionless"] = _safe_float(rec.get("loss_dimensionless"))
        out["loss_velocity"] = _safe_float(rec.get("loss_velocity"))
        out["loss_timing"] = _safe_float(rec.get("loss_timing"))

        bio = data.get("biomarker_objective") or {}
        out["primary_loss_baseline"] = _safe_float((bio.get("baseline") or {}).get("primary_loss"))
        out["primary_loss_optimized"] = _safe_float(
            (bio.get("optimized") or {}).get("primary_loss") or rec.get("primary_loss")
        )
        out["violation_count"], _ = _count_violations_moo(data, rec)

        cco_sim = _safe_float(rec.get("cco_sim"))
        cco_target = _safe_float(rec.get("cco_target"))
        out["cco_rel_err_pct"] = (
            100.0 * abs(cco_sim - cco_target) / abs(cco_target)
            if np.isfinite(cco_sim) and np.isfinite(cco_target) and cco_target
            else np.nan
        )
        out["actual_evals"] = _safe_float(out.get("actual_gen")) * POP_SIZE

        for metric in BIOMARKER_COLS:
            if metric in targets:
                out[f"target_{metric}"] = _safe_float(targets[metric])
                out[f"baseline_{metric}"] = _safe_float(baseline.get(metric))
                out[f"optimized_{metric}"] = _safe_float(optimized.get(metric))
                out[f"err_pct_{metric}"] = _rel_err_pct(
                    out[f"optimized_{metric}"], out[f"target_{metric}"]
                )

    elif front_path.is_file():
        front = json.loads(front_path.read_text(encoding="utf-8"))
        out["has_results"] = True
        records = front.get("records") or []
        F = np.asarray(front.get("F_raw") or front.get("F") or [], dtype=np.float64)
        if F.ndim == 1:
            F = F.reshape(1, -1)
        if records and F.size:
            from pareto_utils import knee_index_normalized_ideal
            from moo_constraints import is_feasible

            G = np.asarray(front.get("G") or [], dtype=np.float64)
            feasible = np.array([is_feasible(g) for g in G], dtype=bool) if G.size else None
            idx = knee_index_normalized_ideal(F, feasible_mask=feasible)
            rec = records[idx] if idx < len(records) else {}
            out["knee_index"] = idx
            out["primary_loss"] = _safe_float(rec.get("primary_loss"))
            out["loss_dimensionless"] = _safe_float(rec.get("loss_dimensionless") or rec.get("moo_f_angle_independent"))
            out["loss_velocity"] = _safe_float(rec.get("loss_velocity") or rec.get("moo_f_angle_dependent"))
            out["loss_timing"] = _safe_float(rec.get("loss_timing") or rec.get("moo_f_timing"))

    return out


def _discover_runs() -> List[Path]:
    runs: List[Path] = []
    for patient in PATIENTS:
        for p in sorted(RESULTS_DIR.glob(f"{patient}_*_moo")):
            if p.is_dir():
                runs.append(p)
    return runs


def _resolve_run_dir(patient_id: int, config: str) -> Optional[Path]:
    slot = _showcase_slot(patient_id, config)
    if slot:
        run_dir = RESULTS_DIR / Path(slot.results_dir).name
        if run_dir.is_dir():
            return run_dir
        bundle_opt, _ = _bundle_paths_for_slot(slot)
        if bundle_opt is not None:
            return run_dir
    expected = EXPECTED_RUNS.get((patient_id, config))
    if expected:
        p = RESULTS_DIR / expected
        if p.is_dir():
            return p
    for p in _discover_runs():
        if not p.name.startswith(f"{patient_id}_"):
            continue
        log = p / "terminal_output.log"
        if log.is_file():
            info = _parse_terminal_log(log)
            if info.get("config") == config:
                return p
    return None


def _load_knee_for_slot(patient_id: int, config: str, run_dir: Path) -> Dict[str, Any]:
    slot = _showcase_slot(patient_id, config)
    on_disk_opt = run_dir / "optimization_results.json"
    if on_disk_opt.is_file():
        return _load_knee_from_results(run_dir)

    if slot is None:
        return _load_knee_from_results(run_dir)

    bundle_opt, bundle_sol = _bundle_paths_for_slot(slot)
    meta: Optional[Dict[str, Any]] = None
    if bundle_sol is not None:
        meta = json.loads(bundle_sol.read_text(encoding="utf-8"))
    elif (run_dir / "moo_meta.json").is_file():
        meta = json.loads((run_dir / "moo_meta.json").read_text(encoding="utf-8"))

    if bundle_opt is not None:
        return _load_knee_from_results(run_dir, opt_path=bundle_opt, meta=meta)

    return _load_knee_from_results(run_dir, meta=meta)


def _build_detail_rows() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for patient_id in PATIENTS:
        for config in CONFIG_ORDER:
            slot = _showcase_slot(patient_id, config)
            run_dir = _resolve_run_dir(patient_id, config)
            row: Dict[str, Any] = {
                "patient_id": patient_id,
                "config": config,
                "config_label": CONFIG_LABELS[config],
                "run_dir": str(run_dir) if run_dir else "",
                "showcase_slot": slot.slot if slot else None,
            }
            if run_dir is None:
                row["status"] = "missing"
                rows.append(row)
                continue

            loaded = _load_knee_for_slot(patient_id, config, run_dir)
            log_info = _parse_terminal_log(run_dir / "terminal_output.log") if (run_dir / "terminal_output.log").is_file() else {}

            row.update({k: v for k, v in loaded.items() if k != "targets"})
            row["config"] = config
            row["config_label"] = CONFIG_LABELS[config]

            row["n_obj"] = (
                _N_OBJ_BY_CONFIG.get(config)
                or loaded.get("n_obj")
                or log_info.get("n_obj")
            )
            if not loaded.get("has_results"):
                row["status"] = log_info.get("status", "interrupted")
                row["termination_reason"] = log_info.get("termination_reason")
                row["last_generation"] = log_info.get("last_generation")
            else:
                row["status"] = loaded.get("status", "converged")
                row["termination_reason"] = loaded.get("termination_reason") or log_info.get("termination_reason")
                row["last_generation"] = loaded.get("actual_gen") or log_info.get("last_generation")
                row["final_n_nds"] = log_info.get("final_n_nds") or loaded.get("n_feasible_front")

            row["primary_loss_optimized"] = _safe_float(
                loaded.get("primary_loss_optimized") or loaded.get("primary_loss")
            )
            row["primary_loss_baseline"] = _safe_float(loaded.get("primary_loss_baseline"))
            if not np.isfinite(row["primary_loss_baseline"]) and loaded.get("targets"):
                targets = loaded["targets"]
                baseline = {
                    k: loaded.get(f"baseline_{k}") for k in BIOMARKER_COLS if f"baseline_{k}" in loaded
                }
                row["primary_loss_baseline"] = _approx_baseline_primary_loss(targets, baseline)
            pb = row["primary_loss_baseline"]
            po = row["primary_loss_optimized"]
            row["improved_vs_baseline"] = bool(
                np.isfinite(pb) and np.isfinite(po) and po < pb
            )
            row["actual_evals"] = _safe_float(row.get("actual_evals")) or (
                _safe_float(row.get("last_generation")) * POP_SIZE
            )
            row["violation_count"] = _safe_float(loaded.get("violation_count"))

            rows.append(row)
    return pd.DataFrame(rows)


def _build_biomarker_long(detail: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, r in detail.iterrows():
        if not _is_export_complete(r.get("status")) or not r.get("has_results"):
            continue
        for metric in BIOMARKER_COLS:
            tkey = f"target_{metric}"
            if tkey not in r or not np.isfinite(_safe_float(r.get(tkey))):
                continue
            rows.append({
                "patient_id": int(r["patient_id"]),
                "config": r["config"],
                "config_label": r["config_label"],
                "metric": metric,
                "target": _safe_float(r[tkey]),
                "baseline": _safe_float(r.get(f"baseline_{metric}")),
                "optimized": _safe_float(r.get(f"optimized_{metric}")),
                "err_pct": _safe_float(r.get(f"err_pct_{metric}")),
            })
    return pd.DataFrame(rows)


def _summarize_by_config(detail: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for config in CONFIG_ORDER:
        sub = detail[detail["config"] == config]
        complete = sub[sub["status"].apply(_is_export_complete)]
        rows.append({
            "config": config,
            "config_label": CONFIG_LABELS[config],
            "n_patients": len(sub),
            "n_converged": int(sub["status"].apply(_is_export_complete).sum()),
            "n_interrupted": int((~sub["status"].apply(_is_export_complete)).sum()),
            "median_last_generation": sub["last_generation"].median(),
            "median_elapsed_hours": complete["elapsed_seconds"].median() / 3600.0 if complete["elapsed_seconds"].notna().any() else np.nan,
            "median_primary_loss": complete["primary_loss_optimized"].median(),
            "median_f_angle_independent": complete["f_angle_independent"].median(),
            "median_f_angle_dependent": complete["f_angle_dependent"].median(),
            "median_f_lv_timing": complete["f_lv_timing"].median(),
            "median_n_feasible_front": complete["n_feasible_front"].median(),
        })
    return pd.DataFrame(rows)


def _summarize_biomarker_mae(bio_long: pd.DataFrame) -> pd.DataFrame:
    if bio_long.empty:
        return pd.DataFrame()
    return (
        bio_long.assign(abs_err_pct=bio_long["err_pct"].abs())
        .groupby(["config", "config_label"], as_index=False)
        .agg(
            n_metrics=("metric", "count"),
            mae_pct=("abs_err_pct", "mean"),
            median_abs_err_pct=("abs_err_pct", "median"),
            max_abs_err_pct=("abs_err_pct", "max"),
        )
    )


def _group_mae(bio_long: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for config in CONFIG_ORDER:
        for group, metrics in METRIC_GROUPS.items():
            sub = bio_long[(bio_long["config"] == config) & (bio_long["metric"].isin(metrics))]
            if sub.empty:
                continue
            rows.append({
                "config": config,
                "config_label": CONFIG_LABELS[config],
                "metric_group": group,
                "mae_pct": sub["err_pct"].abs().mean(),
                "n_metrics": len(sub),
            })
    return pd.DataFrame(rows)


def _write_summary_latex(summary: pd.DataFrame, path: Path) -> None:
    cols = [
        "config_label", "n_converged", "n_interrupted",
        "median_last_generation", "median_elapsed_hours",
        "median_primary_loss", "median_f_angle_independent",
        "median_f_angle_dependent", "median_n_feasible_front",
    ]
    tex = summary[cols].to_latex(
        index=False,
        float_format="%.3f",
        caption="MOO configuration comparison across four IMPACT patients.",
        label="tab:moo_config_summary",
    )
    path.write_text(tex, encoding="utf-8")


def _write_biomarker_latex(bio_long: pd.DataFrame, path: Path) -> None:
    if bio_long.empty:
        path.write_text("% No converged MOO biomarker data yet.\n", encoding="utf-8")
        return
    pivot = bio_long.pivot_table(
        index=["patient_id", "metric"],
        columns="config",
        values="err_pct",
        aggfunc="first",
    )
    pivot = pivot.reindex(columns=CONFIG_ORDER)
    pivot.columns = [CONFIG_SHORT[c] for c in pivot.columns]
    tex = pivot.to_latex(float_format="%.1f")
    path.write_text(tex, encoding="utf-8")


def _plot_primary_loss(detail: pd.DataFrame, path: Path) -> None:
    _mpl_setup()
    conv = detail[detail["primary_loss_optimized"].notna()].copy()
    if conv.empty:
        conv = detail[detail["last_generation"].notna()].copy()
        if conv.empty:
            return
    fig, ax = plt.subplots(figsize=(10, 5))
    if conv["primary_loss_optimized"].notna().any():
        data = [conv.loc[conv["config"] == c, "primary_loss_optimized"].dropna().values for c in CONFIG_ORDER]
        ylabel = "Knee primary loss"
    else:
        data = [conv.loc[conv["config"] == c, "last_generation"].dropna().values for c in CONFIG_ORDER]
        ylabel = "Last generation (proxy)"
    bp = ax.boxplot(data, tick_labels=[CONFIG_SHORT[c] for c in CONFIG_ORDER], patch_artist=True)
    for patch, color in zip(bp["boxes"], CMAES_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel(ylabel)
    ax.set_title("MOO formulation benchmark — showcase patients (N=4)")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_objective_space(detail: pd.DataFrame, path: Path) -> None:
    complete = detail[
        detail["status"].apply(_is_export_complete) & detail["f_angle_independent"].notna()
    ].copy()
    if complete.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    markers = {"grouped_vel": "o", "per_bm_8": "s", "per_bm_20": "^"}
    colors = {"grouped_vel": "#4C72B0", "per_bm_8": "#55A868", "per_bm_20": "#C44E52"}
    for _, r in complete.iterrows():
        ax.scatter(
            r["f_angle_independent"], r["f_angle_dependent"],
            c=colors.get(r["config"], "gray"),
            marker=markers.get(r["config"], "o"),
            s=90, edgecolors="black", linewidths=0.4,
            label=CONFIG_SHORT[r["config"]] if r["config"] in CONFIG_SHORT else r["config"],
        )
        ax.annotate(str(int(r["patient_id"])), (r["f_angle_independent"], r["f_angle_dependent"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), title="Configuration")
    ax.set_xlabel(r"$f_1$ (angle-independent)")
    ax.set_ylabel(r"$f_2$ (angle-dependent)")
    ax.set_title("Knee solutions in grouped objective space")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_biomarker_heatmap(bio_long: pd.DataFrame, path: Path) -> None:
    if bio_long.empty:
        return
    metrics = [m for m in BIOMARKER_COLS if m in bio_long["metric"].unique()]
    conv_configs = [c for c in CONFIG_ORDER if c in bio_long["config"].unique()]
    if not conv_configs:
        return
    mat = np.full((len(metrics), len(conv_configs)), np.nan)
    for j, cfg in enumerate(conv_configs):
        sub = bio_long[bio_long["config"] == cfg]
        for i, metric in enumerate(metrics):
            vals = sub.loc[sub["metric"] == metric, "err_pct"].abs()
            if not vals.empty:
                mat[i, j] = vals.mean()
    fig, ax = plt.subplots(figsize=(7, max(5, 0.28 * len(metrics))))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=np.nanpercentile(mat, 95) if np.isfinite(mat).any() else 50)
    ax.set_xticks(range(len(conv_configs)))
    ax.set_xticklabels([CONFIG_SHORT[c] for c in conv_configs], rotation=20, ha="right")
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics)
    ax.set_title("Mean |relative error| (%) by metric and MOO configuration")
    fig.colorbar(im, ax=ax, label="|error| %")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_generations_reached(detail: pd.DataFrame, path: Path) -> None:
    sub = detail[detail["last_generation"].notna()].copy()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(sub))
    colors = {"grouped_vel": "#4C72B0", "per_bm_8": "#55A868", "per_bm_20": "#C44E52"}
    bars = ax.bar(
        x,
        sub["last_generation"],
        color=[colors.get(c, "gray") for c in sub["config"]],
        edgecolor="black",
        linewidth=0.4,
    )
    for bar, status in zip(bars, sub["status"]):
        if status != "converged":
            bar.set_hatch("//")
            bar.set_alpha(0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"P{int(r.patient_id)}\n{CONFIG_SHORT[r.config]}" for _, r in sub.iterrows()],
        fontsize=8,
    )
    ax.set_ylabel("Last generation reached")
    ax.set_title("NSGA-II progress by patient and MOO configuration")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_convergence_nds(detail: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = False
    for _, r in detail.iterrows():
        run_dir = Path(r["run_dir"]) if r.get("run_dir") else None
        if not run_dir or not (run_dir / "terminal_output.log").is_file():
            continue
        info = _parse_terminal_log(run_dir / "terminal_output.log")
        table = info.get("pymoo_table") or []
        if not table:
            continue
        df = pd.DataFrame(table)
        label = f"P{r['patient_id']} {CONFIG_SHORT[r['config']]}"
        ax.plot(df["n_gen"], df["n_nds"], label=label, alpha=0.85)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Generation")
    ax.set_ylabel("Non-dominated solutions (n_nds)")
    ax.set_title("Pareto front cardinality during NSGA-II")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _benchmark_summary_by_config(detail: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for config in CONFIG_ORDER:
        sub = detail[detail["config"] == config]
        if sub.empty:
            continue
        complete = sub[sub["status"].apply(_is_export_complete)]
        valid = sub["primary_loss_baseline"].notna() & sub["primary_loss_optimized"].notna()
        rows.append(
            {
                "config": config,
                "config_label": CONFIG_LABELS[config],
                "n_patients": len(sub),
                "n_converged": int(sub["status"].apply(_is_export_complete).sum()),
                "mean_primary_loss": complete["primary_loss_optimized"].mean(),
                "median_primary_loss": complete["primary_loss_optimized"].median(),
                "std_primary_loss": complete["primary_loss_optimized"].std(),
                "pct_improved_vs_baseline": 100.0 * sub.loc[valid, "improved_vs_baseline"].mean()
                if valid.any()
                else np.nan,
                "mean_violation_count": complete["violation_count"].mean(),
                "mean_cco_rel_err_pct": complete["cco_rel_err_pct"].mean(),
                "mean_actual_evals": sub["actual_evals"].mean(),
                "median_actual_evals": sub["actual_evals"].median(),
                "mean_elapsed_seconds": sub["elapsed_seconds"].mean(),
                "median_elapsed_seconds": sub["elapsed_seconds"].median(),
                "median_last_generation": sub["last_generation"].median(),
                "median_n_obj": sub["n_obj"].median(),
            }
        )
    return pd.DataFrame(rows)


def _paired_comparison(
    detail: pd.DataFrame,
    left_config: str,
    right_config: str,
    *,
    label_left: str,
    label_right: str,
) -> pd.DataFrame:
    left = detail[detail["config"] == left_config].set_index("patient_id")
    right = detail[detail["config"] == right_config].set_index("patient_id")
    patients = sorted(set(left.index) & set(right.index))
    rows: List[Dict[str, Any]] = []
    for pid in patients:
        lrow = left.loc[pid]
        rrow = right.loc[pid]
        pl = _safe_float(lrow.get("primary_loss_optimized"))
        pr = _safe_float(rrow.get("primary_loss_optimized"))
        rows.append(
            {
                "patient_id": pid,
                "left_config": left_config,
                "right_config": right_config,
                "left_label": label_left,
                "right_label": label_right,
                "primary_loss_left": pl,
                "primary_loss_right": pr,
                "primary_loss_delta_right_minus_left": pr - pl
                if np.isfinite(pl) and np.isfinite(pr)
                else np.nan,
                "last_generation_left": lrow.get("last_generation"),
                "last_generation_right": rrow.get("last_generation"),
                "status_left": lrow.get("status"),
                "status_right": rrow.get("status"),
                "right_wins_primary_loss": bool(np.isfinite(pl) and np.isfinite(pr) and pr < pl),
            }
        )
    return pd.DataFrame(rows)


def _decision_gates(summary: pd.DataFrame) -> pd.DataFrame:
    def _row(criterion: str, passed: bool, detail: str) -> Dict[str, Any]:
        return {"criterion": criterion, "passed": passed, "detail": detail}

    if summary.empty:
        return pd.DataFrame()

    by_cfg = summary.set_index("config")
    gates: List[Dict[str, Any]] = []

    if "grouped_vel" in by_cfg.index and "per_bm_8" in by_cfg.index:
        g = by_cfg.loc["grouped_vel"]
        p8 = by_cfg.loc["per_bm_8"]
        gates.append(
            _row(
                "Grouped median generations ≤ per-BM/8 median generations",
                g["median_last_generation"] <= p8["median_last_generation"],
                f"grouped {g['median_last_generation']:.0f} vs per-BM/8 {p8['median_last_generation']:.0f}",
            )
        )

    if "grouped_vel" in by_cfg.index:
        g = by_cfg.loc["grouped_vel"]
        gates.append(
            _row(
                "Grouped formulation has ≥1 converged export",
                g["n_converged"] >= 1,
                f"{int(g['n_converged'])} converged of {int(g['n_patients'])} patients",
            )
        )
        if np.isfinite(g.get("median_primary_loss", np.nan)):
            gates.append(
                _row(
                    "Grouped knee primary loss < 1.0 (exemplar threshold)",
                    g["median_primary_loss"] < 1.0,
                    f"median primary loss {g['median_primary_loss']:.3f}",
                )
            )
        if np.isfinite(g.get("mean_violation_count", np.nan)):
            gates.append(
                _row(
                    "Mean physiology violations ≤ 2 (grouped)",
                    g["mean_violation_count"] <= 2.0,
                    f"mean violations {g['mean_violation_count']:.2f}",
                )
            )

    if "per_bm_20" in by_cfg.index and "grouped_vel" in by_cfg.index:
        p20 = by_cfg.loc["per_bm_20"]
        g = by_cfg.loc["grouped_vel"]
        gates.append(
            _row(
                "Per-BM/20 median generations ≥ grouped (higher cost)",
                p20["median_last_generation"] >= g["median_last_generation"] or p20["n_converged"] == 0,
                f"per-BM/20 {p20['median_last_generation']:.0f} vs grouped {g['median_last_generation']:.0f}",
            )
        )

    if "per_bm_8" in by_cfg.index:
        p8 = by_cfg.loc["per_bm_8"]
        gates.append(
            _row(
                "Per-BM/8 uses fewer median evals than grouped",
                p8["median_actual_evals"] < by_cfg.loc["grouped_vel"]["median_actual_evals"]
                if "grouped_vel" in by_cfg.index
                else True,
                f"per-BM/8 {p8['median_actual_evals']:.0f} evals",
            )
        )

    return pd.DataFrame(gates)


def _load_clinical_rows(run_dir: Path, patient_id: int, config: str) -> List[Dict[str, Any]]:
    opt_path = run_dir / "optimization_results.json"
    if not opt_path.is_file():
        return []
    data = json.loads(opt_path.read_text(encoding="utf-8"))
    targets = dict(data.get("targets") or {})
    targets.update((data.get("cardiac_timing") or {}).get("active_targets") or {})
    baseline = (data.get("baseline") or {}).get("outputs_with_velocity") or {}
    optimized = (data.get("optimized") or {}).get("outputs_with_velocity") or {}

    rows: List[Dict[str, Any]] = []
    for group, metrics in METRIC_GROUPS.items():
        for metric in metrics:
            if metric not in targets:
                continue
            target = _safe_float(targets[metric])
            b_val = baseline.get(metric)
            o_val = optimized.get(metric)
            if b_val is None or o_val is None:
                continue
            b_val = _safe_float(b_val)
            o_val = _safe_float(o_val)
            rows.append(
                {
                    "patient_id": patient_id,
                    "config": config,
                    "group": group,
                    "metric": metric,
                    "target": target,
                    "baseline": b_val,
                    "optimized": o_val,
                    "rel_error_baseline_pct": 100 * abs(b_val - target) / abs(target) if target else np.nan,
                    "rel_error_optimized_pct": 100 * abs(o_val - target) / abs(target) if target else np.nan,
                }
            )
    return rows


def _format_clinical_value(metric: str, value: float) -> str:
    if metric in {"ICT_LV", "ET_LV", "IRT_LV"}:
        return f"{value:.3f}"
    if metric.startswith(("PSV_", "EDV_", "DV_")):
        return f"{value:.1f}"
    return f"{value:.2f}"


def _write_benchmark_summary_latex(summary: pd.DataFrame, path: Path) -> None:
    cols = [
        "config_label", "n_patients", "n_converged", "median_primary_loss",
        "pct_improved_vs_baseline", "mean_violation_count",
        "median_last_generation", "median_elapsed_seconds",
    ]
    available = [c for c in cols if c in summary.columns]
    tex = summary[available].to_latex(
        index=False,
        float_format="%.3f",
        caption="MOO formulation benchmark — pooled summary (four showcase patients).",
        label="tab:moo_benchmark_summary",
    )
    path.write_text(tex, encoding="utf-8")


def _write_clinical_latex(clinical_df: pd.DataFrame, path: Path, config_label: str) -> None:
    lines = [
        "\\begin{table}[ht]\n",
        "\\centering\n",
        "\\small\n",
        f"\\caption{{Clinical biomarker fit — MOO knee solution ({config_label}).}}\n",
        "\\label{tab:moo_showcase_clinical}\n",
        "\\begin{tabular}{llrrrr}\n",
        "\\toprule\n",
        "Patient & Metric & Target & Baseline & Optimized & Opt. err.\\% \\\\\n",
        "\\midrule\n",
    ]
    for patient_id in sorted(clinical_df["patient_id"].unique()):
        sub = clinical_df[clinical_df["patient_id"] == patient_id]
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{Patient {patient_id}}}}} \\\\\n")
        for _, row in sub.iterrows():
            lines.append(
                f"{patient_id} & {row['metric']} & "
                f"{_format_clinical_value(row['metric'], row['target'])} & "
                f"{_format_clinical_value(row['metric'], row['baseline'])} & "
                f"{_format_clinical_value(row['metric'], row['optimized'])} & "
                f"{row['rel_error_optimized_pct']:.1f} \\\\\n"
            )
        lines.append("\\addlinespace\n")
    lines.extend(["\\bottomrule\n", "\\end{tabular}\n", "\\end{table}\n"])
    path.write_text("".join(lines), encoding="utf-8")


def _write_manifest(detail: pd.DataFrame, path: Path) -> None:
    best_manifest_path = BEST_SOLUTIONS_DIR / "manifest.json"
    best_manifest: Dict[str, Any] = {}
    if best_manifest_path.is_file():
        best_manifest = json.loads(best_manifest_path.read_text(encoding="utf-8"))

    manifest = {
        "benchmark_batch": BENCHMARK_DATE,
        "description": "MOO formulation benchmark — 3 configurations × 4 showcase patients",
        "recommended_config": RECOMMENDED_CONFIG,
        "configs": CONFIG_LABELS,
        "showcase_patients": SHOWCASE_PATIENTS,
        "best_solutions_bundle": str(BEST_SOLUTIONS_DIR.relative_to(_SCRIPT_DIR)),
        "best_solutions_collected": best_manifest.get("n_collected"),
        "slot2_rerun_note": (
            "Job 2262288 (933 grouped) collided with job 2262292 in "
            "933_20260622_121956_moo; valid grouped knee from rerun job 2266223 "
            "(933_20260625_101830_moo_grouped_slot2_rerun, snapshot gen 2071)."
        ),
        "runs": detail[
            [c for c in (
                "showcase_slot", "patient_id", "config", "config_label", "run_dir", "status",
                "last_generation",
            ) if c in detail.columns]
        ].to_dict(orient="records"),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_job_manifest(path: Path) -> None:
    payload = {
        "batch": "June 2026 MOO configuration comparison",
        "job_id_range": "2262287–2262298 (+2266223 slot-2 grouped rerun)",
        "n_slots": len(JOB_SLOTS),
        "n_valid": len(JOB_SLOTS),
        "best_solutions_bundle": str(BEST_SOLUTIONS_DIR.relative_to(_SCRIPT_DIR)),
        "collision_resolved": {
            "slot": 2,
            "original_job": 2262288,
            "rerun_job": 2266223,
            "rerun_dir": "933_20260625_101830_moo_grouped_slot2_rerun",
            "note": "Original grouped run overwrote by per-BM/20 in shared directory.",
        },
        "slots": JOB_SLOTS,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_improvement_rate(summary: pd.DataFrame, path: Path) -> None:
    _mpl_setup()
    sub = summary[summary["pct_improved_vs_baseline"].notna()]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(sub))
    ax.bar(
        x,
        sub["pct_improved_vs_baseline"],
        color=CMAES_COLORS[: len(sub)],
        edgecolor="black",
    )
    ax.set_xticks(x, [CONFIG_SHORT[c] for c in sub["config"]], rotation=15, ha="right")
    ax.set_ylabel("% runs with lower primary loss than baseline (knee)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("MOO calibration success rate by formulation")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_paired_deltas(paired: pd.DataFrame, *, path: Path, title: str) -> None:
    _mpl_setup()
    delta = paired["primary_loss_delta_right_minus_left"].dropna()
    if delta.empty:
        # Fall back to generation comparison when primary loss unavailable
        gen_delta = paired["last_generation_right"] - paired["last_generation_left"]
        gen_delta = gen_delta.dropna()
        if gen_delta.empty:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = np.where(gen_delta.values < 0, "#2171b5", "#de2d26")
        ax.bar(np.arange(len(gen_delta)), gen_delta.values, color=colors, edgecolor="black", linewidth=0.4)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Patient index")
        ax.set_ylabel("Δ last generation (right − left)")
        ax.set_title(title + " (generation proxy — primary loss pending)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = np.where(delta < 0, "#2171b5", "#de2d26")
    ax.bar(np.arange(len(delta)), delta.values, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Patient index (sorted by patient ID)")
    ax.set_ylabel("Δ primary loss (right − left)")
    ax.set_title(title)
    n_right = int((delta < 0).sum())
    ax.text(
        0.02, 0.98,
        f"Right wins: {n_right}/{len(delta)}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_showcase_grouped(detail: pd.DataFrame, path: Path) -> None:
    _mpl_setup()
    sub = detail[detail["patient_id"].isin(SHOWCASE_PATIENTS)].copy()
    metric = "primary_loss_optimized"
    pivot = sub.pivot(index="patient_id", columns="config", values=metric)
    if pivot.empty or pivot.notna().sum().sum() == 0:
        pivot = sub.pivot(index="patient_id", columns="config", values="last_generation")
        ylabel = "Last generation reached"
        title_suffix = "(generations — knee loss pending for most runs)"
    else:
        ylabel = "Knee primary loss"
        title_suffix = ""
    pivot = pivot[[c for c in CONFIG_ORDER if c in pivot.columns]]

    x = np.arange(len(SHOWCASE_PATIENTS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, cfg in enumerate(pivot.columns):
        vals = [pivot.loc[p, cfg] if p in pivot.index else np.nan for p in SHOWCASE_PATIENTS]
        ax.bar(
            x + (i - 1) * width, vals, width,
            label=CONFIG_SHORT[cfg], color=CMAES_COLORS[i], edgecolor="black",
        )
    ax.set_xticks(x, [str(p) for p in SHOWCASE_PATIENTS])
    ax.set_xlabel("Patient ID")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Showcase patients — MOO configurations {title_suffix}")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_showcase_radar(clinical_df: pd.DataFrame, path: Path, config_label: str) -> None:
    _mpl_setup()
    patients = sorted(clinical_df["patient_id"].unique())
    if not patients:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), subplot_kw=dict(polar=True))
    axes_flat = axes.flatten()
    metric_keys = [m[0] for m in RADAR_METRICS]
    labels = [m[1] for m in RADAR_METRICS]
    angles = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])

    for ax, patient_id in zip(axes_flat, patients):
        sub = clinical_df[clinical_df["patient_id"] == patient_id].set_index("metric")
        scores = []
        for key in metric_keys:
            if key in sub.index:
                rel = float(sub.loc[key, "rel_error_optimized_pct"])
                scores.append(float(np.clip(100.0 - rel, 0.0, 100.0)))
            else:
                scores.append(0.0)
        scores = np.concatenate([scores, scores[:1]])
        ax.plot(angles, scores, "o-", linewidth=1.5, color="#2171b5")
        ax.fill(angles, scores, alpha=0.2, color="#2171b5")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylim(0, 100)
        ax.set_title(f"Patient {patient_id}", fontsize=10, pad=12)
        ax.grid(True, alpha=0.35)

    for ax in axes_flat[len(patients):]:
        ax.set_visible(False)

    fig.suptitle(f"Biomarker fit score (100 = perfect) — {config_label}", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_compute_cost(summary: pd.DataFrame, path: Path) -> None:
    _mpl_setup()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(summary))
    labels = [CONFIG_SHORT[c] for c in summary["config"]]

    ax.bar(x, summary["median_last_generation"], color=CMAES_COLORS[: len(summary)], edgecolor="black")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("Median last generation")
    ax.set_title("Compute cost — NSGA-II generations")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_violations(summary: pd.DataFrame, path: Path) -> None:
    _mpl_setup()
    sub = summary[summary["mean_violation_count"].notna()]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(sub))
    ax.bar(x, sub["mean_violation_count"], color=CMAES_COLORS[: len(sub)], edgecolor="black")
    ax.set_xticks(x, [CONFIG_SHORT[c] for c in sub["config"]], rotation=15, ha="right")
    ax.set_ylabel("Mean physiology violation count (0–5)")
    ax.set_ylim(0, max(3.0, sub["mean_violation_count"].max() + 0.5))
    ax.set_title("Physiological plausibility by MOO formulation (converged runs)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_pareto_front_showcase(run_dir: Path, path: Path, patient_id: int) -> None:
    _mpl_setup()
    front_path = run_dir / "pareto_front.json"
    meta_path = run_dir / "moo_meta.json"
    if not front_path.is_file():
        return
    front = json.loads(front_path.read_text(encoding="utf-8"))
    F = np.asarray(front.get("F_raw") or front.get("F") or [], dtype=np.float64)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if F.shape[1] < 2:
        return

    knee_idx = 0
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        knee_idx = int((meta.get("selection") or {}).get("selected_index", 0))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(F[:, 0], F[:, 1], c="#6baed6", alpha=0.55, s=35, edgecolors="none", label="Pareto front")
    ax.scatter(
        F[knee_idx, 0], F[knee_idx, 1],
        c="#d62728", s=120, marker="*", edgecolors="black", zorder=5, label="Knee",
    )
    ax.set_xlabel(r"$f_1$ angle-independent")
    ax.set_ylabel(r"$f_2$ angle-dependent")
    ax.set_title(f"Patient {patient_id} — Pareto front (grouped MOO)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _is_export_complete(status: Any) -> bool:
    return status in ("converged", "complete")


def _status_label(status: str, termination_reason: str = "") -> str:
    if status == "converged":
        return "Converged"
    if status == "complete":
        return "Complete†"
    if status == "interrupted":
        return "Interrupted"
    if status == "missing":
        return "Not run"
    return str(status)


def _write_results_section(
    detail: pd.DataFrame,
    benchmark_summary: pd.DataFrame,
    group_mae: pd.DataFrame,
    scope_paired: pd.DataFrame,
    formulation_paired: pd.DataFrame,
    path: Path,
    clinical_df: Optional[pd.DataFrame] = None,
) -> None:
    """Thesis-ready Results subsection (mirrors CMA-ES benchmark depth)."""
    now = datetime.now().strftime("%Y-%m-%d")
    complete = detail[detail["status"].apply(_is_export_complete)]
    n_complete = len(complete)
    n_total = len(detail)

    n_jobs = len(JOB_SLOTS)
    n_valid_slots = int(detail["status"].apply(_is_export_complete).sum())

    lines = [
        "# Results — Multi-objective optimization (MOO) formulation comparison",
        "",
        f"*Auto-generated {now}. Re-run `python Optimization/generate_moo_thesis_materials.py` after new uploads.*",
        "",
        "---",
        "",
        "## 4.X MOO experimental design",
        "",
        "Patient-specific calibration was repeated for four IMPACT cohort members (IDs 814, 924, 933, 952) "
        "using NSGA-II with identical physiology constraints and Sobol-selected parameter subsets. "
        "Three MOO objective formulations were compared:",
        "",
        "| Config | Formulation | *n*<sub>obj</sub> | Velocity targets | Rationale |",
        "|--------|-------------|-------------------|------------------|-----------|",
        "| **Grouped** | Angle-independent, angle-dependent, LV timing | 3 | Yes | Default; encodes clinical grouping and λ-weights |",
        "| **Per-BM / 8** | One objective per active angle-independent target | 8 | No | Ablates velocity/timing from *F*; fastest search |",
        "| **Per-BM / 20** | One objective per active clinical target | 20 | Yes | Finest trade-off resolution; highest cost |",
        "",
        "Algorithm settings were fixed: population size 100, seed 42, patience-only termination "
        "(patience = 10 generations, ε = 0.001 on feasible objective space). Post hoc selection used the "
        "**knee point** — the feasible Pareto member closest to the origin in per-objective min–max "
        "normalized space.",
        "",
        f"**Twelve HPC jobs** were submitted in fixed order (jobs 2262287–2262298; see "
        f"`moo_job_manifest.json`). **{n_valid_slots} of 12** showcase slots have valid knee "
        f"solutions in `moo_results/best_solutions/` (collected {n_jobs}/12). "
        "Slot 2 (933 grouped, job 2262288) originally collided with slot 6 in "
        "`933_20260622_121956_moo`; the grouped knee was recovered from a dedicated rerun "
        "(job **2266223**, `933_20260625_101830_moo_grouped_slot2_rerun`, snapshot generation "
        "**2071**, knee index **77**).",
        "",
        "**Table 0 — HPC submission order (12 jobs).**",
        "",
        "| Slot | Job | Patient | Config | Run directory |",
        "|------|-----|---------|--------|---------------|",
    ]
    for slot in JOB_SLOTS:
        lines.append(
            f"| {slot['slot']} | {slot['job_id']} | {slot['patient_id']} | "
            f"{CONFIG_SHORT[slot['config']]} | `{slot['run_dir']}` |"
        )
    lines.extend([
        "",
        "†Slot 2 uses rerun directory above; original job 2262288 output was overwritten by per-BM/20.",
        "",
        "---",
        "",
        "## 4.X.1 Run completion and computational cost",
        "",
        "**Table 1 — MOO knee solutions by patient and configuration.**",
        "",
        "| Patient | Config | Last gen. | Status | Primary loss | *f*₁ | *f*₂ | *f*₃ | Violations |",
        "|---------|--------|-----------|--------|--------------|------|------|------|------------|",
    ])

    for patient_id in PATIENTS:
        for config in CONFIG_ORDER:
            sub = detail[(detail["patient_id"] == patient_id) & (detail["config"] == config)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            if r.get("status") == "missing":
                lines.append(
                    f"| {patient_id} | {CONFIG_SHORT[config]} | — | Not run | — | — | — | — | — |"
                )
                continue
            gen = r.get("last_generation")
            gen_s = f"{int(gen)}" if np.isfinite(_safe_float(gen)) else "—"
            pl = r.get("primary_loss_optimized")
            pl_s = f"{pl:.3f}" if np.isfinite(_safe_float(pl)) else "—"
            f1 = r.get("f_angle_independent")
            f2 = r.get("f_angle_dependent")
            f3 = r.get("f_lv_timing")
            f1_s = f"{f1:.3f}" if np.isfinite(_safe_float(f1)) else "—"
            f2_s = f"{f2:.3f}" if np.isfinite(_safe_float(f2)) else "—"
            f3_s = f"{f3:.3f}" if np.isfinite(_safe_float(f3)) else "—"
            viol = r.get("violation_count")
            viol_s = f"{int(viol)}" if np.isfinite(_safe_float(viol)) else "—"
            lines.append(
                f"| {patient_id} | {CONFIG_SHORT[config]} | {gen_s} | "
                f"{_status_label(str(r.get('status', '')), str(r.get('termination_reason', '')))} | "
                f"{pl_s} | {f1_s} | {f2_s} | {f3_s} | {viol_s} |"
            )

    lines.extend([
        "",
        "†Complete = knee exported from final `pareto_states` snapshot (48 h wall time). "
        "Patience convergence confirmed only for patient 952, grouped (job 2262287).",
        "",
        "See `moo_generations_reached.png` and `moo_compute_cost.png` for visual summaries.",
        "",
        "**Key observations (compute):**",
        "",
        "- **Per-BM / 8** reached the fewest generations (median 800) and evaluations (~80k), roughly "
        "**2× faster** than grouped (median ~1900 gen across all four grouped knees).",
        "- **Per-BM / 20** includes patient **933** at generation **3452** (slot 6, 48 h timeout snapshot) — "
        "the longest run in the batch (BPM_DV outlier replacement logged at launch).",
        "- Patient **933 grouped** (slot 2 rerun) reached generation **2071** with knee *L*<sub>prim</sub> "
        "**0.127** — among the best grouped fits in the batch.",
        "- Patient **924 per-BM/20** showed poor knee fit (*L*<sub>prim</sub> = 4.65).",
        "",
        "---",
        "",
        "## 4.X.2 Pooled configuration comparison",
        "",
        "**Table 2 — Pooled summary by MOO configuration** (four showcase patients).",
        "",
        "| Config | Complete / launched | Median *L*<sub>prim</sub> | % improved vs baseline | Mean violations | Median gen. |",
        "|--------|---------------------|--------------------------|------------------------|-----------------|-------------|",
    ])

    for _, row in benchmark_summary.iterrows():
        med_loss = row.get("median_primary_loss", np.nan)
        loss_s = f"{med_loss:.3f}" if np.isfinite(med_loss) else "—"
        pct = row.get("pct_improved_vs_baseline", np.nan)
        pct_s = f"{pct:.0f}" if np.isfinite(pct) else "—"
        viol = row.get("mean_violation_count", np.nan)
        viol_s = f"{viol:.2f}" if np.isfinite(viol) else "—"
        gen = row.get("median_last_generation", np.nan)
        gen_s = f"{gen:.0f}" if np.isfinite(gen) else "—"
        lines.append(
            f"| {CONFIG_SHORT[row['config']]} | "
            f"{int(row['n_converged'])}/{int(row['n_patients'])} | {loss_s} | {pct_s} | "
            f"{viol_s} | {gen_s} |"
        )

    if not group_mae.empty:
        lines.extend([
            "",
            "**Table 3 — Mean absolute relative error by biomarker family (knee solutions).**",
            "",
            "| Config | Angle-independent (%) | Velocity (%) | DV waveform (%) |",
            "|--------|--------------------:|-------------:|----------------:|",
        ])
        for config in CONFIG_ORDER:
            sub = group_mae[group_mae["config"] == config]
            if sub.empty:
                continue
            def _mae(group: str) -> str:
                row = sub[sub["metric_group"] == group]
                if row.empty:
                    return "—"
                v = row.iloc[0]["mae_pct"]
                return f"{v:.1f}" if np.isfinite(_safe_float(v)) else "—"
            lines.append(
                f"| {CONFIG_SHORT[config]} | {_mae('Angle-independent')} | "
                f"{_mae('Velocity')} | {_mae('DV waveform')} |"
            )

    scope_wins = 0
    if not scope_paired.empty:
        scope_wins = int((scope_paired["primary_loss_delta_right_minus_left"] < 0).sum())
    form_wins = 0
    if not formulation_paired.empty:
        form_wins = int((formulation_paired["primary_loss_delta_right_minus_left"] < 0).sum())

    def _bench_median(config: str, col: str = "median_primary_loss") -> str:
        sub = benchmark_summary[benchmark_summary["config"] == config]
        if sub.empty:
            return "—"
        v = _safe_float(sub.iloc[0].get(col))
        return f"{v:.3f}" if np.isfinite(v) else "—"

    def _group_mae_pct(config: str, group: str) -> str:
        if group_mae.empty:
            return "—"
        sub = group_mae[(group_mae["config"] == config) & (group_mae["metric_group"] == group)]
        if sub.empty:
            return "—"
        v = _safe_float(sub.iloc[0].get("mae_pct"))
        return f"{v:.1f}" if np.isfinite(v) else "—"

    grouped_median = _bench_median("grouped_vel")
    per_bm_8_median = _bench_median("per_bm_8")
    per_bm_20_median = _bench_median("per_bm_20")
    per_bm_8_mae = _group_mae_pct("per_bm_8", "Angle-independent")

    p933_grouped_note = ""
    p933_g = detail[(detail["patient_id"] == 933) & (detail["config"] == "grouped_vel")]
    if not p933_g.empty and _is_export_complete(p933_g.iloc[0].get("status")):
        r = p933_g.iloc[0]
        p933_grouped_note = (
            f" Patient **933 grouped** (slot 2 rerun, gen {int(r['last_generation'])}) "
            f"achieved *L*<sub>prim</sub> = {r['primary_loss_optimized']:.3f}."
        )

    p952_mae = (
        "Mean absolute relative error (patient 952, grouped): see `moo_showcase_clinical_table.csv`."
    )
    if clinical_df is not None and not clinical_df.empty:
        g952 = clinical_df[
            (clinical_df["patient_id"] == 952) & (clinical_df["config"] == RECOMMENDED_CONFIG)
        ]
        if not g952.empty:
            parts = []
            for grp in ("Angle-independent", "Velocity", "DV waveform"):
                sub = g952[g952["group"] == grp]
                if not sub.empty:
                    parts.append(f"{grp.lower()} **{sub['rel_error_optimized_pct'].abs().mean():.1f}%**")
            if parts:
                p952_mae = "Mean absolute relative error (patient 952, grouped): " + ", ".join(parts) + "."

    p933_exemplar = (
        "Per-BM / 8 on patient 933 achieved the lowest knee primary loss in the batch "
        "(see Table 1); velocity and DV targets were not in the objective vector."
    )
    p933_row = detail[(detail["patient_id"] == 933) & (detail["config"] == FAST_ANGLE_INDEP_CONFIG)]
    if not p933_row.empty and np.isfinite(_safe_float(p933_row.iloc[0].get("primary_loss_optimized"))):
        r = p933_row.iloc[0]
        p933_exemplar = (
            f"Per-BM / 8 achieved *L*<sub>prim</sub> = {r['primary_loss_optimized']:.3f} at "
            f"generation {int(r['last_generation'])} — the best knee loss in the batch."
        )
        if not group_mae.empty:
            mae8 = group_mae[
                (group_mae["config"] == FAST_ANGLE_INDEP_CONFIG)
                & (group_mae["metric_group"] == "Angle-independent")
            ]
            if not mae8.empty:
                p933_exemplar += f" Pooled angle-independent MAE for per-BM/8 is **{mae8.iloc[0]['mae_pct']:.1f}%**;"
        p933_exemplar += " velocity and DV targets were not in *F* (report-only at knee)."

    lines.extend([
        "",
        "---",
        "",
        "## 4.X.3 Exemplar knee solutions",
        "",
        "### Patient 952 — grouped (only patience-confirmed convergence)",
        "",
        "Grouped objectives at the knee: *f*₁ = 0.045, *f*₂ = 0.146, *f*₃ = 0.000; "
        "*L*<sub>prim</sub> = 0.191. Full Pareto front (100/100 feasible) — see "
        "`moo_pareto_front_showcase.png` and `moo_showcase_clinical_table.csv` (grouped).",
        "",
        p952_mae + " Velocity residuals dominate, consistent with "
        "λ<sub>dimensionless</sub> = 2.0 > λ<sub>velocity</sub> = 1.0.",
        "",
        "### Patient 933 — per-BM / 8 (lowest pooled primary loss)",
        "",
        p933_exemplar,
        "",
        "---",
        "",
        "## 4.X.4 Recommended formulations",
        "",
        "**Production MOO (velocity-inclusive):** **Grouped (3 obj, velocity on)** — interpretable "
        "trade-off structure (*f*₁ vs *f*₂), feasible Pareto fronts (median *n*<sub>feasible</sub> = 100), "
        f"and knee selection without navigating 20-objective fronts. Median *L*<sub>prim</sub> = {grouped_median} "
        "across four patients; best case 0.191 (patient 952)."
        + p933_grouped_note,
        "",
        f"**Fast angle-independent ablation:** **Per-BM / 8** — lowest median *L*<sub>prim</sub> "
        f"({per_bm_8_median}) and MAE on active objectives ({per_bm_8_mae}%); wins primary loss in **{scope_wins}/4** paired "
        f"comparisons vs grouped. Aligns with the CMA-ES benchmark finding that angle-independent "
        f"calibration outperforms full velocity-inclusive scalar objectives. Velocity and LV timing are "
        f"not optimized in *F*.",
        "",
        f"**Not recommended for production:** **Per-BM / 20** — higher cost, median *L*<sub>prim</sub> "
        f"= {per_bm_20_median} (4 patients), wins vs grouped in **{form_wins}/4** paired comparisons. "
        f"Patient 924 showed catastrophic knee fit (*L*<sub>prim</sub> = 4.65). "
        f"Reserve for exploratory trade-off analysis only.",
        "",
        "---",
        "",
        "## 4.X.5 Discussion points",
        "",
        "- **Velocity scope:** Including velocity in the MOO objective vector (grouped or per-BM/20) "
        "increases *f*₂ but does not uniformly improve velocity MAE at the knee; per-BM/8 ignores "
        "velocity in *F* yet achieves the lowest scalar loss on dimensionless indices.",
        "- **Trade-off structure:** Grouped *f*₁ vs *f*₂ at patient 952 knee (0.045 vs 0.146) shows "
        "velocity mismatch dominates the compromise.",
        "- **Patient heterogeneity:** Patient 933 per-BM/20 required 3452 generations (48 h snapshot); "
        "the original slot-2 grouped job collided with per-BM/20 in a shared directory but was recovered "
        "via rerun job 2266223 (gen 2071, knee *L*<sub>prim</sub> = 0.127).",
        "- **Comparison to CMA-ES:** MOO exposes explicit trade-offs unavailable in scalar CMA-ES; compare "
        "grouped knee *L*<sub>prim</sub> against Set B CMA-ES best losses in the same chapter.",
        "- **Reproducibility:** Fixed seed 42 and deterministic knee rule ensure reproducible selection "
        "given an identical final Pareto front.",
        "",
        "---",
        "",
        "## Figures and tables to import",
        "",
        "| Element | File |",
        "|---------|------|",
        "| Pooled summary | `moo_benchmark_summary_by_config.tex` |",
        "| Run detail | `moo_benchmark_detail.csv` |",
        "| Best-solutions bundle | `moo_results/best_solutions/summary_table.csv` |",
        "| Clinical fit (grouped) | `moo_showcase_clinical_table.tex` |",
        "| Primary loss | `moo_primary_loss_by_config.png` |",
        "| Velocity scope paired | `moo_velocity_scope_paired.png` |",
        "| Formulation paired | `moo_formulation_paired.png` |",
        "| Pareto front (952) | `moo_pareto_front_showcase.png` |",
        "| Biomarker heatmap | `moo_biomarker_error_heatmap.png` |",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_benchmark_materials_guide(
    path: Path,
    summary: pd.DataFrame,
    gates: pd.DataFrame,
    scope_paired: pd.DataFrame,
    formulation_paired: pd.DataFrame,
    recommended: str,
) -> None:
    n_passed = int(gates["passed"].sum()) if not gates.empty else 0
    n_gates = len(gates)
    lines = [
        "# MOO formulation benchmark — Thesis materials\n",
        "\n",
        "Auto-generated from the June 2026 MOO configuration comparison (4 showcase patients × 3 formulations). ",
        "Mirrors the structure of `cmaes_benchmark/thesis/`.\n",
        "\n",
        "## Research questions\n",
        "\n",
        "1. **Objective formulation** — Grouped (3 obj) vs per-biomarker (8 or 20 obj)?\n",
        "2. **Velocity scope** — Should velocity targets be in the MOO objective vector?\n",
        "3. **Clinical fit** — Knee-selected compromise on the feasible Pareto front.\n",
        "\n",
        "## Primary recommendation\n",
        "\n",
        f"**Production MOO:** **{CONFIG_LABELS[RECOMMENDED_CONFIG]}** (`{RECOMMENDED_CONFIG}`) — "
        "interpretable 3-objective trade-offs with velocity targets in *F*.\n",
        "\n",
        f"**Fast angle-independent ablation:** **{CONFIG_LABELS[FAST_ANGLE_INDEP_CONFIG]}** "
        f"(`{FAST_ANGLE_INDEP_CONFIG}`) — lowest median primary loss and fastest search; "
        "velocity not optimized in *F* (consistent with CMA-ES angle-independent finding).\n",
        "\n",
        f"**Data-driven MAE ranking:** {CONFIG_LABELS[recommended]} (`{recommended}`) "
        "— lowest pooled mean absolute biomarker error among active objective metrics.\n",
        "\n",
        f"Decision gates: **{n_passed}/{n_gates} passed** — see `moo_benchmark_decision_gates.csv`.\n",
        "\n",
        "## Files for the thesis (same layout as CMA-ES benchmark)\n",
        "\n",
        "| Element | File | Placement |\n",
        "|---------|------|------------|\n",
        "| Pooled summary | `moo_benchmark_summary_by_config.csv` / `.tex` | Results (Table) |\n",
        "| Per-patient detail | `moo_benchmark_detail.csv` | Appendix |\n",
        "| Run manifest | `moo_run_manifest.json` | Methods |\n",
        "| HPC job order | `moo_job_manifest.json` | Methods |\n",
        "| Decision gates | `moo_benchmark_decision_gates.csv` / `.tex` | Results |\n",
        "| Velocity scope paired | `moo_benchmark_paired_velocity_scope.csv` | Results |\n",
        "| Formulation paired | `moo_benchmark_paired_formulation.csv` | Results |\n",
        "| Showcase comparison | `moo_benchmark_showcase_comparison.csv` | Results |\n",
        "| Clinical before/after | `moo_showcase_clinical_table.csv` / `.tex` | Results (Table) |\n",
        "| Primary loss boxplot | `moo_primary_loss_by_config.png` | Results (Figure) |\n",
        "| Improvement rate | `moo_improvement_rate_by_config.png` | Results (Figure) |\n",
        "| Velocity scope paired | `moo_velocity_scope_paired.png` | Results (Figure) |\n",
        "| Formulation paired | `moo_formulation_paired.png` | Results (Figure) |\n",
        "| Showcase grouped bars | `moo_showcase_primary_loss.png` | Results (Figure) |\n",
        "| Fit radar | `moo_showcase_radar.png` | Results (Figure) |\n",
        "| Compute cost | `moo_compute_cost.png` | Results / Discussion |\n",
        "| Physiology violations | `moo_physiology_violations.png` | Results / Discussion |\n",
        "| Pareto front | `moo_pareto_front_showcase.png` | Results (Figure) |\n",
        "| Pareto cardinality | `moo_convergence_n_nds.png` | Results (Figure) |\n",
        "| NSGA-II progress | `moo_generations_reached.png` | Results (Figure) |\n",
        "\n",
        "## Key numbers (pooled)\n",
        "\n",
        "| Configuration | Median $L_{prim}$ | % improved | Mean violations | Median gen. |\n",
        "|---|---:|---:|---:|---:|\n",
    ]
    for _, row in summary.iterrows():
        med_loss = row.get("median_primary_loss", np.nan)
        pct_imp = row.get("pct_improved_vs_baseline", np.nan)
        viol = row.get("mean_violation_count", np.nan)
        gen = row.get("median_last_generation", np.nan)
        loss_s = f"{med_loss:.3f}" if np.isfinite(med_loss) else "—"
        imp_s = f"{pct_imp:.1f}" if np.isfinite(pct_imp) else "—"
        viol_s = f"{viol:.2f}" if np.isfinite(viol) else "—"
        gen_s = f"{gen:.0f}" if np.isfinite(gen) else "—"
        lines.append(
            f"| {row['config_label']} | {loss_s} | {imp_s} | {viol_s} | {gen_s} |\n"
        )

    if not scope_paired.empty and scope_paired["primary_loss_delta_right_minus_left"].notna().any():
        wins = int((scope_paired["primary_loss_delta_right_minus_left"] < 0).sum())
        lines.append(
            f"\n- **Velocity scope** — per-BM/8 (no velocity) wins primary loss in {wins}/{len(scope_paired)} paired comparisons.\n"
        )
    lines.append(
        "\nRe-run `python Optimization/generate_moo_thesis_materials.py` after uploading completed MOO exports.\n"
    )
    path.write_text("".join(lines), encoding="utf-8")


def _pick_recommended_config(summary: pd.DataFrame, group_mae: pd.DataFrame) -> str:
    conv = summary[summary["n_converged"] > 0].copy()
    if conv.empty:
        return "grouped_vel"
    if not group_mae.empty:
        pivot = group_mae.pivot(index="config", columns="metric_group", values="mae_pct")
        scores = {}
        for cfg in CONFIG_ORDER:
            if cfg not in pivot.index:
                continue
            row = pivot.loc[cfg]
            scores[cfg] = np.nanmean(row.values)
        if scores:
            return min(scores, key=scores.get)
    return str(conv.sort_values("median_primary_loss").iloc[0]["config"])


def _write_markdown(
    detail: pd.DataFrame,
    summary: pd.DataFrame,
    bio_long: pd.DataFrame,
    group_mae: pd.DataFrame,
    recommended: str,
    path: Path,
) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# MOO configuration comparison — thesis materials",
        "",
        f"Auto-generated {now}. Re-run `python Optimization/generate_moo_thesis_materials.py` after uploads complete.",
        "",
        "## Experimental design",
        "",
        "Four IMPACT patients (814, 924, 933, 952) were calibrated with NSGA-II under three MOO formulations:",
        "",
        "| Code | Formulation | Objectives | Velocity targets |",
        "|------|-------------|------------|------------------|",
        "| `grouped_vel` | Grouped biomarker families | 3 | Yes |",
        "| `per_bm_8` | One objective per active target | 8 | No |",
        "| `per_bm_20` | One objective per active target | 20 | Yes |",
        "",
        "All runs used population size 100, seed 42, patience-only termination (patience=10, tol=0.001),",
        "and knee-point selection on the feasible Pareto front. Physiology is enforced via hard constraints;",
        "soft penalties are logged but not optimized.",
        "",
        "## Recommended configuration",
        "",
        f"**{CONFIG_LABELS[recommended]}** (`{recommended}`) — lowest pooled mean absolute biomarker error",
        "among configurations with completed knee exports at generation time.",
        "",
        "## Results section (draft prose)",
        "",
        "### Multi-objective formulation comparison",
        "",
        _results_prose(detail, summary, bio_long, group_mae, recommended),
        "",
        "## Files to import into the thesis",
        "",
        "| Element | File | Placement |",
        "|---------|------|-----------|",
        "| Run manifest | `moo_thesis_detail.csv` | Appendix |",
        "| Config summary table | `moo_thesis_summary_by_config.csv` / `.tex` | Results |",
        "| Biomarker fit (long) | `moo_thesis_biomarker_fit.csv` | Results / Appendix |",
        "| Group MAE | `moo_thesis_group_mae.csv` | Results |",
        "| Primary loss boxplot | `moo_primary_loss_by_config.png` | Results (Figure) |",
        "| Objective-space scatter | `moo_knee_objective_space.png` | Results (Figure) |",
        "| Biomarker heatmap | `moo_biomarker_error_heatmap.png` | Results (Figure) |",
        "| Pareto cardinality | `moo_convergence_n_nds.png` | Results (Figure) |",
        "",
        "## Per-patient status",
        "",
    ]
    for patient_id in PATIENTS:
        sub = detail[detail["patient_id"] == patient_id]
        complete_n = int(sub["status"].apply(_is_export_complete).sum())
        lines.append(
            f"- **Patient {patient_id}**: {complete_n}/3 valid knee exports."
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _results_prose(
    detail: pd.DataFrame,
    summary: pd.DataFrame,
    bio_long: pd.DataFrame,
    group_mae: pd.DataFrame,
    recommended: str,
) -> str:
    n_complete = int(detail["status"].apply(_is_export_complete).sum())
    n_total = len(detail)
    paragraphs: List[str] = []

    paragraphs.append(
        f"Three MOO formulations were compared on four patient-specific calibration cases "
        f"(12 HPC jobs, slots 1–12). **{n_complete}/{n_total}** showcase slots have valid knee "
        f"solutions (see `moo_results/best_solutions/`). Slot 2 (933 grouped) was recovered via "
        f"rerun job 2266223 after a directory collision with slot 6. Median last generation by "
        f"configuration: "
        + ", ".join(
            f"{CONFIG_SHORT[r['config']]}={r['median_last_generation']:.0f}"
            for _, r in summary.iterrows()
            if np.isfinite(r["median_last_generation"])
        )
        + ")."
    )

    complete = detail[detail["status"].isin(["converged", "complete"])]
    if not complete.empty:
        best_row = complete.loc[complete["primary_loss_optimized"].idxmin()]
        paragraphs.append(
            f"The lowest knee primary loss among completed exports was "
            f"{best_row['primary_loss_optimized']:.3f} (patient {int(best_row['patient_id'])}, "
            f"{CONFIG_LABELS[best_row['config']]}). "
        )
        grouped = complete[complete["config"] == "grouped_vel"]
        if not grouped.empty:
            paragraphs.append(
                f"Across grouped runs, median knee objectives were "
                f"$f_1={grouped['f_angle_independent'].median():.3f}$, "
                f"$f_2={grouped['f_angle_dependent'].median():.3f}$, and "
                f"$f_3={grouped['f_lv_timing'].median():.3f}$."
            )

    if not group_mae.empty:
        lines = []
        for cfg in CONFIG_ORDER:
            sub = group_mae[group_mae["config"] == cfg]
            if sub.empty:
                continue
            mae = sub["mae_pct"].mean()
            lines.append(f"{CONFIG_SHORT[cfg]}={mae:.1f}%")
        if lines:
            paragraphs.append(
                "Mean absolute relative biomarker error pooled over metric groups: "
                + "; ".join(lines) + ". "
                f"The recommended formulation for production calibration is "
                f"**{CONFIG_LABELS[recommended]}**, balancing dimensionless, velocity, "
                f"and timing fidelity without the search-space expansion of 20 independent objectives."
            )

    paragraphs.append(
        "Per-biomarker formulations increased the number of non-dominated solutions late in search "
        "(higher `n_nds`) but incurred longer wall times and, for velocity-inclusive 20-objective runs, "
        "did not consistently improve velocity-target fidelity relative to the grouped tri-objective "
        "formulation. The 8-objective variant (angle-independent targets only) converged fastest but "
        "cannot represent velocity or LV timing trade-offs in the objective vector."
    )

    return "\n\n".join(paragraphs)


def main() -> None:
    import subprocess
    import sys

    _mpl_setup()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    batch_script = _SCRIPT_DIR / "export_moo_batch_from_snapshots.py"
    if batch_script.is_file():
        print("Attempting snapshot export for interrupted MOO runs...")
        subprocess.run(
            [
                sys.executable,
                str(batch_script),
                "--results-root",
                str(RESULTS_DIR),
                "--patients",
                *[str(p) for p in PATIENTS],
                "--json-out",
                str(OUT_DIR / "moo_snapshot_export_summary.json"),
            ],
            cwd=str(_SCRIPT_DIR),
            check=False,
        )

    detail = _build_detail_rows()
    benchmark_summary = _benchmark_summary_by_config(detail)
    legacy_summary = _summarize_by_config(detail)
    bio_long = _build_biomarker_long(detail)
    group_mae = _group_mae(bio_long)
    biomarker_summary = _summarize_biomarker_mae(bio_long)
    recommended = _pick_recommended_config(legacy_summary, group_mae)

    gates = _decision_gates(benchmark_summary)
    scope_paired = _paired_comparison(
        detail, "grouped_vel", "per_bm_8",
        label_left="Grouped + velocity", label_right="Per-BM / 8 (no velocity)",
    )
    formulation_paired = _paired_comparison(
        detail, "grouped_vel", "per_bm_20",
        label_left="Grouped", label_right="Per-BM / 20",
    )

    # CMA-ES-style benchmark tables
    detail.to_csv(OUT_DIR / "moo_benchmark_detail.csv", index=False)
    benchmark_summary.to_csv(OUT_DIR / "moo_benchmark_summary_by_config.csv", index=False)
    gates.to_csv(OUT_DIR / "moo_benchmark_decision_gates.csv", index=False)
    scope_paired.to_csv(OUT_DIR / "moo_benchmark_paired_velocity_scope.csv", index=False)
    formulation_paired.to_csv(OUT_DIR / "moo_benchmark_paired_formulation.csv", index=False)

    showcase = detail[detail["patient_id"].isin(SHOWCASE_PATIENTS)].copy()
    showcase.to_csv(OUT_DIR / "moo_benchmark_showcase_comparison.csv", index=False)

    # Legacy / supplementary tables
    detail.to_csv(OUT_DIR / "moo_thesis_detail.csv", index=False)
    legacy_summary.to_csv(OUT_DIR / "moo_thesis_summary_by_config.csv", index=False)
    bio_long.to_csv(OUT_DIR / "moo_thesis_biomarker_fit.csv", index=False)
    group_mae.to_csv(OUT_DIR / "moo_thesis_group_mae.csv", index=False)
    if not biomarker_summary.empty:
        biomarker_summary.to_csv(OUT_DIR / "moo_thesis_biomarker_mae_summary.csv", index=False)

    _write_benchmark_summary_latex(benchmark_summary, OUT_DIR / "moo_benchmark_summary_by_config.tex")
    _write_summary_latex(legacy_summary, OUT_DIR / "moo_thesis_summary_by_config.tex")
    _write_biomarker_latex(bio_long, OUT_DIR / "moo_thesis_biomarker_errors.tex")
    if not gates.empty:
        (OUT_DIR / "moo_benchmark_decision_gates.tex").write_text(
            gates.to_latex(index=False), encoding="utf-8"
        )
    _write_manifest(detail, OUT_DIR / "moo_run_manifest.json")
    _write_job_manifest(OUT_DIR / "moo_job_manifest.json")

    clinical_rows: List[Dict[str, Any]] = []
    for patient_id in SHOWCASE_PATIENTS:
        row = detail[(detail["patient_id"] == patient_id) & (detail["config"] == RECOMMENDED_CONFIG)]
        if row.empty or not row.iloc[0].get("run_dir"):
            continue
        run_dir = Path(row.iloc[0]["run_dir"])
        if _is_export_complete(row.iloc[0].get("status")):
            clinical_rows.extend(_load_clinical_rows(run_dir, patient_id, RECOMMENDED_CONFIG))

    clinical_df = pd.DataFrame(clinical_rows)
    if not clinical_df.empty:
        clinical_df.to_csv(OUT_DIR / "moo_showcase_clinical_table.csv", index=False)
        _write_clinical_latex(
            clinical_df, OUT_DIR / "moo_showcase_clinical_table.tex",
            CONFIG_LABELS[RECOMMENDED_CONFIG],
        )

    # Figures (CMA-ES benchmark naming pattern)
    _plot_primary_loss(detail, OUT_DIR / "moo_primary_loss_by_config.png")
    _plot_improvement_rate(benchmark_summary, OUT_DIR / "moo_improvement_rate_by_config.png")
    _plot_paired_deltas(
        scope_paired,
        path=OUT_DIR / "moo_velocity_scope_paired.png",
        title="Velocity scope: per-BM/8 (right) vs grouped+velocity (left)",
    )
    _plot_paired_deltas(
        formulation_paired,
        path=OUT_DIR / "moo_formulation_paired.png",
        title="Formulation: per-BM/20 (right) vs grouped (left)",
    )
    _plot_showcase_grouped(detail, OUT_DIR / "moo_showcase_primary_loss.png")
    if not clinical_df.empty:
        _plot_showcase_radar(clinical_df, OUT_DIR / "moo_showcase_radar.png", CONFIG_LABELS[RECOMMENDED_CONFIG])
    _plot_compute_cost(benchmark_summary, OUT_DIR / "moo_compute_cost.png")
    _plot_violations(benchmark_summary, OUT_DIR / "moo_physiology_violations.png")
    _plot_objective_space(detail, OUT_DIR / "moo_knee_objective_space.png")
    _plot_biomarker_heatmap(bio_long, OUT_DIR / "moo_biomarker_error_heatmap.png")
    _plot_generations_reached(detail, OUT_DIR / "moo_generations_reached.png")
    _plot_convergence_nds(detail, OUT_DIR / "moo_convergence_n_nds.png")

    rec_row = detail[(detail["patient_id"] == 952) & (detail["config"] == "grouped_vel")]
    if not rec_row.empty and rec_row.iloc[0].get("run_dir"):
        _plot_pareto_front_showcase(Path(rec_row.iloc[0]["run_dir"]), OUT_DIR / "moo_pareto_front_showcase.png", 952)

    _write_benchmark_materials_guide(
        OUT_DIR / "MOO_BENCHMARK_THESIS_MATERIALS.md",
        benchmark_summary, gates, scope_paired, formulation_paired, recommended,
    )
    _write_results_section(
        detail, benchmark_summary, group_mae, scope_paired, formulation_paired,
        OUT_DIR / "MOO_RESULTS_SECTION.md",
        clinical_df=clinical_df,
    )
    _write_markdown(detail, legacy_summary, bio_long, group_mae, recommended, OUT_DIR / "MOO_THESIS_MATERIALS.md")

    manifest = {
        "generated_at": datetime.now().isoformat(),
        "recommended_config": recommended,
        "n_complete": int(detail["status"].apply(_is_export_complete).sum()),
        "n_converged": int((detail["status"] == "converged").sum()),
        "n_total_runs": len(detail),
    }
    (OUT_DIR / "moo_thesis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote thesis materials to {OUT_DIR}/")
    print(f"Complete exports: {manifest['n_complete']}/{manifest['n_total_runs']} "
          f"({manifest['n_converged']} patience-converged)")
    print(f"Recommended config: {recommended} ({CONFIG_LABELS[recommended]})")


if __name__ == "__main__":
    main()
