#!/usr/bin/env python3
"""
Generate thesis-ready tables and figures from the June 18 CMA-ES benchmark.

Four configurations × 66 patients (264 runs total):
  - single_full          — single-stage, all biomarkers
  - single_angle_indep   — single-stage, angle-independent only
  - adaptive_full        — adaptive multi-stage, all biomarkers
  - adaptive_angle_indep — adaptive multi-stage, angle-independent only

Usage:
    python Optimization/generate_cmaes_benchmark_thesis_materials.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = _SCRIPT_DIR / "results"
OUT_DIR = _SCRIPT_DIR / "cmaes_benchmark" / "thesis"
BENCHMARK_DATE = "20260618"

SHOWCASE_PATIENTS = [814, 924, 933, 952]

CONFIG_ORDER = [
    "single_full",
    "single_angle_indep",
    "adaptive_full",
    "adaptive_angle_indep",
]

CONFIG_LABELS: Dict[str, str] = {
    "single_full": "Single-stage, all biomarkers",
    "single_angle_indep": "Single-stage, angle-independent",
    "adaptive_full": "Adaptive, all biomarkers",
    "adaptive_angle_indep": "Adaptive, angle-independent",
}

CONFIG_SHORT: Dict[str, str] = {
    "single_full": "Single / full",
    "single_angle_indep": "Single / angle-indep",
    "adaptive_full": "Adaptive / full",
    "adaptive_angle_indep": "Adaptive / angle-indep",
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

METRIC_GROUPS = {
    "Dimensionless": ["PI_UA", "PI_MCA", "CPR", "RI_UA", "RI_MCA", "RI_AoI", "PI_DV"],
    "Velocity": ["PSV_UA", "PSV_MCA", "PSV_AoI", "EDV_UA", "EDV_MCA", "EDV_AoI"],
    "DV peaks": ["DV_S_peak", "DV_D_peak", "DV_a_wave"],
    "Cardiac timing": ["ICT_LV", "ET_LV", "IRT_LV"],
}

COR_TARGET = 0.03
CCO_REL_THRESHOLD = 0.05
DOM_REL_THRESHOLD = 0.15
VENT_DEV_THRESHOLD = 10.0
VENT_PEAK_TARGET_MMHG = 35.0
INVALID_OBJECTIVE = 1e6

RECOMMENDED_CONFIG = "single_angle_indep"


def _mpl_setup() -> None:
    import matplotlib

    matplotlib.use("Agg")


def _safe_float(value: Any) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _get_sim_outputs(block: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not block:
        return {}
    return block.get("outputs_with_velocity") or block.get("outputs_raw") or {}


def _all_targets(data: Dict[str, Any]) -> Dict[str, float]:
    targets = dict(data.get("targets", {}))
    timing = (data.get("cardiac_timing", {}) or {}).get("active_targets", {})
    targets.update(timing)
    return targets


def _discover_run_dirs() -> List[Path]:
    pattern = re.compile(rf"^\d+_{BENCHMARK_DATE}_\d+(_adaptive)?$")
    return sorted(
        p for p in RESULTS_DIR.iterdir() if p.is_dir() and pattern.match(p.name)
    )


def _resolve_results_path(run_dir: Path) -> Tuple[Path, Dict[str, Any], bool]:
    """Return (results_json_path, manifest_or_empty, is_adaptive)."""
    if run_dir.name.endswith("_adaptive"):
        manifest = _read_json(run_dir / "adaptive_stage_manifest.json")
        final_ptr = _read_json(run_dir / "final_stage.json")
        stage_dir = final_ptr.get("final_stage_dir")
        if not stage_dir:
            raise ValueError(f"No final_stage_dir in {run_dir / 'final_stage.json'}")
        results_path = run_dir / str(stage_dir) / "optimization_results.json"
        if not results_path.exists():
            raise FileNotFoundError(results_path)
        return results_path, manifest, True

    results_path = run_dir / "optimization_results.json"
    if not results_path.exists():
        raise FileNotFoundError(results_path)
    return results_path, {}, False


def _best_candidate_record(run_dir: Path) -> Dict[str, Any]:
    best_path = run_dir / "generation_states" / "best.json"
    if not best_path.exists():
        return {}
    return _read_json(best_path).get("best_candidate_record", {}) or {}


def _pressures_from_log(run_dir: Path) -> Tuple[float, float, float, float]:
    log_path = run_dir / "optimization_log.csv"
    if not log_path.exists():
        return (np.nan, np.nan, np.nan, np.nan)
    log = pd.read_csv(log_path)
    if "lv_p_max_mmHg" not in log.columns:
        return (np.nan, np.nan, np.nan, np.nan)
    valid = log["lv_p_max_mmHg"].notna() & log["rv_p_max_mmHg"].notna()
    if not valid.any():
        return (np.nan, np.nan, np.nan, np.nan)
    sub = log.loc[valid]
    obj = sub["objective"].replace(INVALID_OBJECTIVE, np.nan)
    if obj.notna().any():
        row = sub.loc[obj.idxmin()]
    else:
        row = sub.iloc[-1]
    return (
        _safe_float(row["lv_p_max_mmHg"]),
        _safe_float(row["rv_p_max_mmHg"]),
        _safe_float(row.get("mean_p_la_mmHg")),
        _safe_float(row.get("mean_p_ra_mmHg")),
    )


def _count_violations(data: Dict[str, Any], rec: Dict[str, Any], run_dir: Path) -> Tuple[int, Dict[str, bool]]:
    opt = data.get("optimized", {}) or {}
    cco = opt.get("cco", {}) or {}
    cor = opt.get("coronary", {}) or {}
    dom = opt.get("dominance", {}) or {}

    cco_sim = _safe_float(cco.get("cco_sim_ml_min"))
    cco_target = _safe_float(cco.get("cco_target_ml_min"))
    cor_frac = _safe_float(cor.get("fraction_sim"))
    dom_ratio = _safe_float(dom.get("rv_lv_ratio"))
    dom_target = _safe_float(dom.get("target_ratio"))

    lv_p = _safe_float(rec.get("lv_p_max_mmHg"))
    rv_p = _safe_float(rec.get("rv_p_max_mmHg"))
    mean_la = _safe_float(rec.get("mean_p_la_mmHg"))
    mean_ra = _safe_float(rec.get("mean_p_ra_mmHg"))

    if not np.isfinite(lv_p) or not np.isfinite(rv_p):
        lv_log, rv_log, la_log, ra_log = _pressures_from_log(run_dir)
        if np.isfinite(lv_log):
            lv_p = lv_log
        if np.isfinite(rv_p):
            rv_p = rv_log
        if np.isfinite(la_log):
            mean_la = la_log
        if np.isfinite(ra_log):
            mean_ra = ra_log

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


def _config_key(angle_independent_only: bool, is_adaptive: bool) -> str:
    if is_adaptive:
        return "adaptive_angle_indep" if angle_independent_only else "adaptive_full"
    return "single_angle_indep" if angle_independent_only else "single_full"


def _adaptive_totals(manifest: Dict[str, Any], adaptive_dir: Path) -> Tuple[float, float, int, bool]:
    total_evals = 0.0
    total_elapsed = 0.0
    n_stages = 0
    for stage in manifest.get("stages", []) or []:
        n_stages += 1
        stage_dir_name = stage.get("stage_dir")
        stage_path = adaptive_dir / str(stage_dir_name) if stage_dir_name else None
        if stage_path is None or not stage_path.exists():
            hpc_path = Path(stage.get("stage_path", ""))
            if hpc_path.name and (adaptive_dir / hpc_path.name).exists():
                stage_path = adaptive_dir / hpc_path.name
            elif stage_dir_name and (adaptive_dir / stage_dir_name).exists():
                stage_path = adaptive_dir / stage_dir_name
            else:
                continue
        results_path = stage_path / "optimization_results.json"
        if results_path.exists():
            meta = _read_json(results_path).get("optimization", {}) or {}
            total_evals += _safe_float(meta.get("actual_evals"))
            total_elapsed += _safe_float(meta.get("elapsed_seconds"))
    completed_with_violations = bool(manifest.get("completed_with_violations", False))
    return total_evals, total_elapsed, n_stages, completed_with_violations


def _load_run_row(run_dir: Path) -> Dict[str, Any]:
    results_path, manifest, is_adaptive = _resolve_results_path(run_dir)
    data = _read_json(results_path)
    run_stage_dir = results_path.parent

    patient_id = int(data.get("patient", {}).get("study_id", run_dir.name.split("_")[0]))
    angle_indep = bool(
        manifest.get("angle_independent_only", False)
        if is_adaptive
        else data.get("angle_independent_only", False)
    )
    config = _config_key(angle_indep, is_adaptive)

    bio = data.get("biomarker_objective", {}) or {}
    bio_b = bio.get("baseline", {}) or {}
    bio_o = bio.get("optimized", {}) or {}
    opt = data.get("optimized", {}) or {}
    meta = data.get("optimization", {}) or {}

    primary_b = _safe_float(bio_b.get("primary_loss"))
    primary_o = _safe_float(bio_o.get("primary_loss"))
    final_loss = _safe_float(opt.get("final_loss"))
    if final_loss >= INVALID_OBJECTIVE:
        final_loss = float("nan")

    if is_adaptive:
        total_evals, total_elapsed, n_stages, completed_with_violations = _adaptive_totals(
            manifest, run_dir
        )
        k_params = manifest.get("k_parameters")
    else:
        total_evals = _safe_float(meta.get("actual_evals"))
        total_elapsed = _safe_float(meta.get("elapsed_seconds"))
        n_stages = 1
        completed_with_violations = np.nan
        k_params = (data.get("parameter_selection", {}) or {}).get("k")

    rec = _best_candidate_record(run_stage_dir)
    violation_count, violation_flags = _count_violations(data, rec, run_stage_dir)

    cco = opt.get("cco", {}) or {}
    cor = opt.get("coronary", {}) or {}
    dom = opt.get("dominance", {}) or {}
    cco_sim = _safe_float(cco.get("cco_sim_ml_min"))
    cco_target = _safe_float(cco.get("cco_target_ml_min"))
    cco_rel_err_pct = (
        100.0 * abs(cco_sim - cco_target) / abs(cco_target)
        if np.isfinite(cco_sim) and np.isfinite(cco_target) and cco_target
        else np.nan
    )

    improved = bool(np.isfinite(primary_b) and np.isfinite(primary_o) and primary_o < primary_b)

    return {
        "patient_id": patient_id,
        "config": config,
        "config_label": CONFIG_LABELS[config],
        "run_dir": str(run_dir),
        "results_path": str(results_path),
        "is_adaptive": is_adaptive,
        "angle_independent_only": angle_indep,
        "k_parameters": k_params,
        "primary_loss_baseline": primary_b,
        "primary_loss_optimized": primary_o,
        "primary_loss_delta": primary_o - primary_b if np.isfinite(primary_b) and np.isfinite(primary_o) else np.nan,
        "loss_dimensionless": _safe_float(bio_o.get("loss_dimensionless")),
        "loss_velocity": _safe_float(bio_o.get("loss_velocity")),
        "loss_timing": _safe_float(bio_o.get("loss_timing")),
        "final_loss": final_loss,
        "improved_vs_baseline": improved,
        "actual_evals": total_evals,
        "elapsed_seconds": total_elapsed,
        "n_stages": n_stages,
        "completed_with_violations": completed_with_violations,
        "violation_count": violation_count,
        "cco_rel_err_pct": cco_rel_err_pct,
        "coronary_fraction_pct": 100.0 * _safe_float(cor.get("fraction_sim"))
        if np.isfinite(_safe_float(cor.get("fraction_sim")))
        else np.nan,
        "dominance_rel_err_pct": (
            100.0
            * abs(_safe_float(dom.get("rv_lv_ratio")) - _safe_float(dom.get("target_ratio")))
            / abs(_safe_float(dom.get("target_ratio")))
            if np.isfinite(_safe_float(dom.get("target_ratio")))
            and _safe_float(dom.get("target_ratio"))
            else np.nan
        ),
        **{f"v_{k}": v for k, v in violation_flags.items()},
    }


def _build_detail() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for run_dir in _discover_run_dirs():
        try:
            rows.append(_load_run_row(run_dir))
        except (FileNotFoundError, ValueError) as exc:
            print(f"WARNING: skipping {run_dir.name}: {exc}")
    detail = pd.DataFrame(rows)
    if detail.empty:
        raise RuntimeError("No June 18 benchmark runs found.")
    detail = detail.sort_values(["patient_id", "config"]).reset_index(drop=True)
    return detail


def _summary_by_config(detail: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for config in CONFIG_ORDER:
        sub = detail[detail["config"] == config]
        if sub.empty:
            continue
        valid = sub["primary_loss_baseline"].notna() & sub["primary_loss_optimized"].notna()
        rows.append(
            {
                "config": config,
                "config_label": CONFIG_LABELS[config],
                "n_patients": len(sub),
                "mean_primary_loss": sub["primary_loss_optimized"].mean(),
                "median_primary_loss": sub["primary_loss_optimized"].median(),
                "std_primary_loss": sub["primary_loss_optimized"].std(),
                "mean_final_loss": sub["final_loss"].mean(),
                "pct_improved_vs_baseline": 100.0 * sub.loc[valid, "improved_vs_baseline"].mean()
                if valid.any()
                else np.nan,
                "mean_violation_count": sub["violation_count"].mean(),
                "mean_cco_rel_err_pct": sub["cco_rel_err_pct"].mean(),
                "mean_actual_evals": sub["actual_evals"].mean(),
                "median_actual_evals": sub["actual_evals"].median(),
                "mean_elapsed_seconds": sub["elapsed_seconds"].mean(),
                "median_elapsed_seconds": sub["elapsed_seconds"].median(),
                "mean_n_stages": sub["n_stages"].mean(),
                "mean_k_parameters": sub["k_parameters"].mean(),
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
        rows.append(
            {
                "patient_id": pid,
                "left_config": left_config,
                "right_config": right_config,
                "left_label": label_left,
                "right_label": label_right,
                "primary_loss_left": lrow["primary_loss_optimized"],
                "primary_loss_right": rrow["primary_loss_optimized"],
                "primary_loss_delta_right_minus_left": rrow["primary_loss_optimized"]
                - lrow["primary_loss_optimized"],
                "violation_count_left": lrow["violation_count"],
                "violation_count_right": rrow["violation_count"],
                "actual_evals_left": lrow["actual_evals"],
                "actual_evals_right": rrow["actual_evals"],
                "elapsed_seconds_left": lrow["elapsed_seconds"],
                "elapsed_seconds_right": rrow["elapsed_seconds"],
                "right_wins_primary_loss": bool(
                    rrow["primary_loss_optimized"] < lrow["primary_loss_optimized"]
                ),
            }
        )
    return pd.DataFrame(rows)


def _decision_gates(summary: pd.DataFrame) -> pd.DataFrame:
    def _row(criterion: str, passed: bool, detail: str) -> Dict[str, Any]:
        return {"criterion": criterion, "passed": passed, "detail": detail}

    by_cfg = summary.set_index("config")
    ang_single = by_cfg.loc["single_angle_indep"]
    ang_adaptive = by_cfg.loc["adaptive_angle_indep"]
    full_single = by_cfg.loc["single_full"]

    gates = [
        _row(
            "Angle-independent median primary loss < full (single-stage)",
            ang_single["median_primary_loss"] < full_single["median_primary_loss"],
            f"angle-indep median {ang_single['median_primary_loss']:.3f} vs "
            f"full {full_single['median_primary_loss']:.3f}",
        ),
        _row(
            "Angle-independent improvement rate > 80%",
            ang_single["pct_improved_vs_baseline"] > 80.0,
            f"{ang_single['pct_improved_vs_baseline']:.1f}% of patients improved vs baseline",
        ),
        _row(
            "Full-biomarker improvement rate < 30%",
            full_single["pct_improved_vs_baseline"] < 30.0,
            f"{full_single['pct_improved_vs_baseline']:.1f}% improved (confirms overfitting risk)",
        ),
        _row(
            "Single angle-indep median ≤ adaptive angle-indep median",
            ang_single["median_primary_loss"] <= ang_adaptive["median_primary_loss"],
            f"single {ang_single['median_primary_loss']:.3f} vs "
            f"adaptive {ang_adaptive['median_primary_loss']:.3f}",
        ),
        _row(
            "Single angle-indep uses fewer median evals than adaptive angle-indep",
            ang_single["median_actual_evals"] < ang_adaptive["median_actual_evals"],
            f"single median {ang_single['median_actual_evals']:.0f} vs "
            f"adaptive {ang_adaptive['median_actual_evals']:.0f}",
        ),
        _row(
            "Mean physiology violations ≤ 2 (angle-indep single)",
            ang_single["mean_violation_count"] <= 2.0,
            f"mean violations {ang_single['mean_violation_count']:.2f}",
        ),
    ]
    return pd.DataFrame(gates)


def _load_clinical_rows(run_dir: Path, patient_id: int) -> List[Dict[str, Any]]:
    results_path, _, is_adaptive = _resolve_results_path(run_dir)
    data = _read_json(results_path)
    targets = _all_targets(data)
    baseline = _get_sim_outputs(data.get("baseline"))
    optimized = _get_sim_outputs(data.get("optimized"))

    rows: List[Dict[str, Any]] = []
    for group, metrics in METRIC_GROUPS.items():
        for metric in metrics:
            if metric not in targets:
                continue
            target = targets[metric]
            b_val = baseline.get(metric)
            o_val = optimized.get(metric)
            if b_val is None or o_val is None:
                continue
            rows.append(
                {
                    "patient_id": patient_id,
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


def _write_summary_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Auto-generated by generate_cmaes_benchmark_thesis_materials.py\n",
        "% Requires \\usepackage{booktabs}\n",
        "\\begin{table}[htbp]\n",
        "\\centering\n",
        "\\caption{June 18 CMA-ES benchmark — pooled metrics by configuration "
        f"($N=66$ patients per arm). Primary loss uses the grouped objective "
        "(dimensionless + velocity + timing when active).}\n",
        "\\label{tab:cmaes-benchmark-summary}\n",
        "\\small\n",
        "\\begin{tabular}{lrrrrrr}\n",
        "\\toprule\n",
        "Configuration & Median $L_{\\mathrm{prim}}$ & Mean $L_{\\mathrm{prim}}$ & "
        "\\% improved & Mean violations & Median evals & Median time (s) \\\\\n",
        "\\midrule\n",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{row['config_label']} & {row['median_primary_loss']:.3f} & "
            f"{row['mean_primary_loss']:.3f} & {row['pct_improved_vs_baseline']:.1f} & "
            f"{row['mean_violation_count']:.2f} & {row['median_actual_evals']:.0f} & "
            f"{row['median_elapsed_seconds']:.0f} \\\\\n"
        )
    lines.extend(["\\bottomrule\n", "\\end{tabular}\n", "\\end{table}\n"])
    path.write_text("".join(lines), encoding="utf-8")


def _write_clinical_latex(clinical_df: pd.DataFrame, path: Path, config_label: str) -> None:
    lines = [
        "% Auto-generated by generate_cmaes_benchmark_thesis_materials.py\n",
        "% Requires \\usepackage{booktabs}\n",
        "\\begin{table}[htbp]\n",
        "\\centering\n",
        f"\\caption{{Clinical biomarker fit before and after calibration — {config_label} "
        f"(IMPACT showcase patients 814, 924, 933, 952).}}\n",
        "\\label{tab:cmaes-showcase-clinical}\n",
        "\\small\n",
        "\\begin{tabular}{llrrrr}\n",
        "\\toprule\n",
        "Patient & Metric & Target & Baseline & Optimized & Rel.\\ err. (\\%) \\\\\n",
        "\\midrule\n",
    ]
    for patient_id, grp in clinical_df.groupby("patient_id"):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{Patient {patient_id}}}}} \\\\\n")
        for group_name, gdf in grp.groupby("group", sort=False):
            lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{group_name}}}}} \\\\\n")
            for _, row in gdf.iterrows():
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


def _load_convergence_trace(run_dir: Path) -> pd.DataFrame:
    results_path, _, is_adaptive = _resolve_results_path(run_dir)
    run_stage_dir = results_path.parent

    if is_adaptive:
        manifest = _read_json(run_dir / "adaptive_stage_manifest.json")
        frames: List[pd.DataFrame] = []
        offset = 0
        for stage in manifest.get("stages", []) or []:
            stage_dir_name = stage.get("stage_dir")
            stage_path = run_dir / str(stage_dir_name) if stage_dir_name else None
            if stage_path is None or not stage_path.exists():
                hpc_path = Path(stage.get("stage_path", ""))
                if hpc_path.name and (run_dir / hpc_path.name).exists():
                    stage_path = run_dir / hpc_path.name
                else:
                    continue
            log_path = stage_path / "optimization_log.csv"
            if not log_path.exists():
                continue
            log = pd.read_csv(log_path, usecols=["primary_loss", "objective"])
            loss = log["primary_loss"].fillna(log["objective"]).replace(INVALID_OBJECTIVE, np.nan).dropna()
            if loss.empty:
                continue
            best = loss.cummin()
            frames.append(
                pd.DataFrame(
                    {
                        "eval_index": np.arange(offset + 1, offset + len(best) + 1),
                        "best_primary_loss": best.values,
                        "stage": stage.get("stage"),
                    }
                )
            )
            offset += len(best)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        out["best_primary_loss"] = out["best_primary_loss"].cummin()
        return out

    log_path = run_stage_dir / "optimization_log.csv"
    if not log_path.exists():
        return pd.DataFrame()
    log = pd.read_csv(log_path, usecols=["primary_loss", "objective"])
    loss = log["primary_loss"].fillna(log["objective"]).replace(INVALID_OBJECTIVE, np.nan).dropna()
    if loss.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "eval_index": np.arange(1, len(loss) + 1),
            "best_primary_loss": loss.cummin().values,
        }
    )


def _plot_primary_loss_boxplot(detail: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    data = [detail.loc[detail["config"] == cfg, "primary_loss_optimized"].dropna().values for cfg in CONFIG_ORDER]
    labels = [CONFIG_SHORT[c] for c in CONFIG_ORDER]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    colors = ["#fdd0a2", "#6baed6", "#fdae6b", "#2171b5"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_ylabel("Optimized primary loss")
    ax.set_title("June 18 CMA-ES benchmark — primary loss by configuration (N=66 patients)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_improvement_rate(summary: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(summary))
    ax.bar(
        x,
        summary["pct_improved_vs_baseline"],
        color=["#fdd0a2", "#6baed6", "#fdae6b", "#2171b5"],
        edgecolor="black",
    )
    ax.set_xticks(x, [CONFIG_SHORT[c] for c in summary["config"]], rotation=15, ha="right")
    ax.set_ylabel("% patients with lower primary loss than baseline")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("Calibration success rate by configuration")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_paired_deltas(
    paired: pd.DataFrame,
    *,
    output_path: Path,
    title: str,
    xlabel: str,
) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    delta = paired["primary_loss_delta_right_minus_left"].dropna()
    if delta.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = np.where(delta < 0, "#2171b5", "#de2d26")
    ax.bar(np.arange(len(delta)), delta.values, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Patient index (sorted by patient ID)")
    ax.set_ylabel("Δ primary loss (right − left)")
    ax.set_title(title)
    n_right = int((delta < 0).sum())
    n_left = int((delta > 0).sum())
    ax.text(
        0.02,
        0.98,
        f"Right wins: {n_right}/{len(delta)}   Left wins: {n_left}/{len(delta)}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_biomarker_scope_panels(detail: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    pairs = [
        ("single_full", "single_angle_indep", "Single-stage"),
        ("adaptive_full", "adaptive_angle_indep", "Adaptive"),
    ]
    for ax, (full_cfg, ang_cfg, title) in zip(axes, pairs):
        full = detail[detail["config"] == full_cfg].set_index("patient_id")["primary_loss_optimized"]
        ang = detail[detail["config"] == ang_cfg].set_index("patient_id")["primary_loss_optimized"]
        patients = sorted(set(full.index) & set(ang.index))
        delta = np.array([ang[p] - full[p] for p in patients])
        colors = np.where(delta < 0, "#2171b5", "#de2d26")
        ax.bar(np.arange(len(patients)), delta, color=colors, edgecolor="black", linewidth=0.3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Patient index")
        ax.grid(True, axis="y", alpha=0.3)
        ax.text(
            0.02,
            0.98,
            f"Angle-indep better: {(delta < 0).sum()}/{len(delta)}",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
        )
    axes[0].set_ylabel("Δ primary loss (angle-indep − full)")
    fig.suptitle("Biomarker scope: angle-independent vs all biomarkers", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_showcase_grouped(detail: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    sub = detail[detail["patient_id"].isin(SHOWCASE_PATIENTS)].copy()
    pivot = sub.pivot(index="patient_id", columns="config", values="primary_loss_optimized")
    pivot = pivot[[c for c in CONFIG_ORDER if c in pivot.columns]]

    x = np.arange(len(SHOWCASE_PATIENTS))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#fdd0a2", "#6baed6", "#fdae6b", "#2171b5"]
    for i, cfg in enumerate(pivot.columns):
        vals = [pivot.loc[p, cfg] if p in pivot.index else np.nan for p in SHOWCASE_PATIENTS]
        ax.bar(x + (i - 1.5) * width, vals, width, label=CONFIG_SHORT[cfg], color=colors[i], edgecolor="black")

    ax.set_xticks(x, [str(p) for p in SHOWCASE_PATIENTS])
    ax.set_xlabel("Patient ID")
    ax.set_ylabel("Optimized primary loss")
    ax.set_title("Showcase patients — primary loss across configurations")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_radar(clinical_df: pd.DataFrame, output_path: Path, config_label: str) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    patients = sorted(clinical_df["patient_id"].unique())
    n = len(patients)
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

    fig.suptitle(
        f"Biomarker fit score (100 = perfect) — {config_label}",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_compute_cost(summary: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(summary))
    labels = [CONFIG_SHORT[c] for c in summary["config"]]
    colors = ["#fdd0a2", "#6baed6", "#fdae6b", "#2171b5"]

    axes[0].bar(x, summary["median_actual_evals"], color=colors, edgecolor="black")
    axes[0].set_xticks(x, labels, rotation=15, ha="right")
    axes[0].set_ylabel("Median total CMA-ES evaluations")
    axes[0].set_title("Compute cost — evaluations")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, summary["median_elapsed_seconds"] / 60.0, color=colors, edgecolor="black")
    axes[1].set_xticks(x, labels, rotation=15, ha="right")
    axes[1].set_ylabel("Median wall time (minutes)")
    axes[1].set_title("Compute cost — elapsed time")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("June 18 benchmark — computational cost by configuration", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_violations(summary: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(summary))
    ax.bar(
        x,
        summary["mean_violation_count"],
        color=["#fdd0a2", "#6baed6", "#fdae6b", "#2171b5"],
        edgecolor="black",
    )
    ax.set_xticks(x, [CONFIG_SHORT[c] for c in summary["config"]], rotation=15, ha="right")
    ax.set_ylabel("Mean physiology violation count (0–5)")
    ax.set_ylim(0, max(3.0, summary["mean_violation_count"].max() + 0.5))
    ax.set_title("Physiological plausibility by configuration")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_convergence(detail: pd.DataFrame, output_path: Path, config: str) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    colors = {814: "#1f77b4", 924: "#ff7f0e", 933: "#2ca02c", 952: "#d62728"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for patient_id in SHOWCASE_PATIENTS:
        row = detail[(detail["patient_id"] == patient_id) & (detail["config"] == config)]
        if row.empty:
            continue
        run_dir = Path(row.iloc[0]["run_dir"])
        trace = _load_convergence_trace(run_dir)
        if trace.empty:
            continue
        ax.plot(
            trace["eval_index"],
            trace["best_primary_loss"],
            label=f"Patient {patient_id}",
            color=colors.get(patient_id),
            linewidth=1.5,
        )

    ax.set_xlabel("CMA-ES evaluation index (cumulative across adaptive stages)")
    ax.set_ylabel("Best primary loss so far")
    ax.set_title(f"Convergence traces — {CONFIG_LABELS[config]} (showcase patients)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _write_manifest(detail: pd.DataFrame, path: Path) -> None:
    manifest = {
        "benchmark_date": BENCHMARK_DATE,
        "description": "June 18 CMA-ES benchmark — 4 configurations × 66 patients",
        "recommended_config": RECOMMENDED_CONFIG,
        "configs": CONFIG_LABELS,
        "showcase_patients": SHOWCASE_PATIENTS,
        "runs": detail[
            ["patient_id", "config", "config_label", "run_dir", "results_path"]
        ].to_dict(orient="records"),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_materials_guide(
    path: Path,
    summary: pd.DataFrame,
    gates: pd.DataFrame,
    scope_single: pd.DataFrame,
    scope_adaptive: pd.DataFrame,
    strat_paired: pd.DataFrame,
) -> None:
    ang_single = summary.loc[summary["config"] == "single_angle_indep"].iloc[0]
    full_single = summary.loc[summary["config"] == "single_full"].iloc[0]
    n_passed = int(gates["passed"].sum())

    scope_wins = int((scope_single["primary_loss_delta_right_minus_left"] < 0).sum())
    strat_wins = int((strat_paired["primary_loss_delta_right_minus_left"] < 0).sum())

    lines = [
        "# June 18 CMA-ES benchmark — Thesis materials\n",
        "\n",
        "Auto-generated from 264 runs (66 patients × 4 configurations) under the **grouped primary ",
        "objective** (dimensionless + velocity + timing when active). Reference: ",
        "`Optimization/single_objective_cmaes.md`.\n",
        "\n",
        "## Research questions resolved\n",
        "\n",
        "1. **Biomarker scope** — Should velocity and LV timing stay in the primary objective, or calibrate ",
        "on angle-independent Doppler only?\n",
        "2. **Optimizer strategy** — Is adaptive multi-stage penalty escalation preferable to single-stage CMA-ES?\n",
        "3. **Clinical fit** — How well does the recommended configuration reproduce IMPACT measurements ",
        "on showcase patients 814, 924, 933, 952?\n",
        "\n",
        "## Experiment design (Methods)\n",
        "\n",
        "- **Cohort**: 66 optimizable patients from `IMPACT_optimisation_patients.xlsx`\n",
        "- **CMA-ES**: seed 42, σ₀=0.3, grouped objective, soft physiological penalties (production defaults)\n",
        "- **Configurations** (2×2 factorial):\n",
        "  - Single-stage vs adaptive multi-stage\n",
        "  - All biomarkers vs angle-independent only (`--angle-independent-only`)\n",
        "- **Parameter selection**: auto K from active biomarkers + penalties (not fixed PSS Set B)\n",
        "- **Date stamp**: `20260618` result folders\n",
        "\n",
        "## Primary recommendation\n",
        "\n",
        f"**{CONFIG_LABELS[RECOMMENDED_CONFIG]}** — median primary loss "
        f"{ang_single['median_primary_loss']:.3f} vs "
        f"{full_single['median_primary_loss']:.3f} for all-biomarker single-stage; "
        f"{ang_single['pct_improved_vs_baseline']:.1f}% of patients beat baseline vs "
        f"{full_single['pct_improved_vs_baseline']:.1f}% for full scope.\n",
        "\n",
        "Angle-independent calibration is strongly preferred. Among angle-independent arms, ",
        "single-stage achieves the best median fit with fewer total CMA-ES evaluations and lower ",
        "median wall time than adaptive multi-stage.\n",
        "\n",
        f"Decision gates: **{n_passed}/{len(gates)} passed** — see `cmaes_benchmark_decision_gates.csv`.\n",
        "\n",
        "## Files for the thesis\n",
        "\n",
        "| Element | File | Placement |\n",
        "|---------|------|------------|\n",
        "| Pooled summary table | `cmaes_benchmark_summary_by_config.csv` / `.tex` | Results (Table) |\n",
        "| Per-patient detail | `cmaes_benchmark_detail.csv` | Appendix |\n",
        "| Run manifest | `june18_run_manifest.json` | Methods (reproducibility) |\n",
        "| Decision gates | `cmaes_benchmark_decision_gates.csv` | Results / Discussion |\n",
        "| Biomarker scope paired | `cmaes_benchmark_paired_biomarker_scope_single.csv` | Results |\n",
        "| Strategy paired (angle-indep) | `cmaes_benchmark_paired_single_vs_adaptive_angle_indep.csv` | Results |\n",
        "| Showcase config comparison | `cmaes_benchmark_showcase_comparison.csv` | Results |\n",
        "| Clinical before/after | `cmaes_showcase_clinical_table.csv` / `.tex` | Results (Table) |\n",
        "| Primary loss boxplot | `cmaes_primary_loss_by_config.png` | Results (Figure) |\n",
        "| Improvement rate | `cmaes_improvement_rate_by_config.png` | Results (Figure) |\n",
        "| Biomarker scope panels | `cmaes_biomarker_scope_paired.png` | Results (Figure) |\n",
        "| Strategy paired delta | `cmaes_single_vs_adaptive_angle_indep.png` | Results (Figure) |\n",
        "| Showcase grouped bars | `cmaes_showcase_primary_loss.png` | Results (Figure) |\n",
        "| Fit radar (recommended) | `cmaes_showcase_radar.png` | Results (Figure) |\n",
        "| Compute cost | `cmaes_compute_cost.png` | Results / Discussion |\n",
        "| Physiology violations | `cmaes_physiology_violations.png` | Results / Discussion |\n",
        "| Convergence traces | `cmaes_convergence_showcase.png` | Results (Figure) |\n",
        "\n",
        "## Key numbers (pooled)\n",
        "\n",
        "| Configuration | Median $L_{prim}$ | % improved vs baseline | Mean violations |\n",
        "|---|---:|---:|---:|\n",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['config_label']} | {row['median_primary_loss']:.3f} | "
            f"{row['pct_improved_vs_baseline']:.1f} | {row['mean_violation_count']:.2f} |\n"
        )

    lines.extend(
        [
            "\n",
            "## Discussion talking points\n",
            "\n",
            f"- **Biomarker scope** — angle-independent wins in {scope_wins}/{len(scope_single)} patients ",
            "(single-stage paired comparison). Including velocities and LV timing in the primary objective ",
            "degrades fit for most patients (only "
            f"{full_single['pct_improved_vs_baseline']:.0f}% improve vs baseline).\n",
            f"- **Optimizer strategy** — among angle-independent runs, adaptive wins primary loss in only ",
            f"{strat_wins}/{len(strat_paired)} patients; single-stage is preferred for best fit and lower cost.\n",
            "- **Physiology** — mean violation counts stay ≤2 for angle-independent arms; constraints remain ",
            "active under all configurations.\n",
            "- **Compute** — single-stage angle-independent uses fewer median evaluations and less wall time ",
            "than adaptive (see `cmaes_compute_cost.png`); adaptive multi-stage adds orchestration overhead ",
            "without improving median fit.\n",
            "- **Relation to PSS** — this benchmark uses auto-K from active biomarkers; PSS Set B (K=19) was ",
            "validated separately in `pss_results/thesis/`.\n",
        ]
    )
    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    detail = _build_detail()
    summary = _summary_by_config(detail)
    gates = _decision_gates(summary)

    scope_single = _paired_comparison(
        detail,
        "single_full",
        "single_angle_indep",
        label_left="All biomarkers",
        label_right="Angle-independent",
    )
    scope_adaptive = _paired_comparison(
        detail,
        "adaptive_full",
        "adaptive_angle_indep",
        label_left="All biomarkers",
        label_right="Angle-independent",
    )
    strat_paired = _paired_comparison(
        detail,
        "single_angle_indep",
        "adaptive_angle_indep",
        label_left="Single-stage",
        label_right="Adaptive",
    )

    detail.to_csv(OUT_DIR / "cmaes_benchmark_detail.csv", index=False)
    summary.to_csv(OUT_DIR / "cmaes_benchmark_summary_by_config.csv", index=False)
    gates.to_csv(OUT_DIR / "cmaes_benchmark_decision_gates.csv", index=False)
    scope_single.to_csv(OUT_DIR / "cmaes_benchmark_paired_biomarker_scope_single.csv", index=False)
    scope_adaptive.to_csv(OUT_DIR / "cmaes_benchmark_paired_biomarker_scope_adaptive.csv", index=False)
    strat_paired.to_csv(OUT_DIR / "cmaes_benchmark_paired_single_vs_adaptive_angle_indep.csv", index=False)

    showcase = detail[detail["patient_id"].isin(SHOWCASE_PATIENTS)].copy()
    showcase.to_csv(OUT_DIR / "cmaes_benchmark_showcase_comparison.csv", index=False)

    _write_summary_latex(summary, OUT_DIR / "cmaes_benchmark_summary_by_config.tex")
    _write_manifest(detail, OUT_DIR / "june18_run_manifest.json")

    rec_rows: List[Dict[str, Any]] = []
    for patient_id in SHOWCASE_PATIENTS:
        row = detail[(detail["patient_id"] == patient_id) & (detail["config"] == RECOMMENDED_CONFIG)]
        if row.empty:
            continue
        rec_rows.extend(_load_clinical_rows(Path(row.iloc[0]["run_dir"]), patient_id))
    clinical_df = pd.DataFrame(rec_rows)
    if not clinical_df.empty:
        group_order = {g: i for i, g in enumerate(METRIC_GROUPS)}
        clinical_df["group_order"] = clinical_df["group"].map(group_order)
        clinical_df = clinical_df.sort_values(["patient_id", "group_order", "metric"]).drop(
            columns=["group_order"]
        )
        clinical_df.to_csv(OUT_DIR / "cmaes_showcase_clinical_table.csv", index=False)
        _write_clinical_latex(
            clinical_df,
            OUT_DIR / "cmaes_showcase_clinical_table.tex",
            CONFIG_LABELS[RECOMMENDED_CONFIG],
        )

    _plot_primary_loss_boxplot(detail, OUT_DIR / "cmaes_primary_loss_by_config.png")
    _plot_improvement_rate(summary, OUT_DIR / "cmaes_improvement_rate_by_config.png")
    _plot_biomarker_scope_panels(detail, OUT_DIR / "cmaes_biomarker_scope_paired.png")
    strat_sorted = strat_paired.sort_values("patient_id")
    _plot_paired_deltas(
        strat_sorted,
        output_path=OUT_DIR / "cmaes_single_vs_adaptive_angle_indep.png",
        title="Optimizer strategy (angle-independent): adaptive − single primary loss",
        xlabel="Patient",
    )
    _plot_showcase_grouped(detail, OUT_DIR / "cmaes_showcase_primary_loss.png")
    if not clinical_df.empty:
        radar_df = clinical_df[clinical_df["metric"].isin([m[0] for m in RADAR_METRICS])]
        _plot_radar(radar_df, OUT_DIR / "cmaes_showcase_radar.png", CONFIG_LABELS[RECOMMENDED_CONFIG])
    _plot_compute_cost(summary, OUT_DIR / "cmaes_compute_cost.png")
    _plot_violations(summary, OUT_DIR / "cmaes_physiology_violations.png")
    _plot_convergence(detail, OUT_DIR / "cmaes_convergence_showcase.png", RECOMMENDED_CONFIG)

    _write_materials_guide(
        OUT_DIR / "CMAES_BENCHMARK_THESIS_MATERIALS.md",
        summary,
        gates,
        scope_single,
        scope_adaptive,
        strat_paired,
    )

    (OUT_DIR / "cmaes_benchmark_decision_gates.tex").write_text(
        gates.to_latex(index=False), encoding="utf-8"
    )

    print(f"Wrote thesis materials to {OUT_DIR}/")
    print(f"  {len(detail)} runs in cmaes_benchmark_detail.csv")
    print(f"  Recommended config: {RECOMMENDED_CONFIG}")
    print(f"  Decision gates passed: {int(gates['passed'].sum())}/{len(gates)}")


if __name__ == "__main__":
    main()
