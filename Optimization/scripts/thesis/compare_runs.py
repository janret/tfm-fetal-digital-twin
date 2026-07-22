"""Load and compare single-run vs adaptive optimization results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from analyze import safe_float

_SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_adaptive_final_results(adaptive_dir: Path) -> Path:
    """Return path to the final stage optimization_results.json."""
    adaptive_dir = adaptive_dir.resolve()
    final_ptr = adaptive_dir / "final_stage.json"
    if not final_ptr.exists():
        raise FileNotFoundError(f"Missing {final_ptr}")

    with open(final_ptr, encoding="utf-8") as fh:
        payload = json.load(fh)

    final_stage_dir = payload.get("final_stage_dir")
    if not final_stage_dir:
        raise ValueError(f"No final_stage_dir in {final_ptr}")

    results_path = adaptive_dir / str(final_stage_dir) / "optimization_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}")
    return results_path


def load_results(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def load_manifest(adaptive_dir: Path) -> dict[str, Any]:
    manifest_path = adaptive_dir.resolve() / "adaptive_stage_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")
    with open(manifest_path, encoding="utf-8") as fh:
        return json.load(fh)


def _optional_best_record(results_path: Path) -> dict[str, Any]:
    best_path = results_path.parent / "generation_states" / "best.json"
    if not best_path.exists():
        return {}
    try:
        with open(best_path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception:
        return {}
    record = payload.get("best_candidate_record", {})
    return record if isinstance(record, dict) else {}


def _pct_error(sim: float, target: float) -> float:
    if not math.isfinite(sim) or not math.isfinite(target) or abs(target) <= 1e-12:
        return float("nan")
    return 100.0 * (sim - target) / target


def _biomarker_value(outputs: dict[str, float], metric: str) -> float:
    if metric in outputs:
        return safe_float(outputs.get(metric))
    if metric.startswith("v_"):
        return safe_float(outputs.get(metric[2:]))
    return float("nan")


def build_biomarker_comparison(single: dict, adaptive: dict) -> pd.DataFrame:
    targets = single.get("targets", {})
    if not isinstance(targets, dict):
        targets = {}

    single_out = single.get("optimized", {}).get("outputs_with_velocity", {}) or {}
    adaptive_out = adaptive.get("optimized", {}).get("outputs_with_velocity", {}) or {}

    rows: list[dict[str, Any]] = []
    for metric in sorted(targets.keys()):
        target = safe_float(targets.get(metric))
        single_val = _biomarker_value(single_out, metric)
        adaptive_val = _biomarker_value(adaptive_out, metric)
        rows.append(
            {
                "metric": metric,
                "target": target,
                "single_optimized": single_val,
                "adaptive_optimized": adaptive_val,
                "delta_single_minus_adaptive": single_val - adaptive_val
                if math.isfinite(single_val) and math.isfinite(adaptive_val)
                else float("nan"),
                "err_pct_single": _pct_error(single_val, target),
                "err_pct_adaptive": _pct_error(adaptive_val, target),
            }
        )
    return pd.DataFrame(rows)


def _constraint_rows(
    label: str,
    target: float,
    single_val: float,
    adaptive_val: float,
    unit: str = "",
) -> dict[str, Any]:
    return {
        "metric": label,
        "unit": unit,
        "target": target,
        "single_optimized": single_val,
        "adaptive_optimized": adaptive_val,
        "delta_single_minus_adaptive": single_val - adaptive_val
        if math.isfinite(single_val) and math.isfinite(adaptive_val)
        else float("nan"),
        "err_pct_single": _pct_error(single_val, target),
        "err_pct_adaptive": _pct_error(adaptive_val, target),
    }


def build_constraint_comparison(
    single: dict,
    adaptive: dict,
    *,
    single_results_path: Path | None = None,
    adaptive_results_path: Path | None = None,
) -> pd.DataFrame:
    s_opt = single.get("optimized", {}) or {}
    a_opt = adaptive.get("optimized", {}) or {}
    s_cco = s_opt.get("cco", {}) or {}
    a_cco = a_opt.get("cco", {}) or {}
    s_cor = s_opt.get("coronary", {}) or {}
    a_cor = a_opt.get("coronary", {}) or {}
    s_dom = s_opt.get("dominance", {}) or {}
    a_dom = a_opt.get("dominance", {}) or {}
    s_sv = s_opt.get("stroke_volume", {}) or {}
    a_sv = a_opt.get("stroke_volume", {}) or {}
    s_sv_tgt = s_sv.get("targets", {}) or {}
    a_sv_tgt = a_sv.get("targets", {}) or {}

    s_best: dict[str, Any] = {}
    a_best: dict[str, Any] = {}
    if single_results_path is not None:
        s_best = _optional_best_record(single_results_path)
    if adaptive_results_path is not None:
        a_best = _optional_best_record(adaptive_results_path)

    peak_target = safe_float(
        (single.get("constraints", {}).get("ventricular_pressure", {}) or {}).get(
            "peak_target_mmHg", 35.0
        )
    )

    rows = [
        _constraint_rows(
            "CCO_sim",
            safe_float(s_cco.get("cco_target_ml_min")),
            safe_float(s_cco.get("cco_sim_ml_min")),
            safe_float(a_cco.get("cco_sim_ml_min")),
            "mL/min",
        ),
        _constraint_rows(
            "CO_LV",
            float("nan"),
            safe_float(s_cco.get("co_lv_ml_min")),
            safe_float(a_cco.get("co_lv_ml_min")),
            "mL/min",
        ),
        _constraint_rows(
            "CO_RV",
            float("nan"),
            safe_float(s_cco.get("co_rv_ml_min")),
            safe_float(a_cco.get("co_rv_ml_min")),
            "mL/min",
        ),
        _constraint_rows(
            "coronary_fraction",
            safe_float(s_cor.get("target_fraction")),
            safe_float(s_cor.get("fraction_sim")),
            safe_float(a_cor.get("fraction_sim")),
            "fraction",
        ),
        _constraint_rows(
            "coronary_fraction_pct",
            100.0 * safe_float(s_cor.get("target_fraction")),
            safe_float(s_cor.get("fraction_pct")),
            safe_float(a_cor.get("fraction_pct")),
            "%",
        ),
        _constraint_rows(
            "rv_lv_co_ratio",
            safe_float(s_dom.get("target_ratio")),
            safe_float(s_dom.get("rv_lv_ratio")),
            safe_float(a_dom.get("rv_lv_ratio")),
            "ratio",
        ),
        _constraint_rows(
            "SV_LV",
            safe_float(s_sv_tgt.get("SV_LV_target_ml")),
            safe_float(s_sv.get("sv_lv_ml")),
            safe_float(a_sv.get("sv_lv_ml")),
            "mL",
        ),
        _constraint_rows(
            "SV_RV",
            safe_float(s_sv_tgt.get("SV_RV_target_ml")),
            safe_float(s_sv.get("sv_rv_ml")),
            safe_float(a_sv.get("sv_rv_ml")),
            "mL",
        ),
        _constraint_rows(
            "sv_rv_dominance_fraction",
            float("nan"),
            safe_float(s_sv.get("sv_rv_dominance_fraction")),
            safe_float(a_sv.get("sv_rv_dominance_fraction")),
            "fraction",
        ),
        _constraint_rows(
            "lv_p_max",
            peak_target,
            safe_float(s_best.get("lv_p_max_mmHg")),
            safe_float(a_best.get("lv_p_max_mmHg")),
            "mmHg",
        ),
        _constraint_rows(
            "rv_p_max",
            peak_target,
            safe_float(s_best.get("rv_p_max_mmHg")),
            safe_float(a_best.get("rv_p_max_mmHg")),
            "mmHg",
        ),
        _constraint_rows(
            "mean_p_la",
            float("nan"),
            safe_float(s_best.get("mean_p_la_mmHg")),
            safe_float(a_best.get("mean_p_la_mmHg")),
            "mmHg",
        ),
        _constraint_rows(
            "mean_p_ra",
            float("nan"),
            safe_float(s_best.get("mean_p_ra_mmHg")),
            safe_float(a_best.get("mean_p_ra_mmHg")),
            "mmHg",
        ),
    ]
    return pd.DataFrame(rows)


def build_loss_comparison(single: dict, adaptive: dict) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run_label, payload in (("single", single), ("adaptive", adaptive)):
        bio = payload.get("biomarker_objective", {}) or {}
        opt = payload.get("optimized", {}) or {}
        meta = payload.get("optimization", {}) or {}
        for phase in ("baseline", "optimized"):
            section = bio.get(phase, {}) or {}
            for key, value in section.items():
                rows.append(
                    {
                        "run": run_label,
                        "category": "biomarker_objective",
                        "phase": phase,
                        "metric": key,
                        "value": safe_float(value),
                    }
                )
        rows.append(
            {
                "run": run_label,
                "category": "optimized",
                "phase": "optimized",
                "metric": "final_loss",
                "value": safe_float(opt.get("final_loss")),
            }
        )
        for key in ("n_generations", "actual_evals", "elapsed_seconds"):
            rows.append(
                {
                    "run": run_label,
                    "category": "optimization",
                    "phase": "run",
                    "metric": key,
                    "value": safe_float(meta.get(key)),
                }
            )
    return pd.DataFrame(rows)


def build_run_summary(
    single: dict,
    adaptive: dict,
    *,
    single_dir: Path,
    adaptive_dir: Path,
    adaptive_manifest: dict | None = None,
) -> pd.DataFrame:
    s_meta = single.get("optimization", {}) or {}
    a_meta = adaptive.get("optimization", {}) or {}
    s_bio = (single.get("biomarker_objective", {}) or {}).get("optimized", {}) or {}
    a_bio = (adaptive.get("biomarker_objective", {}) or {}).get("optimized", {}) or {}

    n_stages = None
    completed_with_violations = None
    if adaptive_manifest:
        n_stages = len(adaptive_manifest.get("stages", []) or [])
        completed_with_violations = adaptive_manifest.get("completed_with_violations")

    return pd.DataFrame(
        [
            {
                "field": "patient_id",
                "single": single.get("patient", {}).get("study_id"),
                "adaptive": adaptive.get("patient", {}).get("study_id"),
            },
            {
                "field": "results_dir",
                "single": str(single_dir),
                "adaptive": str(adaptive_dir),
            },
            {
                "field": "n_generations",
                "single": s_meta.get("n_generations"),
                "adaptive": a_meta.get("n_generations"),
            },
            {
                "field": "actual_evals",
                "single": s_meta.get("actual_evals"),
                "adaptive": a_meta.get("actual_evals"),
            },
            {
                "field": "elapsed_seconds",
                "single": s_meta.get("elapsed_seconds"),
                "adaptive": a_meta.get("elapsed_seconds"),
            },
            {
                "field": "primary_loss",
                "single": s_bio.get("primary_loss"),
                "adaptive": a_bio.get("primary_loss"),
            },
            {
                "field": "final_loss",
                "single": (single.get("optimized", {}) or {}).get("final_loss"),
                "adaptive": (adaptive.get("optimized", {}) or {}).get("final_loss"),
            },
            {
                "field": "adaptive_n_stages",
                "single": None,
                "adaptive": n_stages,
            },
            {
                "field": "adaptive_completed_with_violations",
                "single": None,
                "adaptive": completed_with_violations,
            },
        ]
    )


def build_parameter_comparison(single: dict, adaptive: dict) -> pd.DataFrame:
    nominal = (single.get("baseline", {}) or {}).get("parameters", {}) or {}
    single_params = (single.get("optimized", {}) or {}).get("parameters", {}) or {}
    adaptive_params = (adaptive.get("optimized", {}) or {}).get("parameters", {}) or {}

    rows: list[dict[str, Any]] = []
    for pname in sorted(single_params.keys()):
        base = safe_float(nominal.get(pname))
        s_val = safe_float(single_params.get(pname))
        a_val = safe_float(adaptive_params.get(pname))
        s_ratio = s_val / base if abs(base) > 1e-12 else float("nan")
        a_ratio = a_val / base if abs(base) > 1e-12 else float("nan")
        delta_pct = (
            100.0 * (a_val - s_val) / s_val
            if math.isfinite(s_val) and abs(s_val) > 1e-12
            else float("nan")
        )
        rows.append(
            {
                "parameter": pname,
                "short_name": pname.split(".")[-1],
                "nominal": base,
                "single": s_val,
                "adaptive": a_val,
                "single_ratio": s_ratio,
                "adaptive_ratio": a_ratio,
                "adaptive_minus_single_pct": delta_pct,
            }
        )
    return pd.DataFrame(rows)


def build_stage_progression(manifest_path: Path) -> pd.DataFrame:
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)

    rows: list[dict[str, Any]] = []
    for stage in manifest.get("stages", []) or []:
        metrics = stage.get("metrics", {}) or {}
        lambdas = stage.get("lambdas_in", {}) or {}
        violations = stage.get("violations", []) or []
        rows.append(
            {
                "stage": stage.get("stage"),
                "stage_dir": stage.get("stage_dir"),
                "global_best_objective": safe_float(stage.get("global_best_objective")),
                "cco_relative_error": safe_float(metrics.get("cco_relative_error")),
                "coronary_absolute_error": safe_float(metrics.get("coronary_absolute_error")),
                "dominance_relative_error": safe_float(metrics.get("dominance_relative_error")),
                "sv_lv_relative_error": safe_float(metrics.get("sv_lv_relative_error")),
                "sv_rv_relative_error": safe_float(metrics.get("sv_rv_relative_error")),
                "lv_p_max_mmHg": safe_float(metrics.get("lv_p_max_mmHg")),
                "rv_p_max_mmHg": safe_float(metrics.get("rv_p_max_mmHg")),
                "mean_p_la_mmHg": safe_float(metrics.get("mean_p_la_mmHg")),
                "mean_p_ra_mmHg": safe_float(metrics.get("mean_p_ra_mmHg")),
                "n_violations": len(violations),
                "all_constraints_satisfied": stage.get("all_constraints_satisfied"),
                "lambda_cco": lambdas.get("lambda_cco"),
                "lambda_cor": lambdas.get("lambda_cor"),
                "lambda_dom": lambdas.get("lambda_dom"),
                "lambda_pressure": lambdas.get("lambda_pressure"),
                "lambda_sv": lambdas.get("lambda_sv"),
                "lambda_ventricular_pressure": lambdas.get("lambda_ventricular_pressure"),
            }
        )
    return pd.DataFrame(rows)


def export_tables(output_dir: Path, **dfs: pd.DataFrame) -> None:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    name_map = {
        "biomarkers": "biomarkers.csv",
        "constraints": "constraints.csv",
        "parameters": "parameters.csv",
        "losses": "losses.csv",
        "stage_progression": "stage_progression.csv",
        "run_summary": "run_summary.csv",
    }
    for key, df in dfs.items():
        if df is None:
            continue
        filename = name_map.get(key, f"{key}.csv")
        df.to_csv(output_dir / filename, index=False)


def check_patient_ids(single: dict, adaptive: dict) -> str | None:
    s_id = single.get("patient", {}).get("study_id")
    a_id = adaptive.get("patient", {}).get("study_id")
    if s_id is not None and a_id is not None and s_id != a_id:
        return f"Patient ID mismatch: single={s_id}, adaptive={a_id}"
    return None
