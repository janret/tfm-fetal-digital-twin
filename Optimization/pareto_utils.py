"""
Pareto front utilities: normalization, knee selection, export for analyze.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from moo_constraints import is_feasible

EPS = 1e-12

ANGLE_INDEPENDENT_METRICS = ("CPR", "PI_UA", "PI_MCA", "PI_DV", "PI_AoI", "RI_UA", "RI_MCA", "RI_AoI")
TIMING_METRICS = ("ICT_LV", "ET_LV", "IRT_LV")

# Keys in the objective record that are NOT model outputs
_RECORD_INTERNAL_KEYS = {
    "primary_loss", "loss_dimensionless", "loss_velocity", "loss_timing",
    "mean_angle_independent", "mean_angle_dependent", "mean_timing",
    "lambda_dimensionless", "lambda_velocity", "lambda_timing", "timing_in_primary",
    "cco_penalty", "cco_sim", "co_lv", "co_rv", "cco_target",
    "cor_penalty", "coronary_fraction_sim", "coronary_target",
    "q_cor_mean_ml_s", "q_lvo_mean_ml_s", "q_rvo_mean_ml_s",
    "dominance_penalty", "co_rv_lv_ratio", "dominance_target",
    "pressure_penalty", "mean_p_la_mmHg", "mean_p_ra_mmHg",
    "sv_penalty", "sv_lv_sim_ml", "sv_rv_sim_ml",
    "sv_lv_target_ml", "sv_rv_target_ml", "hr_target_bpm",
    "sv_lv_penalty_term", "sv_rv_penalty_term",
    "sv_rv_dominance_fraction", "cco_sim_from_sv_ml_min",
    "cco_target_from_sv_ml_min",
    "lv_edv_ml", "rv_edv_ml", "lv_ef", "rv_ef",
    "ventricular_pressure_penalty", "ventricular_peak_pressure_penalty",
    "ventricular_baseline_pressure_penalty",
    "lv_p_max_mmHg", "rv_p_max_mmHg",
    "lv_pressure_wave_penalty", "rv_pressure_wave_penalty",
    "ventricular_peak_target_mmHg",
    "sarc_penalty", "reg_penalty", "brain_penalty",
    "ga_param_penalty", "ga_weight",
    "cardiac_timing_penalty", "lambda_cardiac_timing",
    "ict_lv_sim_s", "et_lv_sim_s", "irt_lv_sim_s", "mpi_lv_sim",
    "cardiac_timing_method_lv",
    "mpi_consistency_residual",
    "objective",
    "moo_F", "moo_G",
    "moo_f_angle_independent", "moo_f_angle_dependent", "moo_f_timing",
    "moo_objective_formulation", "moo_objective_names",
    "moo_f_doppler", "moo_f_cardiac", "moo_f_reg",
    "feasible",
}


def _extract_model_outputs_from_record(
    record: Mapping[str, Any],
    param_names: Sequence[str],
) -> Dict[str, Any]:
    """Extract model output metrics from an objective record.

    Filters out parameter names and internal bookkeeping keys,
    returning only the model output metrics (PI_*, PSV_*, CPR, etc.).
    """
    param_set = set(param_names)
    outputs: Dict[str, Any] = {}
    for key, val in record.items():
        if key in param_set:
            continue
        if key in _RECORD_INTERNAL_KEYS:
            continue
        # Skip keys starting with 'sa_rc_' (SA constraint coupling)
        if isinstance(key, str) and key.startswith("sa_rc_"):
            continue
        # Only include numeric values
        try:
            outputs[key] = float(val)
        except (TypeError, ValueError):
            continue
    return outputs


def _json_ready(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def normalize_objectives(
    F: np.ndarray,
    *,
    feasible_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-objective min-max normalization to [0, 1] on the provided set."""
    F = np.asarray(F, dtype=np.float64)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if feasible_mask is not None:
        subset = F[np.asarray(feasible_mask, dtype=bool)]
        if subset.size == 0:
            subset = F
    else:
        subset = F
    f_min = np.min(subset, axis=0)
    f_max = np.max(subset, axis=0)
    denom = np.maximum(f_max - f_min, EPS)
    return (F - f_min) / denom


def knee_index_normalized_ideal(F: np.ndarray, feasible_mask: Optional[np.ndarray] = None) -> int:
    F_norm = normalize_objectives(F, feasible_mask=feasible_mask)
    if feasible_mask is not None:
        indices = np.where(np.asarray(feasible_mask, dtype=bool))[0]
        if indices.size == 0:
            indices = np.arange(F.shape[0])
    else:
        indices = np.arange(F.shape[0])
    sub = F_norm[indices]
    dist = np.linalg.norm(sub, axis=1)
    return int(indices[int(np.argmin(dist))])


def select_index(
    F: np.ndarray,
    method: str = "knee",
    *,
    feasible_mask: Optional[np.ndarray] = None,
    index: Optional[int] = None,
    formulation: Optional[Mapping[str, Any]] = None,
) -> int:
    if index is not None:
        return int(index)
    F = np.asarray(F, dtype=np.float64)
    mode = str((formulation or {}).get("mode", "grouped")).lower()
    grouped_methods = {
        "min-angle-independent",
        "min-doppler",
        "min-f1",
        "min-angle-dependent",
        "min-velocity",
        "min-f2",
        "min-timing",
        "min-f3",
    }
    if method in grouped_methods and mode != "grouped":
        raise ValueError(
            f"Selection method '{method}' requires grouped MOO formulation; "
            f"current formulation is '{mode}'."
        )
    if method in ("min-angle-independent", "min-doppler", "min-f1"):
        return int(np.argmin(F[:, 0]))
    if method in ("min-angle-dependent", "min-velocity", "min-f2"):
        return int(np.argmin(F[:, 1]))
    if method in ("min-timing", "min-f3"):
        if F.shape[1] < 3:
            raise ValueError("min-timing requires three-objective formulation")
        return int(np.argmin(F[:, 2]))
    return knee_index_normalized_ideal(F, feasible_mask=feasible_mask)


def _key_biomarkers(record: Mapping[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in (*ANGLE_INDEPENDENT_METRICS, *TIMING_METRICS):
        if key in record:
            try:
                out[key] = float(record[key])
            except (TypeError, ValueError):
                pass
    return out


def summarize_front_extremes(
    F: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    *,
    formulation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    F = np.asarray(F, dtype=np.float64)
    if F.size == 0:
        return {}
    if F.ndim == 1:
        F = F.reshape(1, -1)

    objective_names = list((formulation or {}).get("objective_names") or [])
    mode = str((formulation or {}).get("mode", "grouped")).lower()
    if not objective_names:
        if mode == "grouped" or F.shape[1] == 3:
            objective_names = ["angle_independent", "angle_dependent", "lv_timing"]
        else:
            objective_names = [f"objective_{i + 1}" for i in range(F.shape[1])]

    extremes: Dict[str, Any] = {}
    for idx_obj, name in enumerate(objective_names):
        if idx_obj >= F.shape[1]:
            break
        min_idx = int(np.argmin(F[:, idx_obj]))
        key = f"min_f_{name}"
        extremes[key] = {
            "index": min_idx,
            "objective_index": idx_obj,
            "objective_name": name,
            "F": F[min_idx].tolist(),
            "key_biomarkers": _key_biomarkers(records[min_idx]),
        }
    return extremes


def build_moo_meta(
    *,
    formulation: Mapping[str, Any],
    algorithm: Mapping[str, Any],
    F: np.ndarray,
    G: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    selected_index: int,
    selection_method: str,
) -> Dict[str, Any]:
    F = np.asarray(F, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if G.ndim == 1:
        G = G.reshape(1, -1)
    feasible_mask = np.array([is_feasible(g) for g in G], dtype=bool)
    F_norm = normalize_objectives(F, feasible_mask=feasible_mask)
    sel_F_norm = F_norm[selected_index]
    dist = float(np.linalg.norm(sel_F_norm))
    return {
        "formulation": dict(formulation),
        "algorithm": dict(algorithm),
        "constraint_names": list(formulation.get("constraint_names", [])),
        "front_summary": {
            "n_feasible": int(np.sum(feasible_mask)),
            "n_total": int(F.shape[0]),
            "extremes": summarize_front_extremes(F, records, formulation=formulation),
        },
        "selection": {
            "method": selection_method,
            "selected_index": int(selected_index),
            "F_raw": F[selected_index].tolist(),
            "F_normalized": sel_F_norm.tolist(),
            "distance_to_ideal": dist,
            "feasible": bool(feasible_mask[selected_index]),
            "rationale": (
                "auto compromise on normalized objectives; "
                "override with analyze_pareto.py --select-index or --select-method"
            ),
        },
    }


def export_knee_optimization_results(
    *,
    pareto_payload: Mapping[str, Any],
    selected_index: int,
    output_path: Path,
    base_results_template: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Write optimization_results.json compatible with analyze.py from a Pareto member.
    """
    X = np.asarray(pareto_payload["X"], dtype=np.float64)
    records = pareto_payload.get("records") or []
    record = dict(records[selected_index])
    param_names: List[str] = list(pareto_payload.get("parameter_names") or [])
    x_sel = X[selected_index]

    optimized_params = {p: float(record[p]) for p in param_names if p in record}

    results: Dict[str, Any] = dict(base_results_template or {})
    results["optimization"] = {
        **(results.get("optimization") or {}),
        "algorithm": "NSGA-II",
        "moo_selected_index": int(selected_index),
    }
    optimized_outputs_raw = _extract_model_outputs_from_record(record, param_names)
    results["optimized"] = {
        "parameters": optimized_params,
        "parameters_normalized": {
            p: float(x_sel[i]) for i, p in enumerate(param_names)
        },
        "outputs_raw": {k: _json_ready(v) for k, v in optimized_outputs_raw.items()},
        "outputs_with_velocity": {k: _json_ready(v) for k, v in optimized_outputs_raw.items()},
        "objective_record": record,
        "moo_F": record.get("moo_F"),
        "moo_G": record.get("moo_G"),
    }
    if "patient_metrics" in pareto_payload:
        results["patient_metrics"] = pareto_payload["patient_metrics"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def save_pareto_front(
    path: Path,
    *,
    X: np.ndarray,
    F: np.ndarray,
    G: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    parameter_names: Sequence[str],
    formulation: Mapping[str, Any],
    patient_metrics: Optional[Mapping[str, Any]] = None,
) -> None:
    feasible_mask = [bool(is_feasible(g)) for g in G]
    F_norm = normalize_objectives(F, feasible_mask=np.asarray(feasible_mask, dtype=bool))
    payload = {
        "X": np.asarray(X, dtype=np.float64).tolist(),
        "F_raw": np.asarray(F, dtype=np.float64).tolist(),
        "F_normalized": F_norm.tolist(),
        "G": np.asarray(G, dtype=np.float64).tolist(),
        "feasible_mask": feasible_mask,
        "records": [dict(r) for r in records],
        "parameter_names": list(parameter_names),
        "formulation": dict(formulation),
        "patient_metrics": dict(patient_metrics or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_ready(payload), fh, indent=2)
