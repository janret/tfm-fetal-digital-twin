"""Patient-specific parameter subset selection from Sobol SA (PSS methodology)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

DEFAULT_SA_RESULTS_DIR = _PROJECT_ROOT / "SA" / "results_sobol_only"

# Clinical optimisation target -> Sobol stats file stem (when names differ).
SA_METRIC_ALIASES: Dict[str, str] = {
    "PI_AoI": "PI_AI",
    "RI_AoI": "PI_AI",
    "PSV_AoI": "PI_AI",
    "EDV_AoI": "PI_AI",
    "ICT_LV": "MPI_LV",
    "ET_LV": "MPI_LV",
    "IRT_LV": "MPI_LV",
}

BIOMARKER_WEIGHTS: Dict[str, float] = {
    "PI_UA": 2.0,
    "PI_MCA": 2.0,
    "PI_DV": 2.0,
    "PI_AI": 2.0,
    "PI_AoI": 2.0,
    "CPR": 2.0,
    "RI_UA": 2.0,
    "RI_MCA": 2.0,
    "RI_AoI": 2.0,
    "MPI_LV": 1.0,
    "PSV_UA": 1.0,
    "PSV_MCA": 1.0,
    "PSV_AoI": 1.0,
    "EDV_UA": 1.0,
    "EDV_MCA": 1.0,
    "EDV_AoI": 1.0,
    "DV_S_peak": 1.0,
    "DV_D_peak": 1.0,
    "DV_a_wave": 1.0,
    "Qo_mean_AI": 1.0,
    "AI_IFI": 1.0,
    "ICT_LV": 1.0,
    "ET_LV": 1.0,
    "IRT_LV": 1.0,
}

MIN_PARAMETER_SUBSET_K = 3


def cma_es_default_popsize(n_params: int) -> int:
    n = max(1, int(n_params))
    return int(4 + math.floor(3 * math.log(n)))


def clinical_metric_to_sa_metric(metric: str) -> str:
    return SA_METRIC_ALIASES.get(str(metric), str(metric))


def biomarker_weight(metric: str) -> float:
    name = str(metric)
    if name in BIOMARKER_WEIGHTS:
        return float(BIOMARKER_WEIGHTS[name])
    sa_name = clinical_metric_to_sa_metric(name)
    if sa_name in BIOMARKER_WEIGHTS:
        return float(BIOMARKER_WEIGHTS[sa_name])
    if name == "CPR" or name.startswith("PI_") or name.startswith("RI_"):
        return 2.0
    return 1.0


def _load_st_series(sa_dir: Path, sa_metric: str) -> Dict[str, float]:
    flat_path = sa_dir / f"sobol_stats_{sa_metric}.csv"
    if not flat_path.exists():
        return {}

    st_by_param: Dict[str, float] = {}
    try:
        with open(flat_path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                return {}
            st_col = header.index("ST") if "ST" in header else 3
            for row in reader:
                if len(row) <= st_col:
                    continue
                pname = row[0].strip()
                if not pname:
                    continue
                if not pname.startswith("Parameters."):
                    pname = f"Parameters.{pname}"
                try:
                    st_val = float(row[st_col])
                except Exception:
                    continue
                if np.isfinite(st_val):
                    st_by_param[pname] = st_val
    except Exception:
        return {}
    return st_by_param


def compute_parameter_importance(
    active_metrics: Sequence[str],
    sa_dir: Path,
    universe: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, float], List[str]]:
    """Return I_j per parameter and SA metrics that were missing on disk."""
    universe_set = set(universe) if universe is not None else None
    importance_sq: Dict[str, float] = {}
    missing_sa_metrics: List[str] = []

    for clinical_metric in active_metrics:
        sa_metric = clinical_metric_to_sa_metric(clinical_metric)
        st_by_param = _load_st_series(sa_dir, sa_metric)
        if not st_by_param:
            if sa_metric not in missing_sa_metrics:
                missing_sa_metrics.append(sa_metric)
            continue

        weight = biomarker_weight(clinical_metric)
        for pname, st_val in st_by_param.items():
            if universe_set is not None and pname not in universe_set:
                continue
            importance_sq[pname] = importance_sq.get(pname, 0.0) + weight * (float(st_val) ** 2)

    importance = {p: math.sqrt(v) for p, v in importance_sq.items()}
    return importance, missing_sa_metrics


def resolve_k_for_optimization(
    n_active_biomarkers: int,
    n_penalties_or_constraints: int,
    universe_size: int,
    *,
    min_k: int = MIN_PARAMETER_SUBSET_K,
) -> int:
    """
    Parameter subset size: biomarkers to optimize + active penalties/constraints.

    K = n_biomarkers + n_penalties_or_constraints (capped by universe size).
    """
    if universe_size <= 0:
        return max(1, min_k)
    k = int(n_active_biomarkers) + int(n_penalties_or_constraints)
    return max(min_k, min(k, int(universe_size)))


def resolve_k_for_active_biomarkers(
    n_active_biomarkers: int,
    universe_size: int,
    *,
    min_k: int = MIN_PARAMETER_SUBSET_K,
    n_penalties_or_constraints: int = 0,
) -> int:
    """Backward-compatible alias; prefer ``resolve_k_for_optimization``."""
    return resolve_k_for_optimization(
        n_active_biomarkers,
        n_penalties_or_constraints,
        universe_size,
        min_k=min_k,
    )


def select_parameters_for_patient(
    active_metrics: Sequence[str],
    universe: Sequence[str],
    sa_dir: Optional[Path] = None,
    *,
    min_k: int = MIN_PARAMETER_SUBSET_K,
    n_penalties_or_constraints: int = 0,
    selection_mode: str = "pss_active_biomarkers",
) -> Dict[str, object]:
    """Select top-K parameters by PSS importance over *active* biomarkers only."""
    active_list = sorted({str(m) for m in active_metrics})
    sa_path = (sa_dir or DEFAULT_SA_RESULTS_DIR).resolve()
    universe_list = list(universe)

    importance, missing_sa = compute_parameter_importance(
        active_list, sa_path, universe=universe_list
    )
    k = resolve_k_for_optimization(
        len(active_list),
        int(n_penalties_or_constraints),
        len(universe_list),
        min_k=min_k,
    )

    ranked = sorted(
        universe_list,
        key=lambda p: (-importance.get(p, 0.0), universe_list.index(p)),
    )
    selected = ranked[: min(k, len(ranked))]

    top_importance = [
        {"parameter": p, "I_j": float(importance.get(p, 0.0))}
        for p in selected
    ]

    return {
        "k": len(selected),
        "k_requested": k,
        "active_biomarkers": active_list,
        "parameters": selected,
        "selection_mode": selection_mode,
        "sa_dir": str(sa_path),
        "missing_sa_metrics": missing_sa,
        "top_importance": top_importance,
        "n_penalties_or_constraints": int(n_penalties_or_constraints),
        "formula": (
            "K = n_biomarkers + n_penalties_or_constraints; "
            "I_j = sqrt(sum_i w_i * ST_ij^2) over active clinical targets"
        ),
    }


def format_optimization_summary_log(k: int, active_metrics: Sequence[str]) -> str:
    metrics = ", ".join(sorted({str(m) for m in active_metrics}))
    return f"Optimizing with K={int(k)} parameters based on active targets: [{metrics}]"
