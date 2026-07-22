#!/usr/bin/env python3
"""
Parameter Subset Selection (PSS) — Step 1: rank SA parameters for CMA-ES calibration.

Reads Sobol total-order indices from SA/results_sobol_only, computes
clinical priority-weighted Euclidean aggregate importance I_j, and writes nested
parameter sets A (K=10), B (K=19), C (K=28).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def cma_es_default_popsize(n_params: int) -> int:
    n = max(1, int(n_params))
    return int(4 + math.floor(3 * math.log(n)))


_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

DEFAULT_OPT_PARAM_NAMES = [
    "Parameters.Amref_la",
    "Parameters.Amref_lv",
    "Parameters.Amref_rv",
    "Parameters.Amref_ra",
    "Parameters.BdAoA",
    "Parameters.Bisthm",
    "Parameters.Risthm",
    "Parameters.Cisthm",
    "Parameters.Listhm",
    "Parameters.C_L_br",
    "Parameters.C_R_br",
    "Parameters.Cleg",
    "Parameters.Kdv_fo",
    "Parameters.R_L_br",
    "Parameters.R_R_br",
    "Parameters.Rdv_fo",
    "Parameters.Rfa",
    "Parameters.Rha",
    "Parameters.Rhv",
    "Parameters.Rivc_la",
    "Parameters.Rivc_ra",
    "Parameters.Rlung",
    "Parameters.Rpa",
    "Parameters.Rplac",
    "Parameters.Rplac_prox",
    "Parameters.Rua",
    "Parameters.Vwall_la",
    "Parameters.p_trise_a",
    "Parameters.p_trise_v",
]

# SA metric name -> clinical priority weight w_i (aligned with optimise.py groups)
# w=2.0: dimensionless indices — PI, CPR, RI (matches optimise.py lambda_dimensionless)
# w=1.0: velocity + timing proxies (matches lambda_velocity / lambda_timing)
BIOMARKER_WEIGHTS: Dict[str, float] = {
    "PI_UA": 2.0,
    "PI_MCA": 2.0,
    "PI_DV": 2.0,
    "PI_AI": 2.0,
    "CPR": 2.0,
    "RI_UA": 2.0,
    "RI_MCA": 2.0,
    "MPI_LV": 1.0,
    "PSV_UA": 1.0,
    "PSV_MCA": 1.0,
    "EDV_UA": 1.0,
    "EDV_MCA": 1.0,
    "DV_S_peak": 1.0,
    "DV_D_peak": 1.0,
    "DV_a_wave": 1.0,
    "Qo_mean_AI": 1.0,
    "AI_IFI": 1.0,
}

N_BIOMARKERS = 19


def _load_st_series(sa_dir: Path, metric: str) -> Optional[pd.Series]:
    path = sa_dir / f"sobol_stats_{metric}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    if "ST" not in df.columns:
        return None
    series = df["ST"].copy()
    series.index = series.index.map(
        lambda x: x if str(x).startswith("Parameters.") else f"Parameters.{x}"
    )
    return series


def _load_param_info(sa_dir: Path) -> Dict[str, Dict[str, str]]:
    hier_files = list(sa_dir.glob("sobol_hier_*/level1_parameters.csv"))
    if not hier_files:
        return {}
    df = pd.read_csv(hier_files[0])
    info: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        pname = str(row["Parameter"])
        if not pname.startswith("Parameters."):
            pname = f"Parameters.{pname}"
        info[pname] = {
            "group": str(row.get("Group", "Unknown")),
            "subgroup": str(row.get("Subgroup", "")),
        }
    return info


def _load_sa_param_universe(sa_config_path: Path) -> List[str]:
    with open(sa_config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    params_cfg = cfg.get("parameters", {})
    names = []
    for pname, meta in params_cfg.items():
        variation = meta.get("variation", {})
        if variation.get("bounds_multiplier"):
            names.append(pname)
    return sorted(names)


def compute_importance_scores(sa_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    """Return ranked DataFrame and list of missing SA metrics."""
    missing_metrics: List[str] = []
    st_by_metric: Dict[str, pd.Series] = {}

    for metric in BIOMARKER_WEIGHTS:
        series = _load_st_series(sa_dir, metric)
        if series is None:
            missing_metrics.append(metric)
            continue
        st_by_metric[metric] = series

    if not st_by_metric:
        raise FileNotFoundError(f"No Sobol stats found under {sa_dir}")

    combined = pd.DataFrame(st_by_metric)
    param_info = _load_param_info(sa_dir)

    rows = []
    for param in combined.index:
        i_dimensionless = i_velocity = 0.0
        for metric, weight in BIOMARKER_WEIGHTS.items():
            if metric not in st_by_metric:
                continue
            st_val = float(combined.at[param, metric])
            if not np.isfinite(st_val):
                st_val = 0.0
            contrib = weight * (st_val ** 2)
            if weight >= 2.0:
                i_dimensionless += contrib
            else:
                i_velocity += contrib

        i_total_sq = i_dimensionless + i_velocity
        i_j = math.sqrt(i_total_sq)

        info = param_info.get(param, {})
        rows.append(
            {
                "parameter": param,
                "I_j": i_j,
                "I_j_dimensionless": math.sqrt(i_dimensionless),
                "I_j_velocity": math.sqrt(i_velocity),
                "max_ST": float(combined.loc[param].max()),
                "n_biomarkers_above_0.05": int((combined.loc[param] > 0.05).sum()),
                "in_DEFAULT_OPT": param in DEFAULT_OPT_PARAM_NAMES,
                "group": info.get("group", "Unknown"),
                "subgroup": info.get("subgroup", ""),
            }
        )

    df = pd.DataFrame(rows).sort_values("I_j", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df, missing_metrics


def build_parameter_sets(
    ranking: pd.DataFrame,
    universe: List[str],
    n_biomarkers: int = N_BIOMARKERS,
) -> Dict[str, object]:
    k_low = round(n_biomarkers / 2)
    k_mid = n_biomarkers
    k_high = n_biomarkers + math.ceil(n_biomarkers / 2)

    ranked_params = [p for p in ranking["parameter"] if p in universe]

    def top_k(k: int) -> List[str]:
        return ranked_params[: min(k, len(ranked_params))]

    sets = {
        "A": {
            "K": k_low,
            "label": "Conservative",
            "parameters": top_k(k_low),
            "cma_es_popsize": cma_es_default_popsize(k_low),
        },
        "B": {
            "K": k_mid,
            "label": "Balanced",
            "parameters": top_k(k_mid),
            "cma_es_popsize": cma_es_default_popsize(k_mid),
        },
        "C": {
            "K": k_high,
            "label": "Aggressive",
            "parameters": top_k(k_high),
            "cma_es_popsize": cma_es_default_popsize(k_high),
        },
    }

    assert set(sets["A"]["parameters"]) <= set(sets["B"]["parameters"])
    assert set(sets["B"]["parameters"]) <= set(sets["C"]["parameters"])

    return {
        "n_biomarkers": n_biomarkers,
        "formula": "I_j = sqrt(sum_i w_i * ST_ij^2)",
        "biomarker_weights": BIOMARKER_WEIGHTS,
        "sets": sets,
        "seeds": [42, 123, 456],
        "patients": [814, 952, 933, 924],
    }


def plot_ranking(ranking: pd.DataFrame, output_path: Path, top_n: int = 30) -> None:
    top = ranking.head(top_n).sort_values("I_j", ascending=True)
    labels = [
        f"{row['parameter'].replace('Parameters.', '')}  [{row['group']}]"
        for _, row in top.iterrows()
    ]
    colors = ["#1565c0" if row["in_DEFAULT_OPT"] else "#ef6c00" for _, row in top.iterrows()]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.22)))
    ax.barh(labels, top["I_j"], color=colors)
    ax.set_xlabel("Aggregate importance I_j")
    ax.set_title(f"PSS parameter ranking — top {top_n}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="PSS Step 1: rank parameters from Sobol SA")
    parser.add_argument(
        "--sa-dir",
        type=Path,
        default=_PROJECT_ROOT / "SA" / "results_sobol_only",
    )
    parser.add_argument(
        "--sa-config",
        type=Path,
        default=_PROJECT_ROOT / "SA" / "sa_constraints_config.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_SCRIPT_DIR / "pss_results",
    )
    parser.add_argument("--n-biomarkers", type=int, default=N_BIOMARKERS)
    parser.add_argument("--top-n-plot", type=int, default=30)
    parser.add_argument("--no-plot", action="store_true", help="Skip PNG bar chart")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    universe = _load_sa_param_universe(args.sa_config)
    ranking, missing = compute_importance_scores(args.sa_dir)

    ranking = ranking[ranking["parameter"].isin(universe)].reset_index(drop=True)
    ranking["rank"] = ranking.index + 1

    param_sets = build_parameter_sets(ranking, universe, n_biomarkers=args.n_biomarkers)

    ranking_path = args.output_dir / "parameter_ranking.csv"
    ranking.to_csv(ranking_path, index=False)

    sets_path = args.output_dir / "parameter_sets.json"
    with open(sets_path, "w", encoding="utf-8") as f:
        json.dump(param_sets, f, indent=2)

    plot_path = args.output_dir / "parameter_ranking.png"
    if not args.no_plot:
        plot_ranking(ranking, plot_path, top_n=args.top_n_plot)

    print(f"Wrote {ranking_path} ({len(ranking)} parameters)")
    print(f"Wrote {sets_path}")
    print(f"Wrote {plot_path}")
    if missing:
        print(f"Warning: missing SA metrics: {missing}")
    for label, meta in param_sets["sets"].items():
        params = meta["parameters"]
        n_new = sum(1 for p in params if p not in DEFAULT_OPT_PARAM_NAMES)
        print(
            f"  Set {label}: K={meta['K']}, lambda={meta['cma_es_popsize']}, "
            f"n_outside_DEFAULT={n_new}"
        )
    print("\nTop 10 parameters:")
    print(ranking.head(10)[["rank", "parameter", "I_j", "group", "in_DEFAULT_OPT"]].to_string(index=False))


if __name__ == "__main__":
    main()
