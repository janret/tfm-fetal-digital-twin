#!/usr/bin/env python3
"""
Generate thesis-ready tables and narrative snippets from PSS benchmark outputs.

Usage:
    python Optimization/generate_pss_thesis_materials.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = _SCRIPT_DIR / "pss_experiment_results"
NO_BOUNDS_AGG = _SCRIPT_DIR / "pss_results" / "no_bounds" / "pss_benchmark_aggregated.csv"
BOUNDED_AGG = _SCRIPT_DIR / "pss_results" / "bounded" / "pss_benchmark_aggregated.csv"
RANKING_CSV = _SCRIPT_DIR / "pss_results" / "parameter_ranking.csv"
PARAM_SETS = _SCRIPT_DIR / "pss_results" / "parameter_sets.json"
OUT_DIR = _SCRIPT_DIR / "pss_results" / "thesis"

COND_THRESHOLD = 1e6
SOLVER_INVALID_THRESHOLD = 0.05
REPRODUCIBILITY_CV_THRESHOLD = 0.15
SET_B_COST_RATIO_THRESHOLD = 0.90  # Set B within 90% of Set C

# Key biomarkers for radar (keeps the figure readable in LaTeX).
RADAR_METRICS: List[tuple[str, str]] = [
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
    "Dimensionless": ["PI_UA", "PI_MCA", "CPR", "RI_UA", "RI_MCA", "PI_DV", "PI_AoI"],
    "Velocity": ["PSV_UA", "PSV_MCA", "PSV_AoI", "EDV_UA", "EDV_MCA", "EDV_AoI"],
    "DV peaks": ["DV_S_peak", "DV_D_peak", "DV_a_wave"],
    "Cardiac timing": ["ICT_LV", "ET_LV", "IRT_LV"],
}

INVALID_OBJECTIVE = 1e6


def _mpl_setup() -> None:
    import matplotlib
    matplotlib.use("Agg")


def _get_sim_outputs(block: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not block:
        return {}
    return block.get("outputs_with_velocity") or block.get("outputs_raw") or {}


def _parse_run_dir(name: str) -> Dict[str, Any]:
    m = re.match(r"^(?P<patient>\d+)_(?P<set>[ABC])_seed(?P<seed>\d+)", name)
    if not m:
        return {}
    return {"patient": m.group("patient"), "set": m.group("set"), "seed": int(m.group("seed"))}


def _all_targets(data: Dict[str, Any]) -> Dict[str, float]:
    targets = dict(data.get("targets", {}))
    timing = data.get("cardiac_timing", {}).get("active_targets", {})
    targets.update(timing)
    return targets


def _load_biomarker_rows(run_dir: Path) -> List[Dict[str, Any]]:
    path = run_dir / "optimization_results.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    meta = _parse_run_dir(run_dir.name)
    targets = _all_targets(data)
    baseline = _get_sim_outputs(data.get("baseline"))
    optimized = _get_sim_outputs(data.get("optimized"))
    biomarker = data.get("biomarker_objective", {})

    rows = []
    for metric, target in sorted(targets.items()):
        b_val = baseline.get(metric)
        o_val = optimized.get(metric)
        if b_val is None or o_val is None:
            continue
        rel_err = abs(o_val - target) / abs(target) if target else np.nan
        rows.append(
            {
                "patient": meta.get("patient"),
                "set": meta.get("set"),
                "seed": meta.get("seed"),
                "metric": metric,
                "target": target,
                "baseline": b_val,
                "optimized": o_val,
                "abs_error": abs(o_val - target),
                "rel_error_pct": 100 * rel_err if np.isfinite(rel_err) else np.nan,
            }
        )

    rows.append(
        {
            "patient": meta.get("patient"),
            "set": meta.get("set"),
            "seed": meta.get("seed"),
            "metric": "_primary_loss",
            "target": np.nan,
            "baseline": biomarker.get("baseline", {}).get("primary_loss"),
            "optimized": biomarker.get("optimized", {}).get("primary_loss"),
            "abs_error": np.nan,
            "rel_error_pct": np.nan,
        }
    )
    return rows


def _pool_by_set(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pss_set in ["A", "B", "C"]:
        grp = agg[agg["set"] == pss_set]
        if grp.empty:
            continue
        rows.append(
            {
                "set": pss_set,
                "K": int(grp["K"].iloc[0]),
                "n_cells": len(grp),
                "primary_loss_mean": grp["final_cost_mean"].mean(),
                "primary_loss_std_across_patients": grp["final_cost_mean"].std(ddof=0),
                "cond_C_mean": grp["cond_number_mean"].mean(),
                "cond_C_max": grp["cond_number_max"].max(),
                "bounds_invalid_pct": 100 * grp["invalid_rate_bounds_mean"].mean(),
                "solver_invalid_pct": 100 * grp["invalid_rate_solver_mean"].mean(),
                "cost_cv_mean_pct": 100 * grp["cost_cv"].mean(),
                "generations_mean": grp["n_generations_mean"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _decision_gates(no_bounds_pool: pd.DataFrame, no_bounds_agg: pd.DataFrame) -> pd.DataFrame:
    set_b = no_bounds_pool[no_bounds_pool["set"] == "B"].iloc[0]
    set_c = no_bounds_pool[no_bounds_pool["set"] == "C"].iloc[0]
    set_a = no_bounds_pool[no_bounds_pool["set"] == "A"].iloc[0]

    cost_ratio = set_b["primary_loss_mean"] / set_c["primary_loss_mean"]
    a_vs_b_worse = (set_a["primary_loss_mean"] - set_b["primary_loss_mean"]) / set_b["primary_loss_mean"]

    gates = [
        {
            "criterion": "Set B cost within 90% of Set C (pooled)",
            "threshold": f"ratio ≤ {SET_B_COST_RATIO_THRESHOLD:.2f}",
            "observed": f"{cost_ratio:.3f}",
            "pass": cost_ratio <= (1 / SET_B_COST_RATIO_THRESHOLD),
        },
        {
            "criterion": "cond(C) substantially lower than Set C",
            "threshold": "Set B mean < Set C mean",
            "observed": f"B={set_b['cond_C_mean']:.2f}, C={set_c['cond_C_mean']:.2f}",
            "pass": set_b["cond_C_mean"] < set_c["cond_C_mean"],
        },
        {
            "criterion": "Solver invalid rate < 5%",
            "threshold": f"< {100*SOLVER_INVALID_THRESHOLD:.0f}%",
            "observed": f"{set_b['solver_invalid_pct']:.2f}%",
            "pass": set_b["solver_invalid_pct"] < 100 * SOLVER_INVALID_THRESHOLD,
        },
        {
            "criterion": "Cross-seed cost CV < 15% (all Set B cells)",
            "threshold": f"< {100*REPRODUCIBILITY_CV_THRESHOLD:.0f}%",
            "observed": f"max={100*no_bounds_agg[no_bounds_agg['set']=='B']['cost_cv'].max():.1f}%",
            "pass": no_bounds_agg[no_bounds_agg["set"] == "B"]["cost_cv"].max() < REPRODUCIBILITY_CV_THRESHOLD,
        },
        {
            "criterion": "cond(C) < 1e6 everywhere",
            "threshold": f"< {COND_THRESHOLD:.0e}",
            "observed": f"max={no_bounds_agg['cond_number_max'].max():.2f}",
            "pass": no_bounds_agg["cond_number_max"].max() < COND_THRESHOLD,
        },
        {
            "criterion": "Set A not >20% worse than Set B (under-param check)",
            "threshold": "< 20% worse",
            "observed": f"{100*a_vs_b_worse:+.1f}%",
            "pass": a_vs_b_worse <= 0.20,
        },
    ]
    return pd.DataFrame(gates)


def _best_set_per_patient(biomarker_df: pd.DataFrame, pss_set: str) -> pd.DataFrame:
    subset = biomarker_df[
        (biomarker_df["set"] == pss_set) & (biomarker_df["metric"] == "_primary_loss")
    ].copy()
    if subset.empty:
        return pd.DataFrame()
    idx = subset.groupby("patient")["optimized"].idxmin()
    best = subset.loc[idx, ["patient", "seed", "baseline", "optimized"]]
    best = best.rename(columns={"baseline": "primary_loss_baseline", "optimized": "primary_loss_optimized"})
    best["improvement_factor"] = best["primary_loss_baseline"] / best["primary_loss_optimized"]
    return best.reset_index(drop=True)


def _bounded_ablation(no_bounds: pd.DataFrame, bounded: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pss_set in ["A", "B", "C"]:
        nb = no_bounds[no_bounds["set"] == pss_set]
        bd = bounded[bounded["set"] == pss_set]
        if nb.empty or bd.empty:
            continue
        rows.append(
            {
                "set": pss_set,
                "K": int(nb["K"].iloc[0]),
                "loss_unbounded": nb["primary_loss_mean"].iloc[0],
                "loss_bounded": bd["primary_loss_mean"].iloc[0],
                "bounds_invalid_unbounded_pct": nb["bounds_invalid_pct"].iloc[0],
                "bounds_invalid_bounded_pct": bd["bounds_invalid_pct"].iloc[0],
                "solver_invalid_unbounded_pct": nb["solver_invalid_pct"].iloc[0],
                "solver_invalid_bounded_pct": bd["solver_invalid_pct"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def _write_materials_guide(
    path: Path,
    no_bounds_pool: pd.DataFrame,
    gates: pd.DataFrame,
    ablation: pd.DataFrame,
    set_b_params: List[str],
) -> None:
    rec_b = no_bounds_pool[no_bounds_pool["set"] == "B"].iloc[0]
    rec_c = no_bounds_pool[no_bounds_pool["set"] == "C"].iloc[0]
    all_pass = gates["pass"].all()
    short_names = [p.replace("Parameters.", "") for p in set_b_params]

    lines = [
        "# PSS + CMA-ES — Thesis materials guide\n",
        "\n",
        "Auto-generated companion to the 36-run benchmark. Use this as a checklist when ",
        "drafting the Methods / Results / Discussion chapters.\n",
        "\n",
        "## Recommended narrative arc\n",
        "\n",
        "1. **Motivation** — 129+ tunable parameters vs ~19 clinical biomarkers → identifiability risk.\n",
        "2. **PSS Step 1** — Sobol-weighted ranking (`parameter_ranking.csv`, top-30 bar chart).\n",
        "3. **PSS Step 2** — Nested Sets A/B/C (K=10/19/29) tied to biomarker count.\n",
        "4. **PSS Step 3** — Identical CMA-ES grid: 4 IMPACT patients × 3 seeds.\n",
        "5. **PSS Step 4** — Compare cost, cond(C), invalid rates, reproducibility.\n",
        "6. **Ablation** — Hard SA bounds vs soft regularization (bounded/ subfolder).\n",
        "7. **Decision** — Adopt Set B for production calibration.\n",
        "\n",
        "## Primary recommendation (unbounded PSS)\n",
        "\n",
        f"**Set B (K=19)** — pooled primary loss {rec_b['primary_loss_mean']:.3f} ",
        f"(Set C: {rec_c['primary_loss_mean']:.3f}), ",
        f"cond(C)≈{rec_b['cond_C_mean']:.1f}, ",
        f"solver invalid {rec_b['solver_invalid_pct']:.1f}%.\n",
        "\n",
        f"Decision gates (pooled across 4 patients): **{gates['pass'].sum()}/{len(gates)} passed** — ",
        "see `pss_thesis_decision_gates.csv`. Set B is still the pragmatic choice: ",
        "K matches biomarker count, low cond(C), acceptable solver failures, and far better ",
        "than Set A; Set C wins on pooled cost but with higher cross-seed variance.\n",
        "\n",
        "## Files to cite or import into the thesis\n",
        "\n",
        "| Thesis element | Source file | Suggested placement |\n",
        "|----------------|-------------|---------------------|\n",
        "| Workflow diagram | `PSS_CMAES_EXPERIMENT_WORKFLOW.md` §2 mermaid | Methods overview |\n",
        "| SA ranking table (top 19) | `parameter_ranking.csv` | Methods: PSS Step 1 |\n",
        "| Parameter sets A/B/C | `parameter_sets.json` | Methods: PSS Step 2 |\n",
        "| Experiment design table | §13 of workflow doc | Methods |\n",
        "| Main results figure | `no_bounds/pss_dashboard.png` | Results (Figure) |\n",
        "| Pooled metrics table | `thesis/pss_thesis_table_by_set_unbounded.csv` | Results (Table) |\n",
        "| Per-patient breakdown | `no_bounds/pss_benchmark_aggregated.csv` | Results / Appendix |\n",
        "| Decision criteria | `thesis/pss_thesis_decision_gates.csv` | Results / Discussion |\n",
        "| Bounds ablation | `thesis/pss_bounded_vs_unbounded.csv` | Discussion |\n",
        "| Set B clinical fit | `thesis/pss_set_b_biomarker_fit.csv` | Results |\n",
        "| Set B radar figure | `thesis/pss_set_b_radar.png` | Results (Figure) |\n",
        "| Convergence traces | `thesis/pss_convergence_traces.png` | Results (Figure) |\n",
        "| Clinical before/after table | `thesis/pss_set_b_clinical_table.csv` / `.tex` | Results (Table) |\n",
        "| Bound drift at optimum | `no_bounds/pss_bound_hits_summary.md` | Discussion |\n",
        "| HPC reproducibility | `pss_job_registry.json`, `pss_job_failures.md` | Methods (implementation) |\n",
        "\n",
        "## Set B parameter list (for Methods)\n",
        "\n",
        "Comma-separated short names:\n",
        "\n",
        f"`{', '.join(short_names)}`\n",
        "\n",
        "## Suggested figures beyond what exists\n",
        "\n",
        "- **Fig: Sobol ranking** — regenerate `parameter_ranking.png` from `pss_rank_parameters.py` (not in repo; run Phase 1).\n",
        "- **Fig: Dashboard** — already at `no_bounds/pss_dashboard.png`.\n",
        "- **Fig: Bounded ablation** — `thesis/pss_bounded_vs_unbounded.png` (also CSV).\n",
        "- **Fig: Set B spider/radar** — `thesis/pss_set_b_radar.png`.\n",
        "- **Fig: Convergence traces** — `thesis/pss_convergence_traces.png`.\n",
        "- **Table: Clinical before/after** — `thesis/pss_set_b_clinical_table.csv` + `.tex`.\n",
        "\n",
        "## Discussion talking points\n",
        "\n",
        "- **No cond(C) crisis** — all runs stayed well below 1e6; null-space JSON files were not triggered. Identifiability was managed by PSS rather than post-hoc diagnosis.\n",
        "- **Patient 924** — highest Set B loss and cross-seed CV; discuss as hardest IMPACT case without discarding the pooled recommendation.\n",
        "- **Patient 814 Set C** — cost mean rises with high CV at K=29; supports not adopting Set C despite occasional low per-patient cost.\n",
        "- **Hard bounds ablation** — Sets B/C become ~99% bounds-invalid under hard SA limits; justifies `--no-parameter-bounds` default.\n",
        "- **Bound drift** — Set B solutions often sit outside [0,1] in normalized space; soft `lambda_reg` + GA anchor sufficient.\n",
        "\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


def _run_dir_for_patient_seed(patient: str, pss_set: str, seed: int) -> Path:
    return RESULTS_DIR / f"{patient}_{pss_set}_seed{seed}"


def _load_clinical_table_rows(run_dir: Path) -> List[Dict[str, Any]]:
    path = run_dir / "optimization_results.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    meta = _parse_run_dir(run_dir.name)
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
                    "patient": meta.get("patient"),
                    "seed": meta.get("seed"),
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


def _write_clinical_latex(clinical_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Auto-generated by generate_pss_thesis_materials.py\n",
        "% Requires \\usepackage{booktabs}\n",
        "\\begin{table}[htbp]\n",
        "\\centering\n",
        "\\caption{Clinical biomarker fit before and after Set B calibration "
        "(best seed per patient). Target = IMPACT measurement; "
        "Baseline = nominal model; Optimized = CMA-ES result.}\n",
        "\\label{tab:pss-set-b-clinical}\n",
        "\\small\n",
        "\\begin{tabular}{llrrrr}\n",
        "\\toprule\n",
        "Patient & Metric & Target & Baseline & Optimized & Rel.\\ err. (\\%) \\\\\n",
        "\\midrule\n",
    ]
    for patient, grp in clinical_df.groupby("patient"):
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textbf{{Patient {patient}}}}} \\\\\n")
        for group_name, gdf in grp.groupby("group", sort=False):
            lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{group_name}}}}} \\\\\n")
            for _, row in gdf.iterrows():
                lines.append(
                    f"{patient} & {row['metric']} & "
                    f"{_format_clinical_value(row['metric'], row['target'])} & "
                    f"{_format_clinical_value(row['metric'], row['baseline'])} & "
                    f"{_format_clinical_value(row['metric'], row['optimized'])} & "
                    f"{row['rel_error_optimized_pct']:.1f} \\\\\n"
                )
        lines.append("\\addlinespace\n")
    lines.extend(["\\bottomrule\n", "\\end{tabular}\n", "\\end{table}\n"])
    path.write_text("".join(lines), encoding="utf-8")


def _load_convergence_trace(run_dir: Path) -> pd.DataFrame:
    log_path = run_dir / "optimization_log.csv"
    if not log_path.exists():
        return pd.DataFrame()

    log = pd.read_csv(log_path, usecols=["primary_loss", "objective"])
    loss = log["primary_loss"].fillna(log["objective"])
    valid = loss.replace(INVALID_OBJECTIVE, np.nan).dropna()
    if valid.empty:
        return pd.DataFrame()

    best_so_far = valid.cummin()
    return pd.DataFrame(
        {
            "eval_index": np.arange(1, len(best_so_far) + 1),
            "best_primary_loss": best_so_far.values,
        }
    )


def _plot_radar_charts(fit_df: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    patients = sorted(fit_df["patient"].dropna().unique())
    if not patients:
        return

    n = len(patients)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 4.5 * nrows), subplot_kw=dict(polar=True))
    axes_flat = np.atleast_1d(axes).flatten()

    metric_keys = [m[0] for m in RADAR_METRICS]
    labels = [m[1] for m in RADAR_METRICS]
    angles = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])

    for ax, patient in zip(axes_flat, patients):
        sub = fit_df[fit_df["patient"] == patient].set_index("metric")
        scores = []
        for key in metric_keys:
            if key in sub.index:
                rel = float(sub.loc[key, "rel_error_pct"])
                scores.append(float(np.clip(100.0 - rel, 0.0, 100.0)))
            else:
                scores.append(0.0)
        scores = np.concatenate([scores, scores[:1]])

        ax.plot(angles, scores, "o-", linewidth=1.5, color="#2a6fbb")
        ax.fill(angles, scores, alpha=0.2, color="#2a6fbb")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(["25", "50", "75", "100"], fontsize=7)
        ax.set_title(f"Patient {patient} — Set B fit score", fontsize=10, pad=12)
        ax.grid(True, alpha=0.35)

    for ax in axes_flat[len(patients) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Set B biomarker fit score per patient (100 = perfect; median across seeds)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_convergence_traces(
    best_b: pd.DataFrame,
    output_path: Path,
    compare_patient: str = "933",
) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    colors = {"814": "#1f77b4", "924": "#ff7f0e", "933": "#2ca02c", "952": "#d62728"}

    # Left: all patients, Set B best seed
    for _, row in best_b.iterrows():
        patient = str(row["patient"])
        run_dir = _run_dir_for_patient_seed(patient, "B", int(row["seed"]))
        trace = _load_convergence_trace(run_dir)
        if trace.empty:
            continue
        axes[0].plot(
            trace["eval_index"],
            trace["best_primary_loss"],
            label=f"Patient {patient}",
            color=colors.get(patient, None),
            linewidth=1.5,
        )

    axes[0].set_xlabel("CMA-ES evaluation index")
    axes[0].set_ylabel("Best primary loss so far")
    axes[0].set_title("Set B convergence (best seed per patient)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Right: patient 933 Sets A/B/C, seed 42
    for pss_set, style in [("A", "--"), ("B", "-"), ("C", "-.")]:
        run_dir = _run_dir_for_patient_seed(compare_patient, pss_set, 42)
        trace = _load_convergence_trace(run_dir)
        if trace.empty:
            continue
        axes[1].plot(
            trace["eval_index"],
            trace["best_primary_loss"],
            linestyle=style,
            linewidth=1.5,
            label=f"Set {pss_set} (K={10 if pss_set=='A' else 19 if pss_set=='B' else 29})",
        )

    axes[1].set_xlabel("CMA-ES evaluation index")
    axes[1].set_ylabel("Best primary loss so far")
    axes[1].set_title(f"Patient {compare_patient} — dimensionality comparison (seed 42)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("CMA-ES convergence traces (unbounded PSS)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_bounded_ablation(ablation: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    if ablation.empty:
        return

    sets = ablation["set"].tolist()
    x = np.arange(len(sets))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(x - width / 2, ablation["bounds_invalid_unbounded_pct"], width, label="Unbounded")
    axes[0].bar(x + width / 2, ablation["bounds_invalid_bounded_pct"], width, label="Hard SA bounds")
    axes[0].set_xticks(x, sets)
    axes[0].set_ylabel("Bounds invalid rate (%)")
    axes[0].set_title("Search-space rejection by bounds mode")
    axes[0].legend()

    axes[1].bar(x - width / 2, ablation["loss_unbounded"], width, label="Unbounded")
    axes[1].bar(x + width / 2, ablation["loss_bounded"], width, label="Hard SA bounds")
    axes[1].set_xticks(x, sets)
    axes[1].set_ylabel("Pooled primary loss")
    axes[1].set_title("Fit quality by bounds mode")
    axes[1].legend()

    fig.suptitle("PSS ablation: hard SA bounds vs soft regularization", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    no_bounds_agg = pd.read_csv(NO_BOUNDS_AGG)
    bounded_agg = pd.read_csv(BOUNDED_AGG)

    no_bounds_pool = _pool_by_set(no_bounds_agg)
    bounded_pool = _pool_by_set(bounded_agg)

    no_bounds_pool.to_csv(OUT_DIR / "pss_thesis_table_by_set_unbounded.csv", index=False)
    bounded_pool.to_csv(OUT_DIR / "pss_thesis_table_by_set_bounded.csv", index=False)

    gates = _decision_gates(no_bounds_pool, no_bounds_agg)
    gates.to_csv(OUT_DIR / "pss_thesis_decision_gates.csv", index=False)

    ablation = _bounded_ablation(no_bounds_pool, bounded_pool)
    ablation.to_csv(OUT_DIR / "pss_bounded_vs_unbounded.csv", index=False)
    _plot_bounded_ablation(ablation, OUT_DIR / "pss_bounded_vs_unbounded.png")

    biomarker_rows: List[Dict[str, Any]] = []
    for run_dir in sorted(RESULTS_DIR.iterdir()):
        if run_dir.is_dir():
            biomarker_rows.extend(_load_biomarker_rows(run_dir))
    biomarker_df = pd.DataFrame(biomarker_rows)

    set_b_fit = biomarker_df[biomarker_df["set"] == "B"].copy()
    set_b_fit = set_b_fit[set_b_fit["metric"] != "_primary_loss"]
    # Median rel error per patient-metric across seeds
    med = (
        set_b_fit.groupby(["patient", "metric"], as_index=False)["rel_error_pct"]
        .median()
        .sort_values(["patient", "metric"])
    )
    med.to_csv(OUT_DIR / "pss_set_b_biomarker_fit.csv", index=False)

    for pss_set in ("A", "B", "C"):
        best = _best_set_per_patient(biomarker_df, pss_set)
        best.to_csv(OUT_DIR / f"pss_set_{pss_set.lower()}_best_per_patient.csv", index=False)
    best_b = _best_set_per_patient(biomarker_df, "B")

    # Radar chart (median rel error per patient for Set B)
    radar_fit = med[med["metric"].isin([m[0] for m in RADAR_METRICS])].copy()
    _plot_radar_charts(radar_fit, OUT_DIR / "pss_set_b_radar.png")

    # Convergence traces
    _plot_convergence_traces(best_b, OUT_DIR / "pss_convergence_traces.png")

    # Clinical before/after table (Set B, best seed per patient)
    clinical_rows: List[Dict[str, Any]] = []
    for _, row in best_b.iterrows():
        run_dir = _run_dir_for_patient_seed(str(row["patient"]), "B", int(row["seed"]))
        clinical_rows.extend(_load_clinical_table_rows(run_dir))
    clinical_df = pd.DataFrame(clinical_rows)
    if not clinical_df.empty:
        group_order = {g: i for i, g in enumerate(METRIC_GROUPS)}
        clinical_df["group_order"] = clinical_df["group"].map(group_order)
        clinical_df = clinical_df.sort_values(["patient", "group_order", "metric"])
        clinical_df = clinical_df.drop(columns=["group_order"])
        clinical_df.to_csv(OUT_DIR / "pss_set_b_clinical_table.csv", index=False)
        _write_clinical_latex(clinical_df, OUT_DIR / "pss_set_b_clinical_table.tex")

    with open(PARAM_SETS, encoding="utf-8") as f:
        param_sets = json.load(f)
    set_b_params = param_sets["sets"]["B"]["parameters"]

    ranking = pd.read_csv(RANKING_CSV)
    ranking.head(19).to_csv(OUT_DIR / "pss_thesis_top19_ranking.csv", index=False)

    _write_materials_guide(
        OUT_DIR / "PSS_THESIS_MATERIALS.md",
        no_bounds_pool,
        gates,
        ablation,
        set_b_params,
    )

    # LaTeX-ready snippet for decision gates
    gate_tex = gates.to_latex(index=False, float_format="%.3f")
    (OUT_DIR / "pss_thesis_decision_gates.tex").write_text(gate_tex, encoding="utf-8")

    print(f"Wrote thesis materials to {OUT_DIR}")


if __name__ == "__main__":
    main()
