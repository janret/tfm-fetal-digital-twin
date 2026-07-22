#!/usr/bin/env python3
"""
Aggregate PSS CMA-ES benchmark runs and produce comparative dashboard + recommendation.

Usage:
    python Optimization/analyze_pss_experiment.py
    python Optimization/analyze_pss_experiment.py --results-dir Optimization/pss_experiment_results
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
COND_THRESHOLD = 1e6
SOLVER_INVALID_THRESHOLD = 0.05
REPRODUCIBILITY_CV_THRESHOLD = 0.15


def _find_result_dirs(results_root: Path) -> List[Path]:
    if not results_root.exists():
        return []
    dirs = [p for p in results_root.iterdir() if p.is_dir()]
    dirs = [p for p in dirs if (p / "optimization_results.json").exists()]
    return sorted(dirs)


def _parse_run_dir_name(name: str) -> Dict[str, Optional[str]]:
    m = re.match(r"^(?P<patient>\d+)_(?P<set>[ABC])_seed(?P<seed>\d+)", name)
    if not m:
        return {"patient": None, "set": None, "seed": None}
    return {
        "patient": m.group("patient"),
        "set": m.group("set"),
        "seed": int(m.group("seed")),
    }


def _load_run_metrics(run_dir: Path) -> Dict[str, Any]:
    with open(run_dir / "optimization_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    meta = _parse_run_dir_name(run_dir.name)
    opt = data.get("optimization", {})
    diag = opt.get("diagnostics", {})
    biomarker = data.get("biomarker_objective", {}).get("optimized", {})

    return {
        "run_dir": str(run_dir),
        "patient": meta["patient"],
        "set": meta["set"],
        "seed": meta["seed"],
        "K": opt.get("n_parameters"),
        "final_cost": biomarker.get("primary_loss"),
        "objective": diag.get("objective") if "objective" in diag else biomarker.get("primary_loss"),
        "primary_loss": biomarker.get("primary_loss"),
        "n_generations": opt.get("n_generations"),
        "n_evals": opt.get("actual_evals"),
        "cond_number": diag.get("covariance_condition_number"),
        "invalid_rate_bounds": diag.get("invalid_rate_bounds"),
        "invalid_rate_solver": diag.get("invalid_rate_solver"),
        "penalty_activation_rate": diag.get("penalty_activation_rate"),
        "pss_set_label": opt.get("pss_set_label"),
        "covariance_matrix": diag.get("covariance_matrix"),
        "covariance_eigenvalues": diag.get("covariance_eigenvalues"),
        "parameter_names": opt.get("parameter_names", []),
    }


def _extract_null_space(
    row: pd.Series,
    output_dir: Path,
    n_components: int = 3,
) -> Optional[Path]:
    cond = row.get("cond_number")
    if cond is None or not np.isfinite(cond) or float(cond) < COND_THRESHOLD:
        return None

    C = row.get("covariance_matrix")
    param_names = row.get("parameter_names") or []
    if not C or not param_names:
        return None

    C_arr = np.asarray(C, dtype=np.float64)
    if C_arr.shape[0] != len(param_names):
        return None

    eigvals, eigvecs = np.linalg.eigh(C_arr)
    order = np.argsort(eigvals)
    smallest = order[:n_components]

    components = []
    for idx in smallest:
        vec = eigvecs[:, idx]
        comp = {
            pname: float(vec[i])
            for i, pname in enumerate(param_names)
        }
        dominant = sorted(comp.items(), key=lambda x: -abs(x[1]))[:5]
        components.append(
            {
                "eigenvalue": float(eigvals[idx]),
                "components": comp,
                "dominant_parameters": [
                    {"parameter": k, "weight": v} for k, v in dominant
                ],
            }
        )

    payload = {
        "patient": row["patient"],
        "set": row["set"],
        "seed": row["seed"],
        "condition_number": float(cond),
        "smallest_eigenvalues": [float(eigvals[i]) for i in smallest],
        "null_space_eigenvectors": components,
    }

    out_path = output_dir / f"null_space_analysis_{row['patient']}_{row['set']}_seed{row['seed']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def _aggregate_by_patient_set(df: pd.DataFrame) -> pd.DataFrame:
    agg_rows = []
    for (patient, pss_set), grp in df.groupby(["patient", "set"], dropna=False):
        agg_rows.append(
            {
                "patient": patient,
                "set": pss_set,
                "K": grp["K"].iloc[0],
                "n_runs": len(grp),
                "final_cost_mean": grp["final_cost"].mean(),
                "final_cost_std": grp["final_cost"].std(ddof=0),
                "n_generations_mean": grp["n_generations"].mean(),
                "cond_number_mean": grp["cond_number"].mean(),
                "cond_number_max": grp["cond_number"].max(),
                "invalid_rate_bounds_mean": grp["invalid_rate_bounds"].mean(),
                "invalid_rate_solver_mean": grp["invalid_rate_solver"].mean(),
                "cost_cv": (
                    grp["final_cost"].std(ddof=0) / grp["final_cost"].mean()
                    if grp["final_cost"].mean() and grp["final_cost"].mean() > 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(agg_rows)


def _write_recommendation(agg: pd.DataFrame, output_path: Path) -> None:
    lines = ["# PSS CMA-ES Benchmark Recommendation\n"]

    if agg.empty:
        lines.append("No completed runs found.\n")
        output_path.write_text("".join(lines), encoding="utf-8")
        return

    set_order = {"A": 10, "B": 19, "C": 29}
    agg = agg.copy()
    agg["K_sort"] = agg["set"].map(set_order).fillna(agg["K"])

    viable = agg[
        (agg["cond_number_max"].fillna(0) < COND_THRESHOLD)
        & (agg["invalid_rate_solver_mean"].fillna(1) < SOLVER_INVALID_THRESHOLD)
        & (agg["cost_cv"].fillna(1) < REPRODUCIBILITY_CV_THRESHOLD)
    ]

    if not viable.empty:
        best = viable.sort_values("final_cost_mean").iloc[0]
        lines.append(
            f"**Recommended set: {best['set']}** (K={int(best['K'])})\n\n"
            f"- Mean primary loss: {best['final_cost_mean']:.4f} ± {best['final_cost_std']:.4f}\n"
            f"- Mean cond(C): {best['cond_number_mean']:.2e}\n"
            f"- Mean solver invalid rate: {100*best['invalid_rate_solver_mean']:.2f}%\n"
            f"- Cross-seed cost CV: {100*best['cost_cv']:.1f}%\n"
        )
    else:
        lines.append(
            "No set passed all gates (cond(C) < 1e6, solver invalid < 5%, CV < 15%). "
            "Review null-space analyses for Set C.\n\n"
        )
        best = agg.sort_values("final_cost_mean").iloc[0]
        lines.append(
            f"Lowest-cost set (use with caution): **{best['set']}** "
            f"(mean cost {best['final_cost_mean']:.4f}).\n"
        )

    set_c = agg[agg["set"] == "C"]
    if not set_c.empty and set_c["cond_number_max"].max() > COND_THRESHOLD:
        lines.append(
            "\n**Set C flag:** High condition number detected — see `null_space_analysis_*.json` "
            "for redundant parameter couplings.\n"
        )

    registry_path = output_path.parent / "pss_job_registry.json"
    if registry_path.exists():
        with open(registry_path, encoding="utf-8") as fh:
            reg = json.load(fh)
        jobs = reg.get("jobs", {})
        n_complete = sum(1 for j in jobs.values() if j.get("status") == "completed")
        n_failed = sum(1 for j in jobs.values() if j.get("status") == "failed")
        n_expected = len(jobs)
        if n_expected:
            lines.append(
                f"\n## HPC job coverage\n\n"
                f"- Completed: {n_complete}/{n_expected}\n"
                f"- Permanent failures (2 attempts): {n_failed}\n"
            )
            if n_failed:
                lines.append(
                    "- Inspect `pss_job_failures.md` for keys to review manually\n"
                )

    output_path.write_text("".join(lines), encoding="utf-8")


def _plot_dashboard(summary: pd.DataFrame, agg: pd.DataFrame, output_path: Path) -> None:
    if summary.empty:
        return

    set_order = ["A", "B", "C"]
    k_map = agg.set_index("set")["K"].to_dict() if not agg.empty else {"A": 10, "B": 19, "C": 29}

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    patients = sorted(summary["patient"].dropna().unique())

    for patient in patients:
        sub = summary[summary["patient"] == patient]
        agg_p = agg[agg["patient"] == patient] if not agg.empty else pd.DataFrame()
        xs = [k_map.get(s, np.nan) for s in set_order]
        if not agg_p.empty:
            ys = [agg_p[agg_p["set"] == s]["final_cost_mean"].iloc[0] if s in agg_p["set"].values else np.nan for s in set_order]
            yerr = [agg_p[agg_p["set"] == s]["final_cost_std"].iloc[0] if s in agg_p["set"].values else 0 for s in set_order]
            axes[0, 0].errorbar(xs, ys, yerr=yerr, marker="o", label=str(patient), capsize=3)
        else:
            for s in set_order:
                grp = sub[sub["set"] == s]
                if not grp.empty:
                    axes[0, 0].scatter(k_map.get(s), grp["final_cost"].mean(), label=str(patient))

    axes[0, 0].set_xlabel("K (parameters)")
    axes[0, 0].set_ylabel("Primary loss (mean ± std)")
    axes[0, 0].set_title("Final cost vs K")
    axes[0, 0].legend(fontsize=8)

    for patient in patients:
        sub = summary[summary["patient"] == patient]
        xs, ys = [], []
        for s in set_order:
            grp = sub[sub["set"] == s]
            if not grp.empty:
                xs.append(k_map.get(s))
                ys.append(grp["n_generations"].mean())
        axes[0, 1].plot(xs, ys, marker="o", label=str(patient))
    axes[0, 1].set_xlabel("K")
    axes[0, 1].set_ylabel("Generations")
    axes[0, 1].set_title("Convergence speed vs K")

    for patient in patients:
        sub = summary[summary["patient"] == patient]
        xs, ys = [], []
        for s in set_order:
            grp = sub[sub["set"] == s]
            if not grp.empty:
                xs.append(k_map.get(s))
                vals = grp["cond_number"].replace(0, np.nan).dropna()
                ys.append(vals.mean() if not vals.empty else np.nan)
        axes[0, 2].semilogy(xs, ys, marker="o", label=str(patient))
    axes[0, 2].set_xlabel("K")
    axes[0, 2].set_ylabel("cond(C)")
    axes[0, 2].set_title("Covariance condition number vs K")

    for ax_col, col, title in [
        (axes[1, 0], "invalid_rate_bounds", "Bounds invalid rate vs K"),
        (axes[1, 1], "invalid_rate_solver", "Solver invalid rate vs K"),
        (axes[1, 2], "cost_cv", "Cross-seed cost CV vs K"),
    ]:
        if col == "cost_cv":
            data_src = agg[agg["patient"].isin(patients)] if not agg.empty else pd.DataFrame()
            for patient in patients:
                ap = data_src[data_src["patient"] == patient]
                xs = [k_map.get(s) for s in set_order if s in ap["set"].values]
                ys = [ap[ap["set"] == s][col].iloc[0] for s in set_order if s in ap["set"].values]
                if xs:
                    ax_col.plot(xs, ys, marker="o", label=str(patient))
        else:
            for patient in patients:
                sub = summary[summary["patient"] == patient]
                xs, ys = [], []
                for s in set_order:
                    grp = sub[sub["set"] == s]
                    if not grp.empty:
                        xs.append(k_map.get(s))
                        ys.append(grp[col].mean())
                if xs:
                    ax_col.plot(xs, ys, marker="o", label=str(patient))
        ax_col.set_xlabel("K")
        ax_col.set_title(title)
        if ax_col is axes[1, 0]:
            ax_col.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PSS CMA-ES benchmark runs")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_SCRIPT_DIR / "pss_experiment_results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_SCRIPT_DIR / "pss_results",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = _find_result_dirs(args.results_dir)
    if not run_dirs:
        print(f"No runs found under {args.results_dir}")
        return

    rows = [_load_run_metrics(d) for d in run_dirs]
    summary = pd.DataFrame(rows)
    summary_path = args.output_dir / "pss_benchmark_summary.csv"
    summary.to_csv(summary_path, index=False)

    agg = _aggregate_by_patient_set(summary)
    agg_path = args.output_dir / "pss_benchmark_aggregated.csv"
    agg.to_csv(agg_path, index=False)

    for _, row in summary.iterrows():
        _extract_null_space(row, args.output_dir)

    dash_path = args.output_dir / "pss_dashboard.png"
    _plot_dashboard(summary, agg, dash_path)

    rec_path = args.output_dir / "pss_recommendation.md"
    _write_recommendation(agg, rec_path)

    registry_path = args.output_dir / "pss_job_registry.json"
    if registry_path.exists():
        try:
            from pss_job_registry import sync_from_filesystem, write_failure_report

            sync_from_filesystem(args.results_dir, path=registry_path)
            write_failure_report(registry_path)
            print(f"Updated {args.output_dir / 'pss_job_failures.md'}")
        except Exception as exc:
            print(f"Note: could not update job failure report: {exc}")

    print(f"Wrote {summary_path} ({len(summary)} runs)")
    print(f"Wrote {agg_path}")
    print(f"Wrote {dash_path}")
    print(f"Wrote {rec_path}")


if __name__ == "__main__":
    main()
