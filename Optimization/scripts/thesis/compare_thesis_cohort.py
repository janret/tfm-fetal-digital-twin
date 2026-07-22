#!/usr/bin/env python3
"""
Cohort thesis comparison: Run A (Doppler only) vs Run C (λ=1.5 + sarc reg).

For each patient, loads both result folders and writes:
  - cohort summary tables (objective, Doppler, timing, key parameters)
  - per-patient A→C deltas
  - multi-patient figures (Pareto, grouped bars, parameter shifts)

Usage:
    python Optimization/compare_thesis_cohort.py \\
        --manifest Optimization/thesis_runs_cohort.manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import os
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd

from compare_optimization_runs import (
    DOPPLER_METRICS,
    KEY_PARAMETERS,
    TIMING_METRICS,
    RunSummary,
    _pct_err,
    build_metric_table,
    build_objective_table,
    build_parameter_table,
    load_run_summary,
)

PATIENT_COLORS = {
    814: "#1f77b4",
    924: "#ff7f0e",
    933: "#2ca02c",
    952: "#d62728",
}


def _read_manifest(path: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out_dir = _PROJECT_ROOT / data["output_dir"]
    return out_dir, list(data.get("patients", []))


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return (_PROJECT_ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def _arm_label(arm: str) -> str:
    if arm == "A":
        return "A: Doppler only"
    if arm == "C":
        return "C: λ=1.5 + sarc"
    return arm


def load_cohort(manifest_path: Path) -> List[Tuple[int, RunSummary, RunSummary]]:
    _, patients = _read_manifest(manifest_path)
    cohort: List[Tuple[int, RunSummary, RunSummary]] = []
    for entry in patients:
        pid = int(entry["patient_id"])
        run_a = load_run_summary(
            _resolve(entry["A"]),
            run_id=f"{pid}_A",
            label=_arm_label("A"),
        )
        run_c = load_run_summary(
            _resolve(entry["C"]),
            run_id=f"{pid}_C",
            label=_arm_label("C"),
        )
        cohort.append((pid, run_a, run_c))
    return cohort


def build_patient_delta_table(cohort: List[Tuple[int, RunSummary, RunSummary]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for pid, run_a, run_c in cohort:
        rows.append(
            {
                "patient_id": pid,
                "primary_loss_A": run_a.primary_loss,
                "primary_loss_C": run_c.primary_loss,
                "primary_loss_delta_C_minus_A": run_c.primary_loss - run_a.primary_loss,
                "objective_A": run_a.objective,
                "objective_C": run_c.objective,
                "objective_delta_C_minus_A": run_c.objective - run_a.objective,
                "weighted_timing_A": run_a.weighted_cardiac_timing,
                "weighted_timing_C": run_c.weighted_cardiac_timing,
                "ET_err_pct_A": _pct_err(
                    run_a.timing_sim.get("ET_LV", float("nan")),
                    run_a.timing_targets.get("ET_LV", float("nan")),
                ),
                "ET_err_pct_C": _pct_err(
                    run_c.timing_sim.get("ET_LV", float("nan")),
                    run_c.timing_targets.get("ET_LV", float("nan")),
                ),
                "ICT_err_pct_A": _pct_err(
                    run_a.timing_sim.get("ICT_LV", float("nan")),
                    run_a.timing_targets.get("ICT_LV", float("nan")),
                ),
                "ICT_err_pct_C": _pct_err(
                    run_c.timing_sim.get("ICT_LV", float("nan")),
                    run_c.timing_targets.get("ICT_LV", float("nan")),
                ),
                "MPI_err_pct_A": _pct_err(
                    run_a.timing_sim.get("MPI_LV", float("nan")),
                    run_a.timing_targets.get("MPI_LV", float("nan")),
                ),
                "MPI_err_pct_C": _pct_err(
                    run_c.timing_sim.get("MPI_LV", float("nan")),
                    run_c.timing_targets.get("MPI_LV", float("nan")),
                ),
                "ET_sim_A_ms": 1000.0 * run_a.timing_sim.get("ET_LV", float("nan")),
                "ET_sim_C_ms": 1000.0 * run_c.timing_sim.get("ET_LV", float("nan")),
                "ET_target_ms": 1000.0 * run_c.timing_targets.get("ET_LV", float("nan")),
                "p_trise_v_ratio_A": run_a.parameter_ratios.get("Parameters.p_trise_v", float("nan")),
                "p_trise_v_ratio_C": run_c.parameter_ratios.get("Parameters.p_trise_v", float("nan")),
                "Risthm_ratio_A": run_a.parameter_ratios.get("Parameters.Risthm", float("nan")),
                "Risthm_ratio_C": run_c.parameter_ratios.get("Parameters.Risthm", float("nan")),
            }
        )
    return pd.DataFrame(rows)


def plot_cohort_pareto(
    cohort: List[Tuple[int, RunSummary, RunSummary]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    for pid, run_a, run_c in cohort:
        color = PATIENT_COLORS.get(pid, "gray")
        ax.scatter(
            run_a.primary_loss,
            abs(_pct_err(
                run_a.timing_sim.get("ET_LV", float("nan")),
                run_a.timing_targets.get("ET_LV", float("nan")),
            )),
            s=90,
            marker="o",
            color=color,
            edgecolors="black",
            linewidths=0.5,
            label=f"{pid} A" if pid == cohort[0][0] else None,
        )
        ax.scatter(
            run_c.primary_loss,
            abs(_pct_err(
                run_c.timing_sim.get("ET_LV", float("nan")),
                run_c.timing_targets.get("ET_LV", float("nan")),
            )),
            s=140,
            marker="*",
            color=color,
            edgecolors="black",
            linewidths=0.6,
        )
        ax.annotate(
            f"{pid}",
            (run_c.primary_loss, abs(_pct_err(
                run_c.timing_sim.get("ET_LV", float("nan")),
                run_c.timing_targets.get("ET_LV", float("nan")),
            ))),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=9,
            fontweight="bold",
        )
        ax.plot(
            [run_a.primary_loss, run_c.primary_loss],
            [
                abs(_pct_err(
                    run_a.timing_sim.get("ET_LV", float("nan")),
                    run_a.timing_targets.get("ET_LV", float("nan")),
                )),
                abs(_pct_err(
                    run_c.timing_sim.get("ET_LV", float("nan")),
                    run_c.timing_targets.get("ET_LV", float("nan")),
                )),
            ],
            color=color,
            alpha=0.45,
            linestyle="--",
            linewidth=1.2,
        )

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=8, label="A: Doppler only"),
        Line2D([0], [0], marker="*", color="gray", linestyle="None", markersize=12, label="C: λ=1.5 + sarc"),
    ]
    for pid in [p for p, _, _ in cohort]:
        legend_elems.append(
            Line2D([0], [0], color=PATIENT_COLORS.get(pid, "gray"), linewidth=2, label=f"Patient {pid}")
        )
    ax.legend(handles=legend_elems, loc="best", fontsize=8)
    ax.set_xlabel("Primary biomarker loss (dimensionless + velocity)")
    ax.set_ylabel("|ET error| (% vs clinical target)")
    ax.set_title("Cohort: Doppler fit vs ejection-time accuracy (A → C)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_grouped_bars(
    df: pd.DataFrame,
    metric_pairs: List[Tuple[str, str, str]],
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    patients = df["patient_id"].astype(str).tolist()
    x = np.arange(len(patients))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (col_a, col_c, label) in enumerate(metric_pairs):
        offset = (i - 0.5) * width if len(metric_pairs) > 1 else 0
        if i == 0:
            ax.bar(x - width / 2, df[col_a], width, label="A: Doppler only", color="#9ecae1", edgecolor="black", linewidth=0.4)
            ax.bar(x + width / 2, df[col_c], width, label="C: λ=1.5 + sarc", color="#3182bd", edgecolor="black", linewidth=0.4)
        break
    ax.set_xticks(x)
    ax.set_xticklabels([f"P{p}" for p in patients])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_timing_errors_by_patient(
    cohort: List[Tuple[int, RunSummary, RunSummary]],
    output_path: Path,
) -> None:
    patients = [str(pid) for pid, _, _ in cohort]
    metrics = ["ET_LV", "ICT_LV", "IRT_LV", "MPI_LV"]
    x = np.arange(len(patients))
    width = 0.12
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=False)
    axes = axes.flatten()
    for ax, metric in zip(axes, metrics):
        errs_a = []
        errs_c = []
        for _, run_a, run_c in cohort:
            tgt = run_c.timing_targets.get(metric, float("nan"))
            errs_a.append(_pct_err(run_a.timing_sim.get(metric, float("nan")), tgt))
            errs_c.append(_pct_err(run_c.timing_sim.get(metric, float("nan")), tgt))
        ax.bar(x - width, errs_a, width * 2, label="A", color="#fcae91", edgecolor="black", linewidth=0.4)
        ax.bar(x + width, errs_c, width * 2, label="C", color="#de2d26", edgecolor="black", linewidth=0.4)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"P{p}" for p in patients])
        ax.set_title(metric)
        ax.set_ylabel("Error vs target (%)")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle(
        "Cardiac timing errors by patient (A vs C)\n"
        "ICT/ET/IRT = objective; MPI = derived diagnostic",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_key_parameters_by_patient(
    param_df: pd.DataFrame,
    output_path: Path,
) -> None:
    focus = ["p_trise_v", "Risthm", "Rplac", "Rlung"]
    sub = param_df[param_df["parameter"].isin(focus)].copy()
    if sub.empty:
        return
    sub["arm"] = sub["label"].map({
        "A: Doppler only": "A",
        "C: λ=1.5 + sarc": "C",
    })
    pivot = sub.pivot_table(
        index=["patient_id", "parameter"],
        columns="arm",
        values="optimized_over_baseline",
        aggfunc="first",
    ).reset_index()
    patients = sorted(pivot["patient_id"].unique(), key=lambda x: int(str(x).split("_")[0]) if "_" in str(x) else int(x) if str(x).isdigit() else x)
    # patient_id in param_df comes from run_id like "933_A" - need to fix
    # Actually build_parameter_table uses run_id from RunSummary which is "933_A"
    # Let me check - run_id is f"{pid}_A" but patient_id field in RunSummary is 933
    # param_df has run_id not patient_id - I need to fix build or extract patient from run_id

    # Re-read param_df structure from build_parameter_table - it has run_id and label
    # I'll fix in write_cohort_reports by adding patient_id column
    pass  # handled in write function with enriched param_df


def _enrich_param_df(param_df: pd.DataFrame) -> pd.DataFrame:
    out = param_df.copy()
    out["patient_id"] = out["run_id"].str.extract(r"^(\d+)_")[0].astype(int)
    out["arm"] = out["label"].map({"A: Doppler only": "A", "C: λ=1.5 + sarc": "C"})
    return out


def plot_parameter_shifts(param_df: pd.DataFrame, output_path: Path) -> None:
    df = _enrich_param_df(param_df)
    focus = ["p_trise_v", "Risthm", "Rplac", "Rlung"]
    sub = df[df["parameter"].isin(focus)]
    patients = sorted(sub["patient_id"].unique())
    n_pat = len(patients)
    n_par = len(focus)
    fig, axes = plt.subplots(n_pat, 1, figsize=(10, 2.5 * n_pat), sharex=True)
    if n_pat == 1:
        axes = [axes]
    for ax, pid in zip(axes, patients):
        block = sub[sub["patient_id"] == pid]
        vals_a = []
        vals_c = []
        labels = []
        for par in focus:
            row_a = block[(block["parameter"] == par) & (block["arm"] == "A")]
            row_c = block[(block["parameter"] == par) & (block["arm"] == "C")]
            if row_a.empty or row_c.empty:
                continue
            labels.append(par)
            vals_a.append(float(row_a["optimized_over_baseline"].iloc[0]))
            vals_c.append(float(row_c["optimized_over_baseline"].iloc[0]))
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w / 2, vals_a, w, label="A", color="#bdbdbd")
        ax.bar(x + w / 2, vals_c, w, label="C", color="#525252")
        ax.axhline(1.0, color="red", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylabel("Opt / baseline")
        ax.set_title(f"Patient {pid}")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Key parameter ratios (optimized / nominal baseline)", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_cohort_reports(cohort: List[Tuple[int, RunSummary, RunSummary]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_runs: List[RunSummary] = []
    for pid, run_a, run_c in cohort:
        run_a.run_id = f"{pid}_A"
        run_c.run_id = f"{pid}_C"
        all_runs.extend([run_a, run_c])

    objective_df = build_objective_table(all_runs)
    objective_df["patient_id"] = objective_df["run_id"].str.extract(r"^(\d+)_")[0].astype(int)
    objective_df["arm"] = objective_df["run_id"].str.extract(r"_([AC])$")[0]

    doppler_df = build_metric_table(all_runs, DOPPLER_METRICS, "doppler_sim", "doppler_targets")
    doppler_df["patient_id"] = doppler_df["run_id"].str.extract(r"^(\d+)_")[0].astype(int)

    timing_df = build_metric_table(all_runs, TIMING_METRICS, "timing_sim", "timing_targets")
    timing_df["patient_id"] = timing_df["run_id"].str.extract(r"^(\d+)_")[0].astype(int)

    param_df = build_parameter_table(all_runs)
    delta_df = build_patient_delta_table(cohort)

    objective_df.to_csv(output_dir / "cohort_objective_comparison.csv", index=False)
    doppler_df.to_csv(output_dir / "cohort_doppler_error_pct.csv", index=False)
    timing_df.to_csv(output_dir / "cohort_cardiac_timing_error_pct.csv", index=False)
    param_df.to_csv(output_dir / "cohort_key_parameter_ratios.csv", index=False)
    delta_df.to_csv(output_dir / "cohort_patient_delta_A_vs_C.csv", index=False)

    plot_cohort_pareto(cohort, output_dir / "cohort_pareto_primary_loss_vs_ET_error.png")
    plot_timing_errors_by_patient(cohort, output_dir / "cohort_timing_errors_by_patient.png")
    plot_parameter_shifts(param_df, output_dir / "cohort_key_parameter_shifts.png")

    delta_df.plot(
        x="patient_id",
        y=["primary_loss_A", "primary_loss_C"],
        kind="bar",
        figsize=(8, 5),
        color=["#9ecae1", "#3182bd"],
        edgecolor="black",
    )
    plt.ylabel("Primary biomarker loss")
    plt.title("Primary loss by patient (A vs C)")
    plt.xticks(rotation=0)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "cohort_primary_loss_by_patient.png", dpi=150)
    plt.close()

    summary = {
        "n_patients": len(cohort),
        "patients": [pid for pid, _, _ in cohort],
        "delta_summary": delta_df.to_dict(orient="records"),
    }
    with open(output_dir / "cohort_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _print_cohort_report(delta_df, timing_df, objective_df)


def _print_cohort_report(
    delta_df: pd.DataFrame,
    timing_df: pd.DataFrame,
    objective_df: pd.DataFrame,
) -> None:
    print("=" * 96)
    print("Cohort thesis comparison: Run A (Doppler only) vs Run C (λ=1.5 + sarc reg)")
    print("=" * 96)
    print()
    print("Per-patient summary (A → C):")
    print("-" * 96)
    cols = [
        "patient_id",
        "primary_loss_A",
        "primary_loss_C",
        "primary_loss_delta_C_minus_A",
        "ET_err_pct_A",
        "ET_err_pct_C",
        "ICT_err_pct_A",
        "ICT_err_pct_C",
        "MPI_err_pct_A",
        "MPI_err_pct_C",
    ]
    with pd.option_context("display.max_columns", None, "display.width", 160, "display.float_format", lambda x: f"{x:.2f}"):
        print(delta_df[cols].to_string(index=False))

    print()
    print("Timing error (%) — pivot by patient and arm:")
    print("-" * 96)
    pivot = timing_df.pivot_table(
        index=["patient_id", "metric"],
        columns="label",
        values="error_pct",
        aggfunc="first",
    )
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(pivot.round(1).to_string())

    print()
    n_better_primary = int((delta_df["primary_loss_delta_C_minus_A"] < 0).sum())
    n_better_et = int((delta_df["ET_err_pct_C"].abs() < delta_df["ET_err_pct_A"].abs()).sum())
    n_better_mpi = int((delta_df["MPI_err_pct_C"].abs() < delta_df["MPI_err_pct_A"].abs()).sum())
    print(f"C wins on primary loss (lower):     {n_better_primary}/{len(delta_df)} patients")
    print(f"C wins on |ET error| (closer):    {n_better_et}/{len(delta_df)} patients")
    print(f"C wins on |MPI error| (closer):   {n_better_mpi}/{len(delta_df)} patients")
    print()
    print(f"Outputs written to: {_PROJECT_ROOT / 'Optimization/results/thesis_compare_cohort'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare thesis cohort A vs C across patients.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_SCRIPT_DIR / "thesis_runs_cohort.manifest.json",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    default_out, _ = _read_manifest(manifest_path)
    output_dir = args.output_dir.resolve() if args.output_dir else default_out

    cohort = load_cohort(manifest_path)
    write_cohort_reports(cohort, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
