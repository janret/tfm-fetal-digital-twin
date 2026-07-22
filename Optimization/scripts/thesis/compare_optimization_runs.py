#!/usr/bin/env python3
"""
Compare optimization runs for thesis objective-function analysis.

Loads one or more result folders (Run A / B / C, or λ-sensitivity sweeps),
builds side-by-side tables (Doppler, cardiac timing, key parameters, objective
decomposition), and writes a Pareto-style figure:

    x = primary biomarker loss (dimensionless + velocity)
    y = weighted cardiac timing penalty (λ × timing_penalty)

Run after HPC jobs finish:

    python Optimization/compare_optimization_runs.py \\
        --manifest Optimization/thesis_runs_933.manifest.json

    python Optimization/compare_optimization_runs.py \\
        --run A=Optimization/results/933_A_doppler_only_20260610_120000 \\
        --run B=Optimization/results/933_20260609_160815 \\
        --run C=Optimization/results/933_C_timing_l15_sarc_20260610_140000 \\
        --output-dir Optimization/results/thesis_compare_933
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import pandas as pd

DOPPLER_METRICS = (
    "PI_UA",
    "PI_MCA",
    "CPR",
    "PSV_UA",
    "PSV_MCA",
    "PSV_AoI",
    "EDV_UA",
    "EDV_MCA",
    "EDV_AoI",
)

TIMING_METRICS = (
    "ICT_LV",
    "ET_LV",
    "IRT_LV",
    "MPI_LV",
)

KEY_PARAMETERS = (
    "Parameters.p_trise_v",
    "Parameters.p_trise_a",
    "Parameters.Amref_lv",
    "Parameters.Amref_rv",
    "Parameters.Rplac",
    "Parameters.Rplac_prox",
    "Parameters.Rua",
    "Parameters.Risthm",
    "Parameters.Bisthm",
    "Parameters.BdAoA",
    "Parameters.Rlung",
)


@dataclass
class RunSummary:
    run_id: str
    label: str
    results_dir: Path
    patient_id: Optional[int]
    cardiac_timing_enabled: bool
    lambda_cardiac_timing: float
    sarc_reg: bool
    objective: float
    primary_loss: float
    loss_dimensionless: float
    loss_velocity: float
    cardiac_timing_penalty: float
    weighted_cardiac_timing: float
    timing_sim: Dict[str, float]
    timing_targets: Dict[str, float]
    doppler_sim: Dict[str, float]
    doppler_targets: Dict[str, float]
    parameter_ratios: Dict[str, float]
    meta: Dict[str, Any] = field(default_factory=dict)


def _finite(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def _pct_err(sim: float, target: float) -> float:
    if not (np.isfinite(sim) and np.isfinite(target)) or abs(target) < 1e-15:
        return float("nan")
    return 100.0 * (sim - target) / target


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_study_meta(results_dir: Path) -> Dict[str, Any]:
    for name in ("study_meta.json", "run_meta.json"):
        meta = _read_json(results_dir / name)
        if meta:
            return meta
    return {}


def _metric_from_outputs(outputs: Dict[str, Any], metric: str) -> float:
    if metric in outputs:
        return _finite(outputs[metric])
    if metric == "ICT_LV":
        return _finite(outputs.get("ICT_LV"))
    if metric == "ET_LV":
        return _finite(outputs.get("ET_LV"))
    if metric == "IRT_LV":
        return _finite(outputs.get("IRT_LV"))
    if metric == "MPI_LV":
        return _finite(outputs.get("MPI_LV"))
    return float("nan")


def _timing_targets_from_results(data: Dict[str, Any]) -> Dict[str, float]:
    ct = data.get("cardiac_timing", {}) or {}
    targets: Dict[str, float] = {}
    for key, value in (ct.get("active_targets") or {}).items():
        targets[key] = _finite(value)
    for key, value in (ct.get("report_only") or {}).items():
        targets.setdefault(key, _finite(value))
    patient = data.get("patient_metrics") or {}
    for key in TIMING_METRICS:
        if key not in targets and key in patient:
            targets[key] = _finite(patient[key])
    return targets


def _doppler_targets_from_results(data: Dict[str, Any]) -> Dict[str, float]:
    targets: Dict[str, float] = {}
    biomarker = data.get("biomarker_objective", {}) or {}
    for block in (biomarker.get("dimensionless_targets") or {}, biomarker.get("velocity_targets") or {}):
        for key, value in block.items():
            targets[key] = _finite(value)
    patient = data.get("patient_metrics") or {}
    for key in DOPPLER_METRICS:
        if key not in targets and key in patient:
            targets[key] = _finite(patient[key])
    return targets


def _best_snapshot(results_dir: Path) -> Dict[str, Any]:
    for name in ("best.json", "last.json"):
        path = results_dir / "generation_states" / name
        if path.exists():
            return _read_json(path)
    return {}


def load_run_summary(
    results_dir: Path,
    *,
    run_id: str,
    label: Optional[str] = None,
) -> RunSummary:
    results_dir = results_dir.resolve()
    data = _read_json(results_dir / "optimization_results.json")
    if not data:
        raise FileNotFoundError(f"No optimization_results.json in {results_dir}")

    meta = _load_study_meta(results_dir)
    best = _best_snapshot(results_dir)
    loss = best.get("loss", {}) or {}
    penalties = best.get("penalties", {}) or {}
    weighted = best.get("weighted_penalties", {}) or {}
    lambdas = best.get("penalty_lambdas", {}) or {}

    patient = data.get("patient", {}) or {}
    patient_id = patient.get("study_id")
    if patient_id is None:
        try:
            patient_id = int(meta.get("patient_id"))
        except (TypeError, ValueError):
            patient_id = None

    ct = data.get("cardiac_timing", {}) or {}
    reg = data.get("regularization", {}) or {}
    lambda_ct = _finite(ct.get("lambda", lambdas.get("lambda_cardiac_timing", 0.0)))
    timing_pen = _finite(penalties.get("cardiac_timing_penalty"))
    weighted_ct = _finite(weighted.get("cardiac_timing_penalty", lambda_ct * timing_pen))

    baseline_params = (data.get("baseline", {}) or {}).get("parameters", {}) or {}
    opt_params = (data.get("optimized", {}) or {}).get("parameters", {}) or {}
    ratios: Dict[str, float] = {}
    for pname in KEY_PARAMETERS:
        base = _finite(baseline_params.get(pname))
        opt = _finite(opt_params.get(pname))
        if np.isfinite(base) and abs(base) > 1e-15 and np.isfinite(opt):
            ratios[pname] = opt / base

    outputs = (data.get("optimized", {}) or {}).get("outputs_with_velocity", {}) or {}
    if not outputs:
        outputs = (data.get("optimized", {}) or {}).get("outputs_raw", {}) or {}
    ct_opt = ct.get("optimized", {}) or {}
    timing_sim = {
        "ICT_LV": _finite(ct_opt.get("ICT_LV_s", outputs.get("ICT_LV"))),
        "ET_LV": _finite(ct_opt.get("ET_LV_s", outputs.get("ET_LV"))),
        "IRT_LV": _finite(ct_opt.get("IRT_LV_s", outputs.get("IRT_LV"))),
        "MPI_LV": _finite(ct_opt.get("MPI_LV", outputs.get("MPI_LV"))),
    }
    doppler_sim = {m: _metric_from_outputs(outputs, m) for m in DOPPLER_METRICS}

    primary = _finite(loss.get("primary_loss"))
    if not np.isfinite(primary):
        biomarker = data.get("biomarker_objective", {}).get("optimized", {}) or {}
        primary = _finite(biomarker.get("primary_loss"))

    return RunSummary(
        run_id=str(meta.get("study_id", run_id)),
        label=str(label or meta.get("label", run_id)),
        results_dir=results_dir,
        patient_id=int(patient_id) if patient_id is not None else None,
        cardiac_timing_enabled=bool(ct.get("enabled", meta.get("cardiac_timing_enabled", True))),
        lambda_cardiac_timing=lambda_ct,
        sarc_reg=bool(reg.get("use_sarcomere_reg", meta.get("sarc_reg", False))),
        objective=_finite(loss.get("objective", best.get("global_best_objective"))),
        primary_loss=primary,
        loss_dimensionless=_finite(loss.get("loss_dimensionless")),
        loss_velocity=_finite(loss.get("loss_velocity")),
        cardiac_timing_penalty=timing_pen,
        weighted_cardiac_timing=weighted_ct,
        timing_sim=timing_sim,
        timing_targets=_timing_targets_from_results(data),
        doppler_sim=doppler_sim,
        doppler_targets=_doppler_targets_from_results(data),
        parameter_ratios=ratios,
        meta=meta,
    )


def _collect_generation_points(results_dir: Path, run_label: str) -> List[Dict[str, Any]]:
    gen_dir = results_dir / "generation_states"
    if not gen_dir.is_dir():
        return []
    points: List[Dict[str, Any]] = []
    for path in sorted(gen_dir.glob("generation_*.json")):
        snap = _read_json(path)
        if not snap:
            continue
        loss = snap.get("loss", {}) or {}
        penalties = snap.get("penalties", {}) or {}
        weighted = snap.get("weighted_penalties", {}) or {}
        points.append(
            {
                "run": run_label,
                "generation": snap.get("generation"),
                "objective": _finite(loss.get("objective", snap.get("generation_best_objective"))),
                "primary_loss": _finite(loss.get("primary_loss")),
                "cardiac_timing_penalty": _finite(penalties.get("cardiac_timing_penalty")),
                "weighted_cardiac_timing": _finite(weighted.get("cardiac_timing_penalty")),
            }
        )
    return points


def build_metric_table(
    runs: List[RunSummary],
    metrics: Iterable[str],
    sim_lookup: str,
    target_lookup: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for run in runs:
        sims = getattr(run, sim_lookup)
        targets = getattr(run, target_lookup)
        for metric in metrics:
            sim = _finite(sims.get(metric))
            tgt = _finite(targets.get(metric))
            rows.append(
                {
                    "run_id": run.run_id,
                    "label": run.label,
                    "metric": metric,
                    "simulated": sim,
                    "target": tgt,
                    "error_pct": _pct_err(sim, tgt),
                }
            )
    return pd.DataFrame(rows)


def build_objective_table(runs: List[RunSummary]) -> pd.DataFrame:
    rows = []
    for run in runs:
        rows.append(
            {
                "run_id": run.run_id,
                "label": run.label,
                "objective": run.objective,
                "primary_loss": run.primary_loss,
                "loss_dimensionless": run.loss_dimensionless,
                "loss_velocity": run.loss_velocity,
                "cardiac_timing_penalty": run.cardiac_timing_penalty,
                "lambda_cardiac_timing": run.lambda_cardiac_timing,
                "weighted_cardiac_timing": run.weighted_cardiac_timing,
                "cardiac_timing_enabled": run.cardiac_timing_enabled,
                "sarc_reg": run.sarc_reg,
                "results_dir": str(run.results_dir),
            }
        )
    return pd.DataFrame(rows)


def build_parameter_table(runs: List[RunSummary]) -> pd.DataFrame:
    rows = []
    for run in runs:
        for pname, ratio in run.parameter_ratios.items():
            rows.append(
                {
                    "run_id": run.run_id,
                    "label": run.label,
                    "parameter": pname.replace("Parameters.", ""),
                    "optimized_over_baseline": ratio,
                }
            )
    return pd.DataFrame(rows)


def plot_pareto(
    runs: List[RunSummary],
    generation_points: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    if generation_points:
        gdf = pd.DataFrame(generation_points)
        for run_name, grp in gdf.groupby("run"):
            ax.scatter(
                grp["primary_loss"],
                grp["weighted_cardiac_timing"],
                s=18,
                alpha=0.35,
                label=f"{run_name} (generations)",
            )

    for run in runs:
        ax.scatter(
            run.primary_loss,
            run.weighted_cardiac_timing,
            s=120,
            marker="*",
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
            label=f"{run.run_id}: {run.label}",
        )
        ax.annotate(
            run.run_id,
            (run.primary_loss, run.weighted_cardiac_timing),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )

    ax.set_xlabel("Primary biomarker loss (dimensionless + velocity)")
    ax.set_ylabel("Weighted cardiac timing penalty (λ × penalty)")
    ax.set_title("Doppler fit vs cardiac timing trade-off")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _print_metric_table(df: pd.DataFrame, title: str) -> None:
    print()
    print(title)
    print("-" * len(title))
    if df.empty:
        print("(no data)")
        return
    pivot = df.pivot_table(
        index="metric",
        columns="label",
        values="error_pct",
        aggfunc="first",
    )
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(pivot.round(1).to_string())


def write_reports(
    runs: List[RunSummary],
    output_dir: Path,
    *,
    scan_generations: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    objective_df = build_objective_table(runs)
    doppler_df = build_metric_table(runs, DOPPLER_METRICS, "doppler_sim", "doppler_targets")
    timing_df = build_metric_table(runs, TIMING_METRICS, "timing_sim", "timing_targets")
    param_df = build_parameter_table(runs)

    objective_df.to_csv(output_dir / "objective_comparison.csv", index=False)
    doppler_df.to_csv(output_dir / "doppler_error_pct.csv", index=False)
    timing_df.to_csv(output_dir / "cardiac_timing_error_pct.csv", index=False)
    param_df.to_csv(output_dir / "key_parameter_ratios.csv", index=False)

    generation_points: List[Dict[str, Any]] = []
    if scan_generations:
        for run in runs:
            generation_points.extend(_collect_generation_points(run.results_dir, run.label))

    if generation_points:
        pd.DataFrame(generation_points).to_csv(output_dir / "generation_pareto_points.csv", index=False)

    plot_pareto(runs, generation_points, output_dir / "pareto_doppler_vs_timing.png")

    summary = {
        "patient_id": runs[0].patient_id if runs else None,
        "runs": [
            {
                "run_id": r.run_id,
                "label": r.label,
                "results_dir": str(r.results_dir),
                "cardiac_timing_enabled": r.cardiac_timing_enabled,
                "lambda_cardiac_timing": r.lambda_cardiac_timing,
                "sarc_reg": r.sarc_reg,
                "objective": r.objective,
                "primary_loss": r.primary_loss,
                "weighted_cardiac_timing": r.weighted_cardiac_timing,
            }
            for r in runs
        ],
    }
    with open(output_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 88)
    print("Optimization run comparison")
    print("=" * 88)
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(objective_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    _print_metric_table(doppler_df, "Doppler / velocity error (%) by run")
    _print_metric_table(timing_df, "Cardiac timing error (%) by run")

    print()
    print(f"Outputs written to: {output_dir}")
    print(f"  - objective_comparison.csv")
    print(f"  - doppler_error_pct.csv")
    print(f"  - cardiac_timing_error_pct.csv")
    print(f"  - key_parameter_ratios.csv")
    print(f"  - pareto_doppler_vs_timing.png")


def _parse_run_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected LABEL=PATH, got: {spec}")
    label, path = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError(f"Empty run label in: {spec}")
    return label, Path(path)


def _load_manifest(path: Path) -> tuple[Optional[Path], List[tuple[str, Path, Optional[str]]]]:
    data = _read_json(path)
    output_dir = data.get("output_dir")
    out_path = Path(output_dir) if output_dir else None
    entries: List[tuple[str, Path, Optional[str]]] = []
    for item in data.get("runs", []):
        run_id = str(item.get("id", item.get("run_id", "run")))
        label = item.get("label")
        results_dir = item.get("results_dir")
        if not results_dir:
            raise ValueError(f"Manifest run {run_id} missing results_dir")
        entries.append((run_id, Path(results_dir), label))
    return out_path, entries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare optimization runs (Doppler-only vs timing-aware, etc.)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="JSON manifest listing runs (see thesis_runs_933.manifest.json)",
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="ID=DIR",
        help="Run entry as RUN_ID=results_dir (repeatable)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for CSV/PNG outputs",
    )
    parser.add_argument(
        "--scan-generations",
        action="store_true",
        help="Include per-generation points from generation_states/*.json in Pareto plot",
    )
    args = parser.parse_args()

    manifest_out: Optional[Path] = None
    run_specs: List[tuple[str, Path, Optional[str]]] = []

    if args.manifest:
        manifest_out, run_specs = _load_manifest(args.manifest.resolve())
    for spec in args.run:
        run_id, path = _parse_run_arg(spec)
        run_specs.append((run_id, path, None))

    if not run_specs:
        parser.error("Provide --manifest and/or one or more --run ID=DIR arguments")

    runs: List[RunSummary] = []
    for run_id, path, label in run_specs:
        resolved = (_PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        runs.append(load_run_summary(resolved, run_id=run_id, label=label or run_id))

    patient_ids = {r.patient_id for r in runs if r.patient_id is not None}
    pid = next(iter(patient_ids)) if len(patient_ids) == 1 else (next(iter(patient_ids), None) if patient_ids else None)

    if args.output_dir is not None:
        output_dir = (_PROJECT_ROOT / args.output_dir).resolve()
    elif manifest_out is not None:
        output_dir = (_PROJECT_ROOT / manifest_out).resolve()
    else:
        suffix = f"patient_{pid}" if pid is not None else "comparison"
        output_dir = _SCRIPT_DIR / "results" / f"thesis_compare_{suffix}"

    write_reports(runs, output_dir, scan_generations=bool(args.scan_generations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
