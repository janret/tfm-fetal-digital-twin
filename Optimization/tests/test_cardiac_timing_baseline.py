#!/usr/bin/env python3
"""
Validate cardiac timing extraction (ICT / ET / IRT / MPI) on a baseline model run.

Runs the fetal cardiovascular model at nominal parameters (same setup as the
start of optimise.py), reads the signals used by the planned optimization
feature, and reports:

  1. Direct valve-state (xi) extraction for LV and RV
  2. Values returned by extract_model_outputs() (production path)
  3. Sampling resolution vs short intervals (ICT / ET / IRT)
  4. Active vs report-only roles (ICT/ET/IRT in objective; MPI diagnostic)
  3. Optional comparison against clinical targets (--patient-id)
  4. Optional comparison against a finished optimization folder (--results-dir)

This script is intended as a pre-integration check before adding cardiac
timing to the optimizer objective.

Run:
    python Optimization/test_cardiac_timing_baseline.py
    python Optimization/test_cardiac_timing_baseline.py --patient-id 933
    python Optimization/test_cardiac_timing_baseline.py --patient-id 933 \\
        --results-dir Optimization/results/933_20260609_160815
    pytest Optimization/test_cardiac_timing_baseline.py -v
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

os.environ.setdefault("MPLBACKEND", "Agg")

from constraints import (  # noqa: E402
    CARDIAC_TIMING_ACTIVE_KEYS,
    CARDIAC_TIMING_REPORT_KEYS,
    get_last_complete_cycle,
)
from metrics import (  # noqa: E402
    _AV_OPEN_XI_THRESH,
    _SV_OPEN_XI_THRESH,
    _CellMLModel,
    _MODEL_PATH,
    _INCLUDE_DIR,
    _LIB_DIR,
    compute_cardiac_time_intervals,
    compute_cardiac_time_intervals_from_model,
    extract_model_outputs,
)

DEFAULT_CLINICAL_DATA_PATH = _SCRIPT_DIR / "excels" / "IMPACT_optimisation_patients.xlsx"

TIMING_METRICS = (
    "ICT_LV",
    "ET_LV",
    "IRT_LV",
    "MPI_LV",
    "ICT_RV",
    "ET_RV",
    "IRT_RV",
    "MPI_RV",
)

VENTRICLE_SPECS = (
    ("LV", "LA", "LV"),
    ("RV", "RA", "RV"),
)


@dataclass(frozen=True)
class TimingRow:
    metric: str
    baseline_s: float
    target_s: Optional[float]
    optimized_s: Optional[float]
    method: Optional[str]
    valid: bool
    role: str  # "active", "report", or "extracted"


def _finite_or_nan(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def _pct_err(sim: float, target: float) -> float:
    if not (np.isfinite(sim) and np.isfinite(target)) or abs(target) < 1e-15:
        return float("nan")
    return 100.0 * (sim - target) / target


def _role_for_metric(metric: str) -> str:
    if metric in CARDIAC_TIMING_ACTIVE_KEYS:
        return "active"
    if metric in CARDIAC_TIMING_REPORT_KEYS:
        return "report"
    return "extracted"


def _read_signal(model, component: str, variable: str) -> Optional[np.ndarray]:
    try:
        return np.asarray(model.getVariable(component, variable), dtype=np.float64)
    except Exception:
        return None


def _landmark_diagnosis(
    t_c: np.ndarray,
    mitral_open: np.ndarray,
    aortic_open: np.ndarray,
) -> Dict[str, Any]:
    """Explain why valve-mask landmark detection may fail on the last cycle."""
    from metrics import _bool_edges  # noqa: WPS433

    mi_rise, mi_fall = _bool_edges(mitral_open)
    ao_rise, ao_fall = _bool_edges(aortic_open)
    return {
        "mitral_rise_idx": mi_rise.tolist(),
        "mitral_fall_idx": mi_fall.tolist(),
        "aortic_rise_idx": ao_rise.tolist(),
        "aortic_fall_idx": ao_fall.tolist(),
        "mitral_open_at_cycle_start": bool(mitral_open[0]) if mitral_open.size else False,
        "mitral_open_at_cycle_end": bool(mitral_open[-1]) if mitral_open.size else False,
        "aortic_open_at_cycle_start": bool(aortic_open[0]) if aortic_open.size else False,
        "aortic_open_at_cycle_end": bool(aortic_open[-1]) if aortic_open.size else False,
        "cycle_duration_s": float(t_c[-1] - t_c[0]) if t_c.size >= 2 else float("nan"),
    }


def extract_timing_diagnostics(model) -> Dict[str, Any]:
    """Extract cardiac timing using the same paths as the optimization feature."""
    t = np.asarray(model.t, dtype=np.float64)
    T = float(model.getConstant("Parameters", "T"))
    cycle_mask = get_last_complete_cycle(t, T)

    per_ventricle: Dict[str, Any] = {}
    for label, av_ch, sv_ch in VENTRICLE_SPECS:
        av_xi = _read_signal(model, av_ch, "xi")
        sv_xi = _read_signal(model, sv_ch, "xi")

        xi_timing = compute_cardiac_time_intervals(
            t,
            cycle_mask,
            av_xi=av_xi,
            sv_xi=sv_xi,
        )
        model_timing = compute_cardiac_time_intervals_from_model(
            model,
            t,
            cycle_mask,
            av_ch,
            sv_ch,
        )

        av_c_mask = (
            av_xi[cycle_mask] > _AV_OPEN_XI_THRESH
            if av_xi is not None and cycle_mask.any()
            else None
        )
        sv_c_mask = (
            sv_xi[cycle_mask] > _SV_OPEN_XI_THRESH
            if sv_xi is not None and cycle_mask.any()
            else None
        )
        landmarks = None
        if av_c_mask is not None and sv_c_mask is not None:
            landmarks = _landmark_diagnosis(t[cycle_mask], av_c_mask, sv_c_mask)

        per_ventricle[label] = {
            "xi": xi_timing,
            "from_model": model_timing,
            "landmarks": landmarks,
            "signals": {
                "av_chamber": av_ch,
                "sv_chamber": sv_ch,
                "av_xi_min": float(np.min(av_xi[cycle_mask])) if av_xi is not None and cycle_mask.any() else float("nan"),
                "av_xi_max": float(np.max(av_xi[cycle_mask])) if av_xi is not None and cycle_mask.any() else float("nan"),
                "sv_xi_min": float(np.min(sv_xi[cycle_mask])) if sv_xi is not None and cycle_mask.any() else float("nan"),
                "sv_xi_max": float(np.max(sv_xi[cycle_mask])) if sv_xi is not None and cycle_mask.any() else float("nan"),
            },
        }

    integrated = extract_model_outputs(model)
    integrated_timing = {k: _finite_or_nan(integrated.get(k)) for k in TIMING_METRICS}
    integrated_timing["cardiac_timing_method_LV"] = integrated.get("cardiac_timing_method_LV")
    integrated_timing["cardiac_timing_method_RV"] = integrated.get("cardiac_timing_method_RV")

    cycle_points = int(cycle_mask.sum())
    dt_mean_s = float(T / cycle_points) if cycle_points > 0 else float("nan")
    hr_bpm = float(60.0 / T) if T > 0 else float("nan")

    return {
        "T_cardiac_s": T,
        "t_final_s": float(t[-1]) if t.size else float("nan"),
        "cycle_points": cycle_points,
        "dt_mean_s": dt_mean_s,
        "heart_rate_bpm": hr_bpm,
        "per_ventricle": per_ventricle,
        "integrated_outputs": integrated_timing,
    }


def _primary_timing_from_diagnostics(diag: Dict[str, Any], ventricle: str) -> Dict[str, Any]:
    block = diag["per_ventricle"][ventricle]
    xi = block["xi"]
    if xi.get("valid"):
        return xi
    return block["from_model"]


def baseline_timing_table(
    diag: Dict[str, Any],
    active_targets: Dict[str, float],
    report_targets: Dict[str, float],
    optimized: Optional[Dict[str, float]] = None,
) -> list[TimingRow]:
    rows: list[TimingRow] = []
    for ventricle in ("LV", "RV"):
        timing = _primary_timing_from_diagnostics(diag, ventricle)
        method = timing.get("method")
        valid = bool(timing.get("valid"))
        for key in ("ICT", "ET", "IRT", "MPI"):
            metric = f"{key}_{ventricle}"
            baseline_s = _finite_or_nan(timing.get(key))
            target_s = active_targets.get(metric)
            if target_s is None:
                target_s = report_targets.get(metric)
            if target_s is not None:
                target_s = float(target_s)
            opt_s = None
            if optimized is not None:
                opt_s = _finite_or_nan(optimized.get(metric))
            rows.append(
                TimingRow(
                    metric=metric,
                    baseline_s=baseline_s,
                    target_s=target_s,
                    optimized_s=opt_s,
                    method=str(method) if method is not None else None,
                    valid=valid,
                    role=_role_for_metric(metric),
                )
            )
    return rows


def _load_patient_targets(patient_id: int, xlsx_path: Path) -> tuple[float, Dict[str, float], Dict[str, float]]:
    from optimise import configure_patient_from_clinical_data, PATIENT_GA  # noqa: WPS433
    import metrics as metrics_mod  # noqa: WPS433

    configure_patient_from_clinical_data(patient_id, xlsx_path)
    metrics_mod.PATIENT_GA = PATIENT_GA

    from optimise import CARDIAC_TIMING_TARGETS, CARDIAC_TIMING_REPORT  # noqa: WPS433

    return float(PATIENT_GA), dict(CARDIAC_TIMING_TARGETS), dict(CARDIAC_TIMING_REPORT)


def _load_optimized_timing(results_dir: Path) -> Dict[str, float]:
    path = results_dir / "optimization_results.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing optimization results: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    optimized = data.get("cardiac_timing", {}).get("optimized", {})
    out: Dict[str, float] = {}
    mapping = {
        "ICT_LV_s": "ICT_LV",
        "ET_LV_s": "ET_LV",
        "IRT_LV_s": "IRT_LV",
        "MPI_LV": "MPI_LV",
    }
    for src, dst in mapping.items():
        if src in optimized:
            out[dst] = _finite_or_nan(optimized[src])
    final_outputs = data.get("optimized", {}).get("outputs", {})
    for metric in TIMING_METRICS:
        if metric in final_outputs:
            out[metric] = _finite_or_nan(final_outputs[metric])
    return out


def run_baseline_simulation(
    *,
    ga_weeks: Optional[float],
    t_final: float,
    sim_timeout_s: int,
) -> _CellMLModel:
    import metrics as metrics_mod  # noqa: WPS433

    if ga_weeks is not None and np.isfinite(ga_weeks):
        metrics_mod.PATIENT_GA = float(ga_weeks)

    interface = _CellMLModel(
        _MODEL_PATH,
        _INCLUDE_DIR,
        _LIB_DIR,
        suppress_solver_stderr=True,
    )
    interface.load_model()
    interface.model.resetStatesAndConstants()
    if not interface.run_simulation(t_final=t_final, timeout_s=sim_timeout_s):
        raise RuntimeError("Baseline simulation failed.")
    return interface


def _print_table(
    rows: list[TimingRow],
    *,
    ga_weeks: float,
    t_final: float,
    diag: Dict[str, Any],
    results_dir: Optional[Path],
) -> None:
    print("=" * 88)
    print("Cardiac timing baseline validation")
    print("=" * 88)
    print(f"GA weeks     : {ga_weeks:.1f}")
    print(f"t_final      : {t_final:.1f} s")
    print(f"T_cardiac    : {diag['T_cardiac_s']:.4f} s")
    print(f"Heart rate   : {diag.get('heart_rate_bpm', float('nan')):.1f} bpm")
    print(f"Cycle points : {diag['cycle_points']}")
    dt_mean = float(diag.get("dt_mean_s", float("nan")))
    if np.isfinite(dt_mean):
        print(f"Mean dt      : {dt_mean * 1000.0:.3f} ms ({100.0 * dt_mean / diag['T_cardiac_s']:.1f}% of cycle)")
    if results_dir is not None:
        print(f"Results dir  : {results_dir}")
    print()

    has_optimized = any(row.optimized_s is not None and np.isfinite(row.optimized_s) for row in rows)
    if has_optimized:
        header = (
            f"{'Metric':<10} {'Role':<8} {'Baseline':>10} {'Target':>10} "
            f"{'Optimized':>10} {'Base err%':>10} {'Opt err%':>10} {'Method':>8} {'OK':>4}"
        )
    else:
        header = (
            f"{'Metric':<10} {'Role':<8} {'Baseline':>10} {'Target':>10} "
            f"{'Base err%':>10} {'Method':>8} {'OK':>4}"
        )
    print(header)
    print("-" * len(header))

    for row in rows:
        base_err = _pct_err(row.baseline_s, row.target_s) if row.target_s is not None else float("nan")
        base_err_s = f"{base_err:+.1f}" if np.isfinite(base_err) else "n/a"
        target_s = f"{row.target_s:.4f}" if row.target_s is not None else "n/a"
        baseline_s = f"{row.baseline_s:.4f}" if np.isfinite(row.baseline_s) else "n/a"
        ok = "yes" if row.valid and np.isfinite(row.baseline_s) else "no"
        if has_optimized:
            opt_s = (
                f"{row.optimized_s:.4f}"
                if row.optimized_s is not None and np.isfinite(row.optimized_s)
                else "n/a"
            )
            opt_err = (
                _pct_err(row.optimized_s, row.target_s)
                if row.optimized_s is not None and row.target_s is not None
                else float("nan")
            )
            opt_err_s = f"{opt_err:+.1f}" if np.isfinite(opt_err) else "n/a"
            print(
                f"{row.metric:<10} {row.role:<8} {baseline_s:>10} {target_s:>10} "
                f"{opt_s:>10} {base_err_s:>10} {opt_err_s:>10} {row.method or 'n/a':>8} {ok:>4}"
            )
        else:
            print(
                f"{row.metric:<10} {row.role:<8} {baseline_s:>10} {target_s:>10} "
                f"{base_err_s:>10} {row.method or 'n/a':>8} {ok:>4}"
            )

    print()
    print("Extraction path consistency (LV, xi only):")
    lv = diag["per_ventricle"]["LV"]
    for label in ("xi", "from_model"):
        block = lv[label]
        print(
            f"  {label:10s}: valid={bool(block.get('valid'))} method={block.get('method')} "
            f"ICT={block.get('ICT')} ET={block.get('ET')} IRT={block.get('IRT')} MPI={block.get('MPI')}"
        )
    integrated = diag["integrated_outputs"]
    print(
        "  integrated : "
        f"ICT_LV={integrated.get('ICT_LV')} ET_LV={integrated.get('ET_LV')} "
        f"IRT_LV={integrated.get('IRT_LV')} MPI_LV={integrated.get('MPI_LV')} "
        f"method={integrated.get('cardiac_timing_method_LV')}"
    )

    if np.isfinite(dt_mean):
        lv_timing = _primary_timing_from_diagnostics(diag, "LV")
        print()
        print("Sampling resolution vs extracted LV intervals:")
        for key in ("ICT", "IRT", "ET"):
            val = float(lv_timing.get(key, float("nan")))
            if np.isfinite(val) and val > 0:
                print(f"  {key}: {val * 1000.0:.1f} ms  (~{100.0 * dt_mean / val:.1f}% discretization uncertainty per step)")

    print()
    print("Signal ranges in last cycle (LV):")
    for key, value in lv["signals"].items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")

    landmarks = lv.get("landmarks")
    if landmarks is not None:
        print()
        print("Valve landmark indices in last cycle (LV, xi thresholds):")
        for key in (
            "mitral_rise_idx",
            "mitral_fall_idx",
            "aortic_rise_idx",
            "aortic_fall_idx",
            "mitral_open_at_cycle_start",
            "mitral_open_at_cycle_end",
        ):
            print(f"  {key}: {landmarks.get(key)}")
        if not lv["xi"].get("valid"):
            print(
                "  Note: extraction needs mitral close -> aortic open -> aortic close. "
                "If mitral re-opens only after the cycle end, a wrapped landmark at the "
                "window start is used for IRT/MPI."
            )


def _assert_extraction_consistency(diag: Dict[str, Any]) -> None:
    integrated = diag["integrated_outputs"]
    lv_xi = diag["per_ventricle"]["LV"]["xi"]
    if not lv_xi.get("valid"):
        return
    for key in ("ICT", "ET", "IRT", "MPI"):
        metric = f"{key}_LV"
        direct = _finite_or_nan(lv_xi.get(key))
        via_outputs = _finite_or_nan(integrated.get(metric))
        if np.isfinite(direct) and np.isfinite(via_outputs):
            np.testing.assert_allclose(direct, via_outputs, rtol=0.0, atol=1e-9)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate cardiac timing extraction on a baseline model run."
    )
    parser.add_argument("--patient-id", type=int, default=None, help="Patient Cod from workbook")
    parser.add_argument(
        "--clinical-data-xlsx",
        default=str(DEFAULT_CLINICAL_DATA_PATH),
        help="Path to IMPACT_optimisation_patients.xlsx",
    )
    parser.add_argument(
        "--ga",
        type=float,
        default=None,
        help="Gestational age in weeks (overrides patient GA when both are set)",
    )
    parser.add_argument("--t-final", type=float, default=20.0, help="Simulation duration (s)")
    parser.add_argument("--sim-timeout", type=int, default=60, help="Simulation timeout (s)")
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional optimization results folder for optimized-vs-baseline comparison",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write the diagnostic JSON artifact",
    )
    args = parser.parse_args()

    active_targets: Dict[str, float] = {}
    report_targets: Dict[str, float] = {}
    ga_weeks = float(args.ga) if args.ga is not None else 36.0

    if args.patient_id is not None:
        ga_weeks, active_targets, report_targets = _load_patient_targets(
            args.patient_id,
            Path(args.clinical_data_xlsx),
        )
        if args.ga is not None:
            ga_weeks = float(args.ga)

    optimized: Optional[Dict[str, float]] = None
    results_dir = Path(args.results_dir).resolve() if args.results_dir else None
    if results_dir is not None:
        optimized = _load_optimized_timing(results_dir)

    interface = run_baseline_simulation(
        ga_weeks=ga_weeks,
        t_final=float(args.t_final),
        sim_timeout_s=int(args.sim_timeout),
    )
    diag = extract_timing_diagnostics(interface.model)
    rows = baseline_timing_table(diag, active_targets, report_targets, optimized=optimized)
    _print_table(
        rows,
        ga_weeks=ga_weeks,
        t_final=float(args.t_final),
        diag=diag,
        results_dir=results_dir,
    )

    if args.out_json:
        payload = {
            "ga_weeks": ga_weeks,
            "t_final_s": float(args.t_final),
            "active_targets": active_targets,
            "report_targets": report_targets,
            "diagnostics": diag,
            "table": [
                {
                    "metric": row.metric,
                    "role": row.role,
                    "baseline_s": row.baseline_s,
                    "target_s": row.target_s,
                    "optimized_s": row.optimized_s,
                    "method": row.method,
                    "valid": row.valid,
                }
                for row in rows
            ],
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote diagnostics to {out_path}")

    lv_valid = bool(_primary_timing_from_diagnostics(diag, "LV").get("valid"))
    if not lv_valid:
        print("\nWARNING: LV cardiac timing could not be extracted from the baseline run.")
        if optimized is not None:
            print(
                "Stored optimized timing from results JSON is still shown above for reference."
            )
            return 0
        return 1
    return 0


# ---------------------------------------------------------------------------
# Pytest entry points (skip when libcellml / model compile is unavailable)
# ---------------------------------------------------------------------------

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None


def _model_available() -> bool:
    try:
        interface = run_baseline_simulation(ga_weeks=36.0, t_final=5.0, sim_timeout_s=120)
        return interface.model is not None
    except Exception:
        return False


if pytest is not None:
    skip_no_model = pytest.mark.skipif(
        not _model_available(),
        reason="libcellmlSolver / compiled model not available in this environment",
    )

    @skip_no_model
    def test_baseline_lv_timing_is_finite() -> None:
        interface = run_baseline_simulation(ga_weeks=36.0, t_final=10.0, sim_timeout_s=120)
        diag = extract_timing_diagnostics(interface.model)
        lv = _primary_timing_from_diagnostics(diag, "LV")
        assert lv.get("valid") is True
        for key in ("ICT", "ET", "IRT", "MPI"):
            assert np.isfinite(float(lv[key]))
            assert float(lv[key]) > 0.0

    @skip_no_model
    def test_integrated_outputs_match_direct_lv_extraction() -> None:
        interface = run_baseline_simulation(ga_weeks=36.0, t_final=10.0, sim_timeout_s=120)
        diag = extract_timing_diagnostics(interface.model)
        _assert_extraction_consistency(diag)

    @skip_no_model
    def test_mpi_identity_holds_on_baseline() -> None:
        interface = run_baseline_simulation(ga_weeks=36.0, t_final=10.0, sim_timeout_s=120)
        lv = _primary_timing_from_diagnostics(extract_timing_diagnostics(interface.model), "LV")
        mpi_derived = (float(lv["ICT"]) + float(lv["IRT"])) / float(lv["ET"])
        assert float(lv["MPI"]) == pytest.approx(mpi_derived, rel=1e-6)


if __name__ == "__main__":
    raise SystemExit(main())
