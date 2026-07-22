#!/usr/bin/env python3
"""Compare aortic isthmus and descending aorta flow-to-velocity conversion.

This script runs the fetal model, extracts AO and AI flow waveforms, converts
them to peak Doppler velocity using the shared flow_to_velocity module, prints
summary values, and saves waveform data/plots for comparison.

Usage examples:
  python Optimization/compare_ao_ai_flow_velocity.py --patient-id 952 --tfinal 20
  python Optimization/compare_ao_ai_flow_velocity.py --model model_fetal_36/Main.cellml --tfinal 1
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper
from libcellmlSolver.model import ModelSolver

from Optimization.analyze import last_cycle_mask
from Optimization.flow_to_velocity import (
    DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
    VesselConfig,
    build_aorta_config,
    convert_flow_to_velocity,
)
from Optimization.metrics import _FLOW_STRUCTURES, _compute_pi


logger = logging.getLogger("compare_ao_ai")


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _find_signal(ms: ModelSolver, candidates: list[tuple[str, str]]) -> Optional[np.ndarray]:
    for comp, name in candidates:
        try:
            arr = np.asarray(ms.getVariable(comp, name), dtype=float)
        except Exception:
            continue
        if arr.size:
            return arr
    return None


def _estimate_period(time: np.ndarray, signal: np.ndarray) -> float:
    if time.size < 4 or signal.size < 4:
        return float("nan")
    n = min(time.size, signal.size)
    time = time[:n]
    signal = signal[:n]
    finite_mask = np.isfinite(time) & np.isfinite(signal)
    if np.sum(finite_mask) < 4:
        return float("nan")
    time = time[finite_mask]
    signal = signal[finite_mask]
    if time.size < 4:
        return float("nan")

    dt = np.diff(time)
    if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        return float("nan")

    centered = signal - np.mean(signal)
    signs = np.sign(centered)
    crossings = np.where((signs[:-1] <= 0) & (signs[1:] > 0))[0]
    if crossings.size >= 2:
        return float(np.mean(np.diff(time[crossings])))
    return float(time[-1] - time[0]) if time[-1] > time[0] else float("nan")


def _cycle_stats(time: np.ndarray, signal: np.ndarray, period: float) -> dict[str, float]:
    n = min(time.size, signal.size)
    if n < 4 or not np.isfinite(period) or period <= 0:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    mask = last_cycle_mask(time[:n], period)
    if np.sum(mask) < 4:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}
    window = signal[:n][mask]
    return {
        "min": float(np.min(window)),
        "max": float(np.max(window)),
        "mean": float(np.mean(window)),
    }


def _tail_cycle_mask(time: np.ndarray, period: float, cycles: int) -> np.ndarray:
    if time.size == 0 or not np.isfinite(period) or period <= 0 or cycles <= 0:
        return np.zeros(time.shape, dtype=bool)
    start_time = time[-1] - cycles * period
    return np.asarray(time >= start_time, dtype=bool)


def _compute_ri(psv: float, edv: float) -> float:
    if not np.isfinite(psv) or psv <= 1e-12:
        return float("nan")
    return float((psv - edv) / psv)


def _build_model(model_path: Path, t_final: float) -> ModelSolver:
    print("Building library from model (may take a moment)...")
    createlib_kwargs = {}
    try:
        from Optimization import optimise as _optimise  # type: ignore

        inc = getattr(_optimise, "_INCLUDE_DIR", None)
        lib = getattr(_optimise, "_LIB_DIR", None)
        if inc:
            createlib_kwargs["sundials_include_path"] = str(inc)
        if lib:
            createlib_kwargs["sundials_lib_path"] = str(lib)
    except Exception:
        pass

    wrapper = LibcellMLWrapper.createFromCellML(str(model_path), **createlib_kwargs)
    ms = ModelSolver(wrapper)
    ms.resetStatesAndConstants()
    wrapper.solve(ms.states0, ms.constants, t0=0.0, tFinal=t_final, dt=0.001)
    ms.t = wrapper.t
    ms.states = wrapper.states
    ms.algebraic = wrapper.algebraic
    return ms


def _waveform_summary(label: str, time: np.ndarray, flow: np.ndarray, velocity: np.ndarray, period: float) -> dict[str, object]:
    flow_stats = _cycle_stats(time, flow, period)
    vel_stats = _cycle_stats(time, velocity, period)
    psv = vel_stats["max"]
    edv = vel_stats["min"]
    pi, flow_mean_for_pi = _compute_pi(flow, time, period)
    ri = _compute_ri(psv, edv)
    print(f"\n{label}")
    print(f"  Flow cycle stats    min={flow_stats['min']:.6g}  max={flow_stats['max']:.6g}  mean={flow_stats['mean']:.6g}")
    print(f"  Velocity cycle stats min={vel_stats['min']:.6g}  max={vel_stats['max']:.6g}  mean={vel_stats['mean']:.6g}")
    print(f"  PSV={psv:.6g} cm/s  EDV={edv:.6g} cm/s  PI={pi:.6g}  RI={ri:.6g}")
    return {
        "flow": flow_stats,
        "velocity": vel_stats,
        "psv": psv,
        "edv": edv,
        "pi": float(pi),
        "ri": float(ri),
        "flow_mean_for_pi": float(flow_mean_for_pi),
    }


def _slice_waveform_window(time: np.ndarray, arrays: dict[str, np.ndarray], period: float, cycles: int) -> dict[str, np.ndarray]:
    mask = _tail_cycle_mask(time, period, cycles)
    if np.sum(mask) < 4:
        mask = np.zeros(time.shape, dtype=bool)
        mask[:] = True
    window = {"time": time[mask]}
    for name, array in arrays.items():
        window[name] = array[mask]
    return window


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare AO and AI flow-to-velocity conversion from the model")
    parser.add_argument("--model", default=str(PROJECT_ROOT / "model_fetal_36" / "Main.cellml"), help="Path to .cellml model")
    parser.add_argument("--tfinal", type=float, default=20.0, help="Final time for the simulation")
    parser.add_argument("--ga", type=float, default=34.1, help="Gestational age in weeks used for vessel configuration")
    parser.add_argument("--patient-id", type=int, default=952, help="Patient ID used when loading patient-specific settings")
    parser.add_argument("--outdir", default=None, help="Directory to save waveform data and plots")
    parser.add_argument("--no-plot", action="store_true", help="Do not generate a PNG plot")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    outdir = Path(args.outdir).resolve() if args.outdir else SCRIPT_DIR / "results" / f"compare_ao_ai_{args.patient_id}_{int(args.tfinal * 1000)}"
    outdir.mkdir(parents=True, exist_ok=True)

    patient_module = None
    try:
        from Optimization import optimise as patient_module  # type: ignore
    except Exception:
        patient_module = None

    patient_is_iugr = bool(getattr(patient_module, "PATIENT_IS_IUGR", False)) if patient_module is not None else False
    psv_bpm_by_metric = dict(getattr(patient_module, "PSV_BPM_BY_METRIC", {})) if patient_module is not None else {}
    ao_bpm = _safe_float(psv_bpm_by_metric.get("PSV_AO", psv_bpm_by_metric.get("BPM_AO", float("nan"))))
    ai_bpm = ao_bpm

    print("Running model...")
    ms = _build_model(model_path, args.tfinal)

    try:
        from Optimization.scaling import apply_full_scaling

        print(f"Applying GA scaling for GA={args.ga:.2f} weeks...")
        apply_full_scaling(ms, args.ga)
    except Exception as exc:
        print(f"Warning: GA scaling failed: {exc}")

    time = np.asarray(ms.t, dtype=float)
    if time.size < 4:
        raise SystemExit("Not enough time samples returned by the model.")

    ao_candidates = [
        _FLOW_STRUCTURES.get("AO", ("AO2_RCL", "Qo")),
        ("AO", "Qo2"),
        ("AO", "Qo"),
        ("AOV", "Qo1"),
        ("AOV", "Qo"),
        ("Bif_LVin_AA1out_Coronary_2out", "Qo1"),
    ]
    ai_candidates = [
        _FLOW_STRUCTURES.get("AI", ("AI_RCL", "Qo")),
        ("AI", "Qo"),
        ("AI", "Qo1"),
        ("AI_RCL", "Qo1"),
    ]

    ao_flow = _find_signal(ms, [(c, v) for c, v in ao_candidates])
    ai_flow = _find_signal(ms, [(c, v) for c, v in ai_candidates])

    if ao_flow is None:
        raise SystemExit("Could not locate AO flow signal in the model.")
    if ai_flow is None:
        raise SystemExit("Could not locate AI flow signal in the model.")

    n = min(time.size, ao_flow.size, ai_flow.size)
    time = time[:n]
    ao_flow = ao_flow[:n]
    ai_flow = ai_flow[:n]

    period = _estimate_period(time, ao_flow)
    if not np.isfinite(period) or period <= 0:
        period = float(ms.getConstant("Parameters", "T")) if hasattr(ms, "getConstant") else float("nan")
    hr_bpm = 60.0 / period if np.isfinite(period) and period > 1e-12 else float("nan")

    ao_vessel = build_aorta_config(segment="ao2", model=ms, t_final=args.tfinal, name="AO_compare")
    ai_vessel = build_aorta_config(segment="ai", model=ms, t_final=args.tfinal, name="AI_compare")

    ao_velocity = convert_flow_to_velocity(ao_flow, ao_vessel, hr_bpm=hr_bpm, kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S)
    ai_velocity = convert_flow_to_velocity(ai_flow, ai_vessel, hr_bpm=hr_bpm, kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S)

    print(f"\nSimulation summary")
    print(f"  Patient ID: {args.patient_id}")
    print(f"  GA: {args.ga:.2f} weeks")
    print(f"  IUGR flag from patient module: {patient_is_iugr}")
    print(f"  Period: {period:.6g} s   HR: {hr_bpm:.6g} bpm")
    print(f"  AO vessel: diameter={ao_vessel.diameter_cm:.6g} cm methodology={ao_vessel.methodology}")
    print(f"  AI vessel: diameter={ai_vessel.diameter_cm:.6g} cm methodology={ai_vessel.methodology}")

    ao_stats = _waveform_summary("AO", time, ao_flow, ao_velocity, period)
    ai_stats = _waveform_summary("AI", time, ai_flow, ai_velocity, period)

    summary = {
        "patient_id": args.patient_id,
        "ga_weeks": args.ga,
        "patient_is_iugr": patient_is_iugr,
        "period_s": period,
        "heart_rate_bpm": hr_bpm,
        "ao": {
            "vessel": {"name": ao_vessel.name, "diameter_cm": ao_vessel.diameter_cm, "methodology": ao_vessel.methodology},
            "stats": ao_stats,
        },
        "ai": {
            "vessel": {"name": ai_vessel.name, "diameter_cm": ai_vessel.diameter_cm, "methodology": ai_vessel.methodology},
            "stats": ai_stats,
        },
    }

    last_cycle = _slice_waveform_window(
        time,
        {"ao_flow": ao_flow, "ai_flow": ai_flow, "ao_velocity": ao_velocity, "ai_velocity": ai_velocity},
        period,
        1,
    )
    last_5_cycles = _slice_waveform_window(
        time,
        {"ao_flow": ao_flow, "ai_flow": ai_flow, "ao_velocity": ao_velocity, "ai_velocity": ai_velocity},
        period,
        5,
    )

    def _write_waveform_csv(path: Path, window: dict[str, np.ndarray]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "ao_flow_cm3_s", "ai_flow_cm3_s", "ao_velocity_cm_s", "ai_velocity_cm_s"])
            for idx in range(window["time"].size):
                writer.writerow([
                    float(window["time"][idx]),
                    float(window["ao_flow"][idx]),
                    float(window["ai_flow"][idx]),
                    float(window["ao_velocity"][idx]),
                    float(window["ai_velocity"][idx]),
                ])

    _write_waveform_csv(outdir / "ao_ai_last_cycle.csv", last_cycle)
    _write_waveform_csv(outdir / "ao_ai_last_5_cycles.csv", last_5_cycles)

    with open(outdir / "ao_ai_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_csv = outdir / "ao_ai_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "vessel",
            "diameter_cm",
            "methodology",
            "flow_min_cm3_s",
            "flow_max_cm3_s",
            "flow_mean_cm3_s",
            "velocity_min_cm_s",
            "velocity_max_cm_s",
            "velocity_mean_cm_s",
            "psv_cm_s",
            "edv_cm_s",
            "pi",
            "ri",
            "heart_rate_bpm",
            "period_s",
        ])
        for vessel_name, payload in ("AO", summary["ao"]), ("AI", summary["ai"]):
            vessel = payload["vessel"]
            flow_stats = payload["stats"]["flow"]
            vel_stats = payload["stats"]["velocity"]
            writer.writerow([
                vessel_name,
                vessel["diameter_cm"],
                vessel["methodology"],
                flow_stats["min"],
                flow_stats["max"],
                flow_stats["mean"],
                vel_stats["min"],
                vel_stats["max"],
                vel_stats["mean"],
                payload["stats"]["psv"],
                payload["stats"]["edv"],
                payload["stats"]["pi"],
                payload["stats"]["ri"],
                hr_bpm,
                period,
            ])

    import matplotlib.pyplot as plt

    def _plot_window(path: Path, title: str, window: dict[str, np.ndarray]) -> None:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        axes[0].plot(window["time"], window["ao_flow"], label="AO flow", color="#1f77b4")
        axes[0].plot(window["time"], window["ai_flow"], label="AI flow", color="#ff7f0e")
        axes[0].set_ylabel("Flow [cm^3/s]")
        axes[0].legend(loc="upper right")
        axes[0].grid(True, alpha=0.25)

        axes[1].plot(window["time"], window["ao_velocity"], label="AO velocity", color="#1f77b4")
        axes[1].plot(window["time"], window["ai_velocity"], label="AI velocity", color="#ff7f0e")
        axes[1].set_xlabel("Time [s]")
        axes[1].set_ylabel("Velocity [cm/s]")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.25)

        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    _plot_window(outdir / "ao_ai_last_cycle.png", "AO vs AI flow-to-velocity conversion - last cycle", last_cycle)
    _plot_window(outdir / "ao_ai_last_5_cycles.png", "AO vs AI flow-to-velocity conversion - last 5 cycles", last_5_cycles)

    print(f"\nSaved outputs to: {outdir}")
    print("  - ao_ai_last_cycle.csv")
    print("  - ao_ai_last_5_cycles.csv")
    print("  - ao_ai_summary.json")
    print("  - ao_ai_summary.csv")
    if not args.no_plot:
        print("  - ao_ai_last_cycle.png")
        print("  - ao_ai_last_5_cycles.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())