"""Extract simulated Doppler velocity waveforms from optimization results."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for path in (str(SCRIPT_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from analyze import _build_patient_ua_vessel, _patient_cpr_value, last_cycle_mask, safe_float
from flow_to_velocity import (
    VesselConfig,
    build_aorta_config,
    build_ductus_venosus_config,
    convert_flow_to_velocity,
    resolve_kinematic_viscosity_cm2_s,
)

MCA_REFERENCE_DIAMETER_CM = 0.25
AI_REFERENCE_DIAMETER_CM = 0.395
DV_REFERENCE_DIAMETER_CM = 0.141

VESSEL_BPM_KEYS = {
    "UA": "PSV_UA",
    "MCA": "PSV_MCA",
    "AOI": "PSV_AoI",
    "AI": "PSV_AoI",
    "DV": "DV_S_peak",
}


@dataclass
class SimulatedWaveform:
    results_path: Path
    vessel: str
    time_s: np.ndarray
    velocity_cm_s: np.ndarray
    period_s: float
    hr_bpm: float
    vessel_config_name: str


def resolve_optimization_results_path(path: Path) -> Path:
    """Resolve a run directory (single or adaptive) to optimization_results.json."""
    path = path.resolve()
    if path.is_file():
        if path.name == "optimization_results.json":
            return path
        raise FileNotFoundError(f"Expected optimization_results.json, got {path}")

    direct = path / "optimization_results.json"
    if direct.exists():
        return direct

    final_ptr = path / "final_stage.json"
    if final_ptr.exists():
        from compare_runs import resolve_adaptive_final_results

        return resolve_adaptive_final_results(path)

    raise FileNotFoundError(
        f"No optimization_results.json under {path} (and no final_stage.json for adaptive runs)."
    )


def _load_model_interface():
    from SA.model_interface import ModelInterface

    return ModelInterface(
        lib_path=str(PROJECT_ROOT),
        model_path=str(PROJECT_ROOT / "model_fetal_36" / "Main.cellml"),
        include_dir=str(PROJECT_ROOT / "include"),
        lib_dir=str(PROJECT_ROOT / "lib"),
    )


def _safe_get_array(model, component: str, variable: str) -> np.ndarray | None:
    try:
        arr = np.asarray(model.getVariable(component, variable), dtype=float)
    except Exception:
        return None
    if arr.size == 0:
        return None
    return arr


def _extract_flow_signal(model, vessel: str) -> np.ndarray | None:
    vessel_norm = vessel.strip().upper()
    if vessel_norm == "UA":
        flow = _safe_get_array(model, "UA_RC", "Qo")
        return None if flow is None else flow / 2.0
    if vessel_norm == "MCA":
        left = _safe_get_array(model, "ICaroAL_RCL", "Qo")
        right = _safe_get_array(model, "ICaroAR_RCL", "Qo")
        if left is None or right is None:
            return None
        n = min(left.size, right.size)
        return 0.75 * (left[:n] + right[:n]) * 0.743
    if vessel_norm in {"AOI", "AI"}:
        return _safe_get_array(model, "AI_RCL", "Qo")
    if vessel_norm == "DV":
        return _safe_get_array(model, "Bif_UVin_DV1out_HE2out", "Qo1")
    raise ValueError(f"Unsupported vessel for simulated waveform: {vessel}")


def _build_vessel_config(
    vessel: str,
    results: dict,
    *,
    model,
) -> VesselConfig:
    vessel_norm = vessel.strip().upper()
    patient = results.get("patient", {}) or {}
    patient_ga = safe_float(patient.get("GA_weeks"))
    patient_efw = safe_float(patient.get("EFW_ecoIMPACT"))
    patient_efw_grams = patient_efw if math.isfinite(patient_efw) and patient_efw > 0 else None
    patient_cpr = _patient_cpr_value(results.get("patient_metrics", {}) or {})
    if not math.isfinite(patient_cpr):
        patient_cpr = safe_float(patient.get("CPR"))
    is_iugr = bool(patient.get("is_iugr", False))

    if vessel_norm == "UA":
        return _build_patient_ua_vessel(
            patient_ga,
            patient_cpr,
            efw_grams=patient_efw_grams,
            name="UA_cycle_velocity",
        )
    if vessel_norm == "MCA":
        try:
            from Optimization.compute_radius import compute_mca_diameter_cm

            diameter_cm = compute_mca_diameter_cm(
                patient_ga if math.isfinite(patient_ga) else 36.0,
                efw_grams=patient_efw_grams,
                is_iugr=is_iugr,
                model=model,
            )
        except Exception:
            diameter_cm = MCA_REFERENCE_DIAMETER_CM
        return VesselConfig(
            name="MCA_cycle_velocity",
            diameter_cm=float(diameter_cm),
            methodology="dynamic_womersley",
        )
    if vessel_norm in {"AOI", "AI"}:
        try:
            return build_aorta_config(
                "ai",
                ga_weeks=patient_ga if math.isfinite(patient_ga) else None,
                efw_grams=patient_efw_grams,
                is_iugr=is_iugr,
                model=model,
                name="AI_cycle_velocity",
            )
        except Exception:
            return VesselConfig(
                name="AI_cycle_velocity",
                diameter_cm=AI_REFERENCE_DIAMETER_CM,
                methodology="dynamic_womersley",
            )
    if vessel_norm == "DV":
        try:
            return build_ductus_venosus_config(
                ga_weeks=patient_ga if math.isfinite(patient_ga) else None,
                efw_grams=patient_efw_grams,
                is_iugr=is_iugr,
                model=model,
                name="DV_cycle_velocity",
            )
        except Exception:
            return VesselConfig(
                name="DV_cycle_velocity",
                diameter_cm=DV_REFERENCE_DIAMETER_CM,
                methodology="dynamic_womersley",
            )
    raise ValueError(f"Unsupported vessel for simulated waveform: {vessel}")


def _resolve_hr_bpm(results: dict, vessel: str, model_hr_bpm: float) -> float:
    vessel_norm = vessel.strip().upper()
    bpm_key = VESSEL_BPM_KEYS.get(vessel_norm, "")
    pmap = (results.get("patient", {}) or {}).get("psv_bpm_by_metric", {}) or {}
    bpm = safe_float(pmap.get(bpm_key))
    if math.isfinite(bpm) and bpm > 0:
        return bpm
    return model_hr_bpm


def _viscosity_key(vessel: str) -> str:
    vessel_norm = vessel.strip().upper()
    if vessel_norm == "UA":
        return "ua"
    if vessel_norm == "MCA":
        return "mca"
    if vessel_norm in {"AOI", "AI"}:
        return "aorta"
    if vessel_norm == "DV":
        return "dv"
    raise ValueError(f"Unsupported vessel: {vessel}")


def extract_simulated_velocity_waveform(
    results_path: Path,
    vessel: str,
    *,
    t_final: float = 20.0,
    flip_velocity: bool = False,
    interface_factory: Callable[[], object] | None = None,
) -> SimulatedWaveform:
    """Re-run the optimized model and return the last-cycle velocity waveform."""
    results_path = Path(results_path).resolve()
    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    optimized_params = (results.get("optimized", {}) or {}).get("parameters", {}) or {}
    if not optimized_params:
        raise ValueError(f"No optimized parameters in {results_path}")

    interface = interface_factory() if interface_factory is not None else _load_model_interface()
    interface.load_model()
    interface.model.resetStatesAndConstants()
    interface.model.t = []
    interface.set_parameters(optimized_params)
    if not interface.run_simulation(t_final=t_final):
        raise RuntimeError(f"Simulation failed for {results_path}")

    time = np.asarray(interface.model.t, dtype=float)
    period = float(interface.model.getConstant("Parameters", "T"))
    model_hr_bpm = 60.0 / period if period > 1e-12 else float("nan")
    hr_bpm = _resolve_hr_bpm(results, vessel, model_hr_bpm)

    flow = _extract_flow_signal(interface.model, vessel)
    if flow is None:
        raise RuntimeError(f"Could not extract model flow for vessel {vessel!r}")

    n = min(time.size, flow.size)
    time = time[:n]
    flow = flow[:n]

    vessel_config = _build_vessel_config(vessel, results, model=interface.model)
    patient = results.get("patient", {}) or {}
    patient_ga = safe_float(patient.get("GA_weeks"))
    is_iugr = bool(patient.get("is_iugr", False))
    nu = resolve_kinematic_viscosity_cm2_s(
        patient_ga if math.isfinite(patient_ga) else 36.0,
        _viscosity_key(vessel),
        is_iugr=is_iugr,
    )

    velocity = convert_flow_to_velocity(
        flow,
        vessel_config,
        hr_bpm=hr_bpm,
        kinematic_viscosity_cm2_s=nu,
    )
    mask = last_cycle_mask(time, period)
    if mask.sum() < 4:
        raise RuntimeError("Not enough samples in the last cardiac cycle.")

    cycle_time = time[mask] - time[mask][0]
    cycle_velocity = np.asarray(velocity[mask], dtype=float)
    if flip_velocity:
        cycle_velocity = -cycle_velocity

    return SimulatedWaveform(
        results_path=results_path,
        vessel=vessel.strip().upper(),
        time_s=cycle_time,
        velocity_cm_s=cycle_velocity,
        period_s=period,
        hr_bpm=hr_bpm,
        vessel_config_name=vessel_config.name,
    )


def write_simulated_waveform_csv(path: Path, waveform: SimulatedWaveform) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "velocity_cm_s", "kind"])
        for t, v in zip(waveform.time_s, waveform.velocity_cm_s):
            writer.writerow([f"{t:.8g}", f"{v:.8g}", "simulated"])
