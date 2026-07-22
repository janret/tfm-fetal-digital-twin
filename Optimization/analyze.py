from __future__ import annotations
#!/usr/bin/env python3
"""Analyze optimization results for a patient (all constraints).

This report summarizes parameter changes, biomarker targets, CCO/coronary
fraction, and Womersley numbers using the stored JSON artifacts.
The patient ID is detected from the results file or can be provided with
`--patient-id`.
"""


import argparse
import contextlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flow_to_velocity import (
    VesselConfig,
    build_aorta_config,
    build_ductus_venosus_config,
    build_umbilical_artery_config,
    convert_flow_to_velocity,
    DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_BLOOD_DENSITY_KG_M3 = 1060.0
DEFAULT_BLOOD_VISCOSITY_PA_S = 0.004
DV_AREA_CM2 = 0.0157
DV_AREA_FACTOR = 0.7
UA_DIAMETER_CM = 0.30
MCA_DIAMETER_CM = 0.25
DV_REFERENCE_DIAMETER_CM = 0.141
AO_REFERENCE_DIAMETER_CM = 0.722


def _patient_cpr_value(metrics: dict[str, float]) -> float:
    cpr_value = safe_float(metrics.get("CPR"))
    if math.isfinite(cpr_value):
        return cpr_value

    pi_ua = safe_float(metrics.get("PI_UA"))
    pi_mca = safe_float(metrics.get("PI_MCA"))
    if math.isfinite(pi_ua) and math.isfinite(pi_mca) and pi_ua > 1e-9:
        return float(pi_mca / pi_ua)
    return float("nan")


def _patient_is_iugr(cpr_value: float) -> bool:
    return bool(math.isfinite(cpr_value) and cpr_value < 1.0)


def _build_patient_ua_vessel(
    ga_weeks: float,
    cpr_value: float,
    *,
    efw_grams: float | None = None,
    name: str = "UA_psv",
) -> VesselConfig:
    ga_value = ga_weeks if math.isfinite(ga_weeks) else 36.0
    return build_umbilical_artery_config(
        ga_value,
        efw_grams=efw_grams,
        is_iugr=_patient_is_iugr(cpr_value),
        name=name,
    )


def _ai_diameter_cm_from_model(interface, final_parameters: dict[str, float], optimized_parameter_names: list[str]) -> float:
    return 0.395


def _diameter_cm_from_model_rl(
    interface,
    final_parameters: dict[str, float],
    resistance_param: str,
    inductance_param: str,
    fallback_diameter_cm: float,
    min_diameter_cm: float,
    max_diameter_cm: float,
) -> float:
    resistance = safe_float(final_parameters.get(resistance_param))
    inductance = safe_float(final_parameters.get(inductance_param))
    if not math.isfinite(resistance) or not math.isfinite(inductance) or resistance <= 0.0 or inductance <= 0.0:
        return fallback_diameter_cm

    radius_m = math.sqrt((8.0 * DEFAULT_BLOOD_VISCOSITY_PA_S * inductance) / (DEFAULT_BLOOD_DENSITY_KG_M3 * resistance))
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        return fallback_diameter_cm

    diameter_cm = float(radius_m) * 200.0
    if diameter_cm < min_diameter_cm or diameter_cm > max_diameter_cm:
        return fallback_diameter_cm
    return diameter_cm

_trapz = getattr(np, "trapezoid", None) or np.trapz


class Tee:
    """Write to multiple streams simultaneously."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def safe_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def last_cycle_mask(time: np.ndarray, period: float) -> np.ndarray:
    if period <= 0 or time.size < 2:
        return np.zeros(time.size, dtype=bool)
    t_end = time[-1]
    t_start = t_end - period
    if t_start < time[0]:
        return np.zeros(time.size, dtype=bool)
    return (time >= t_start) & (time <= t_end)


def area_from_radius_m(radius_m: float) -> float:
    radius_cm = radius_m * 100.0
    return math.pi * radius_cm ** 2


def area_from_diameter_cm(diameter_cm: float) -> float:
    return math.pi * (diameter_cm / 2.0) ** 2


def convert_dv_flow_to_velocity(flow_cm3_s: float) -> float:
    return float(flow_cm3_s / (DV_AREA_FACTOR * DV_AREA_CM2))


def compute_cycle_flow_metrics(time: np.ndarray, flow: np.ndarray, period: float) -> dict[str, float]:
    mask = last_cycle_mask(time, period)
    if mask.sum() < 4:
        return {
            "sv_pos": float("nan"),
            "co_pos": float("nan"),
            "sv_net": float("nan"),
            "co_net": float("nan"),
            "q_mean": float("nan"),
            "co_mean": float("nan"),
        }

    t_cycle = time[mask]
    q_cycle = flow[mask]

    # Gross forward stroke volume: integrate positive flow but keep the original
    # time grid to avoid creating artificially large trapezoids.
    q_positive = np.maximum(q_cycle, 0.0)
    sv_pos = float(_trapz(q_positive, t_cycle)) if mask.sum() >= 4 else float("nan")

    sv_net = float(_trapz(q_cycle, t_cycle))
    q_mean = float(np.mean(q_cycle))

    if period > 0:
        co_pos = sv_pos / period * 60.0 if np.isfinite(sv_pos) else float("nan")
        co_net = sv_net / period * 60.0
        co_mean = q_mean * 60.0
    else:
        co_pos = float("nan")
        co_net = float("nan")
        co_mean = float("nan")

    return {
        "sv_pos": sv_pos,
        "co_pos": co_pos,
        "sv_net": sv_net,
        "co_net": co_net,
        "q_mean": q_mean,
        "co_mean": co_mean,
    }


def compute_cycle_velocity_metrics(
    time: np.ndarray,
    flow: np.ndarray,
    period: float,
    vessel: VesselConfig,
) -> dict[str, float]:
    mask = last_cycle_mask(time, period)
    if mask.sum() < 4:
        return {"psv": float("nan"), "edv": float("nan")}

    hr_bpm = 60.0 / period if period > 1e-12 else float("nan")
    if not math.isfinite(hr_bpm) or hr_bpm <= 0:
        return {"psv": float("nan"), "edv": float("nan")}

    velocity = convert_flow_to_velocity(
        flow,
        vessel,
        hr_bpm=hr_bpm,
        kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
    )
    cycle_velocity = velocity[mask]
    return {
        "psv": float(np.max(cycle_velocity)),
        "edv": float(np.min(cycle_velocity)),
    }


def compute_last_cycle_signal_stats(
    time: np.ndarray,
    signal: np.ndarray,
    period: float,
) -> dict[str, float]:
    """Compute min/max/mean for a signal over the last available cardiac cycle."""
    n = min(time.size, signal.size)
    if n < 4:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}

    t = time[:n]
    s = signal[:n]
    mask = last_cycle_mask(t, period)
    if mask.sum() < 4:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan")}

    s_cycle = s[mask]
    return {
        "min": float(np.min(s_cycle)),
        "max": float(np.max(s_cycle)),
        "mean": float(np.mean(s_cycle)),
    }


def compute_ai_radius_from_rl(
    interface,
    params: dict[str, float],
    rho_kg_m3: float,
    mu_pa_s: float,
) -> float | None:
    r_val = params.get("Parameters.Risthm")
    l_val = params.get("Parameters.Listhm")

    if r_val is None:
        try:
            r_val = interface.model.getConstant("Parameters", "Risthm")
        except Exception:
            r_val = None
    if l_val is None:
        try:
            l_val = interface.model.getConstant("Parameters", "Listhm")
        except Exception:
            l_val = None

    r_val = float(r_val) if r_val is not None else float("nan")
    l_val = float(l_val) if l_val is not None else float("nan")

    if not np.isfinite(r_val) or not np.isfinite(l_val):
        return None
    if r_val <= 0 or l_val <= 0 or rho_kg_m3 <= 0 or mu_pa_s <= 0:
        return None

    return float(np.sqrt((8.0 * mu_pa_s * l_val) / (rho_kg_m3 * r_val)))


def compute_waveform_metrics(
    params: dict[str, float],
    t_final: float,
    rho_kg_m3: float,
    mu_pa_s: float,
    ga_weeks: float = float("nan"),
    cpr_value: float = float("nan"),
) -> dict[str, object]:
    interface = None
    try:
        from SA.model_interface import ModelInterface
    except Exception:
        ModelInterface = None

    if ModelInterface is not None:
        try:
            interface = ModelInterface(
                lib_path=str(_PROJECT_ROOT),
                model_path=str(_PROJECT_ROOT / "model_fetal_36" / "Main.cellml"),
                include_dir=str(_PROJECT_ROOT / "include"),
                lib_dir=str(_PROJECT_ROOT / "lib"),
            )
        except Exception:
            interface = None

    if interface is None:
        try:
            from optimise import _CellMLModel, _INCLUDE_DIR, _LIB_DIR, _MODEL_PATH

            interface = _CellMLModel(
                _MODEL_PATH,
                _INCLUDE_DIR,
                _LIB_DIR,
                suppress_solver_stderr=True,
            )
        except Exception as exc:
            print(f"WARNING: Unable to load model interface ({exc}); skipping waveform metrics.")
            return {
                "ai_psv": float("nan"),
                "ai_edv": float("nan"),
                "aov": {},
                "pv": {},
            }

    try:
        interface.load_model()
    except Exception as exc:
        print(f"WARNING: Unable to load CellML model ({exc}); skipping waveform metrics.")
        return {
            "ai_psv": float("nan"),
            "ai_edv": float("nan"),
            "aov": {},
            "pv": {},
        }

    interface.model.resetStatesAndConstants()
    interface.model.t = []
    interface.set_parameters(params)
    ok = interface.run_simulation(t_final=t_final)
    if not ok:
        return {
            "ai_psv": float("nan"),
            "ai_edv": float("nan"),
            "aov": {},
            "pv": {},
        }

    time = np.asarray(interface.model.t)
    try:
        period = float(interface.model.getConstant("Parameters", "T"))
    except Exception:
        period = float("nan")

    def safe_get_array(component: str, variable: str) -> np.ndarray | None:
        try:
            return np.asarray(interface.model.getVariable(component, variable))
        except Exception:
            return None

    ai_flow = safe_get_array("AI_RCL", "Qo")
    aov_flow = safe_get_array("Bif_LVin_AA1out_Coronary_2out", "Qo1")
    pv_flow = safe_get_array("RV", "Qo")
    pa_flow = safe_get_array("Bif_PAin_LUNG1out_DA2out", "Qo1")
    ua_flow = safe_get_array("UA_RC", "Qo")

    # Signals used in waveform plotting
    lv_pressure = safe_get_array("LV", "Pi")
    rv_pressure = safe_get_array("RV", "Pi")
    lv_volume = safe_get_array("LV", "Vcav")
    rv_volume = safe_get_array("RV", "Vcav")
    la_pressure = safe_get_array("LA", "Pi")
    ra_pressure = safe_get_array("RA", "Pi")
    la_volume = safe_get_array("LA", "Vcav")
    ra_volume = safe_get_array("RA", "Vcav")
    la_flow = safe_get_array("LA", "Qo")
    ra_flow = safe_get_array("RA", "Qo")
    ua_pressure = safe_get_array("UA_RC", "Pi")
    dv_flow = safe_get_array("Bif_UVin_DV1out_HE2out", "Qo1")
    dv_pressure = safe_get_array("Bif_UVin_DV1out_HE2out", "Pi")
    ai_pressure = safe_get_array("AI_RCL", "Pi")
    da_flow = safe_get_array("Bif_PAin_LUNG1out_DA2out", "Qo2")
    da_pressure = safe_get_array("Bif_PAin_LUNG1out_DA2out", "Pi")
    pa_pressure = safe_get_array("Bif_PAin_LUNG1out_DA2out", "Pi")
    aorta_pressure = safe_get_array("Bif_LVin_AA1out_Coronary_2out", "Pi")

    ica_left_flow = safe_get_array("ICaroAL_RCL", "Qo")
    ica_right_flow = safe_get_array("ICaroAR_RCL", "Qo")
    if ica_left_flow is not None and ica_right_flow is not None:
        mca_flow = 0.75 * (ica_left_flow + ica_right_flow)
        mca_pi_left = safe_get_array("ICaroAL_RCL", "Pi")
        mca_pi_right = safe_get_array("ICaroAR_RCL", "Pi")
        if mca_pi_left is not None and mca_pi_right is not None:
            mca_pressure = 0.5 * (mca_pi_left + mca_pi_right)
        else:
            mca_pressure = None
    else:
        try:
            mca_flow = np.asarray(interface.compute_MCA_signal())
        except Exception:
            mca_flow = None
        mca_pressure = None

    if ai_flow is None or aov_flow is None or pv_flow is None or ua_flow is None or mca_flow is None:
        return {
            "ai_psv": float("nan"),
            "ai_edv": float("nan"),
            "aov": {},
            "pv": {},
            "ua": {},
            "mca": {},
            "plotted_cycle_stats": {},
        }

    # Compute last-cycle stats for all plotted signals.
    plotted_cycle_stats: dict[str, dict[str, float]] = {}

    def add_plotted_stat(name: str, signal: np.ndarray | None) -> None:
        if signal is None:
            return
        stats = compute_last_cycle_signal_stats(time, signal, period)
        if any(np.isfinite(stats[k]) for k in ("min", "max", "mean")):
            plotted_cycle_stats[name] = stats

    add_plotted_stat("LV.Pi", lv_pressure)
    add_plotted_stat("RV.Pi", rv_pressure)
    add_plotted_stat("LV.Vcav", lv_volume)
    add_plotted_stat("RV.Vcav", rv_volume)
    add_plotted_stat("AOV.Qo1", aov_flow)
    add_plotted_stat("PV.RV.Qo", pv_flow)
    add_plotted_stat("PA.Qo1", pa_flow)

    add_plotted_stat("LA.Pi", la_pressure)
    add_plotted_stat("RA.Pi", ra_pressure)
    add_plotted_stat("LA.Vcav", la_volume)
    add_plotted_stat("RA.Vcav", ra_volume)
    add_plotted_stat("LA.Qo", la_flow)
    add_plotted_stat("RA.Qo", ra_flow)

    add_plotted_stat("UA.Qo", ua_flow)
    add_plotted_stat("UA.Pi", ua_pressure)
    add_plotted_stat("DV.Qo1", dv_flow)
    add_plotted_stat("DV.Pi", dv_pressure)
    add_plotted_stat("MCA.Q", mca_flow)
    add_plotted_stat("MCA.Pi", mca_pressure)

    add_plotted_stat("AI.Qo", ai_flow)
    add_plotted_stat("AI.Pi", ai_pressure)
    add_plotted_stat("DA.Qo2", da_flow)
    add_plotted_stat("DA.Pi", da_pressure)
    add_plotted_stat("PA.Pi", pa_pressure)
    add_plotted_stat("AORTA.Pi", aorta_pressure)

    n = min(time.size, ai_flow.size)
    n = min(n, aov_flow.size, pv_flow.size, ua_flow.size, mca_flow.size)
    if n < 4:
        return {
            "ai_psv": float("nan"),
            "ai_edv": float("nan"),
            "aov": {},
            "pv": {},
            "ua": {},
            "mca": {},
            "plotted_cycle_stats": plotted_cycle_stats,
        }
    time = time[:n]
    ai_flow = ai_flow[:n]
    aov_flow = aov_flow[:n]
    pv_flow = pv_flow[:n]
    ua_flow = ua_flow[:n]
    mca_flow = mca_flow[:n]

    radius_m = compute_ai_radius_from_rl(interface, params, rho_kg_m3, mu_pa_s)
    if radius_m is None:
        ua_vessel = _build_patient_ua_vessel(ga_weeks, cpr_value, name="UA_cycle_velocity")
        mca_vessel = VesselConfig(name="MCA_cycle_velocity", diameter_cm=MCA_DIAMETER_CM, methodology="dynamic_womersley")
        return {
            "ai_psv": float("nan"),
            "ai_edv": float("nan"),
            "aov": compute_cycle_flow_metrics(time, aov_flow, period),
            "pv": compute_cycle_flow_metrics(time, pv_flow, period),
            "ua": compute_cycle_velocity_metrics(time, ua_flow, period, ua_vessel),
            "mca": compute_cycle_velocity_metrics(time, mca_flow, period, mca_vessel),
            "plotted_cycle_stats": plotted_cycle_stats,
        }

    ai_diameter_cm = float(radius_m) * 200.0
    ai_vessel = VesselConfig(
        name="AI_cycle_velocity",
        diameter_cm=ai_diameter_cm,
        methodology="dynamic_womersley",
    )
    ai_vel = convert_flow_to_velocity(
        ai_flow,
        ai_vessel,
        hr_bpm=60.0 / period if period > 1e-12 else float("nan"),
        kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
    )
    mask = last_cycle_mask(time, period)
    if mask.sum() < 4:
        return {
            "ai_psv": float("nan"),
            "ai_edv": float("nan"),
            "aov": {},
            "pv": {},
            "ua": {},
            "mca": {},
        }
    ai_psv = float(np.max(ai_vel[mask]))
    ai_edv = float(np.min(ai_vel[mask]))

    ua_vessel = _build_patient_ua_vessel(ga_weeks, cpr_value, name="UA_cycle_velocity")
    mca_vessel = VesselConfig(name="MCA_cycle_velocity", diameter_cm=MCA_DIAMETER_CM, methodology="dynamic_womersley")

    return {
        "ai_psv": ai_psv,
        "ai_edv": ai_edv,
        "aov": compute_cycle_flow_metrics(time, aov_flow, period),
        "pv": compute_cycle_flow_metrics(time, pv_flow, period),
        "ua": compute_cycle_velocity_metrics(time, ua_flow, period, ua_vessel),
        "mca": compute_cycle_velocity_metrics(time, mca_flow, period, mca_vessel),
        "plotted_cycle_stats": plotted_cycle_stats,
    }


def print_plotted_cycle_stats(stats: dict[str, dict[str, float]]) -> None:
    print("\nPlotted waveform stats (last available cardiac cycle):")
    if not stats:
        print("  No plotted-cycle stats available.")
        return

    print(f"  {'Metric':<12}  {'Min':>12}  {'Max':>12}  {'Mean':>12}")
    print("  " + "-" * 54)
    for metric in sorted(stats.keys()):
        row = stats.get(metric, {})
        print(
            f"  {metric:<12}  {fmt(safe_float(row.get('min'))):>12}"
            f"  {fmt(safe_float(row.get('max'))):>12}"
            f"  {fmt(safe_float(row.get('mean'))):>12}"
        )

def print_flow_balance_table(title: str, baseline: dict[str, object], optimized: dict[str, object]) -> None:
    print(f"\n{title}:")
    print(
        "  {name:<6}  {sv_pos:>10}  {co_pos:>10}  {sv_net:>10}  {co_net:>10}  {q_mean:>10}".format(
            name="Valve",
            sv_pos="SV(+)",
            co_pos="CO(+)",
            sv_net="SV(net)",
            co_net="CO(net)",
            q_mean="Qmean",
        )
    )
    print("  " + "-" * 66)
    for valve in ("aov", "pv"):
        base = baseline.get(valve, {}) if isinstance(baseline, dict) else {}
        opt = optimized.get(valve, {}) if isinstance(optimized, dict) else {}

        print(
            "  {name:<6}  {sv_pos:>10}  {co_pos:>10}  {sv_net:>10}  {co_net:>10}  {q_mean:>10}".format(
                name=valve.upper(),
                sv_pos=fmt(safe_float(opt.get("sv_pos"))),
                co_pos=fmt(safe_float(opt.get("co_pos"))),
                sv_net=fmt(safe_float(opt.get("sv_net"))),
                co_net=fmt(safe_float(opt.get("co_net"))),
                q_mean=fmt(safe_float(opt.get("q_mean"))),
            )
        )
        print(
            "  {name:<6}  {sv_pos:>10}  {co_pos:>10}  {sv_net:>10}  {co_net:>10}  {q_mean:>10}".format(
                name=valve.upper() + "_B",
                sv_pos=fmt(safe_float(base.get("sv_pos"))),
                co_pos=fmt(safe_float(base.get("co_pos"))),
                sv_net=fmt(safe_float(base.get("sv_net"))),
                co_net=fmt(safe_float(base.get("co_net"))),
                q_mean=fmt(safe_float(base.get("q_mean"))),
            )
        )


def read_possible_patients_metrics(
    file_path: Path,
    patient_id: int,
    key_map: dict[str, str],
) -> dict[str, float]:
    if not file_path.exists():
        return {}

    results: dict[str, float] = {}
    current_id = None

    with file_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("ID "):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        current_id = int(parts[1])
                    except ValueError:
                        current_id = None
                continue

            if current_id is not None and current_id != patient_id:
                continue

            parts = line.split()
            if not parts:
                continue

            key = parts[0]
            if key not in key_map:
                continue

            value = None
            for token in parts[1:]:
                try:
                    value = float(token)
                    break
                except ValueError:
                    continue

            if value is None:
                continue

            results[key_map[key]] = value

    return results


def print_parameter_table(nominal: dict[str, float], optimized: dict[str, float]) -> None:
    print("\nParameter values table:")
    print(f"  {'Parameter':<22}  {'Baseline':>12}  {'Optimized':>12}  {'Ratio':>8}")
    print("  " + "-" * 62)

    for pname in sorted(optimized.keys()):
        opt_val = safe_float(optimized.get(pname))
        base_val = safe_float(nominal.get(pname))
        ratio = opt_val / base_val if abs(base_val) > 1e-12 else float("nan")
        label = pname.split(".")[-1]
        ratio_label = fmt(ratio, 3) + "x" if not math.isnan(ratio) else "n/a"
        print(
            f"  {label:<22}  {fmt(base_val, 6):>12}  {fmt(opt_val, 6):>12}  {ratio_label:>8}"
        )


def print_biomarker_table(
    baseline_outputs: dict[str, float],
    optimized_outputs: dict[str, float],
    metrics: dict[str, float],
    objective_targets: dict[str, float] | None = None,
    title: str = "Biomarker comparison",
) -> None:
    print(f"\n{title}:")
    if objective_targets is None:
        print(
            f"  {'Metric':<12}  {'Baseline':>10}  {'Optimized':>10}  {'Target':>10}  {'Opt Err %':>10}"
        )
        print("  " + "-" * 66)
    else:
        print(
            f"  {'Metric':<12}  {'Baseline':>10}  {'Optimized':>10}  {'Target':>10}  {'Opt Err %':>10}  {'InObj':>6}"
        )
        print("  " + "-" * 74)

    for metric in sorted(metrics.keys()):
        target = metrics.get(metric)
        base_val = safe_float(baseline_outputs.get(metric))
        opt_val = safe_float(optimized_outputs.get(metric))
        target_val = safe_float(target)
        # If no clinical/report value is available for this metric, try to
        # fall back to the optimization objective target (using aliases).
        if objective_targets is not None and (math.isnan(target_val) or target is None):
            # Direct key match
            if metric in objective_targets:
                target_val = safe_float(objective_targets.get(metric))
            else:
                # Try velocity alias mapping: v_X -> X
                if isinstance(metric, str) and metric.startswith("v_"):
                    alt = metric[2:]
                    if alt in objective_targets:
                        target_val = safe_float(objective_targets.get(alt))
        # For velocity-style metrics use absolute magnitudes when comparing
        # to clinical targets (targets are positive magnitudes).
        is_velocity_metric = isinstance(metric, str) and metric.startswith("v_")
        cmp_base = abs(base_val) if is_velocity_metric and not math.isnan(base_val) else base_val
        cmp_opt = abs(opt_val) if is_velocity_metric and not math.isnan(opt_val) else opt_val
        cmp_target = abs(target_val) if is_velocity_metric and not math.isnan(target_val) else target_val

        # display magnitudes (use absolute for velocity metrics)
        disp_base = cmp_base
        disp_opt = cmp_opt
        disp_tgt = cmp_target

        if abs(cmp_target) > 1e-12 and not math.isnan(cmp_opt):
            err = 100.0 * (cmp_opt - cmp_target) / cmp_target
        else:
            err = float("nan")

        if objective_targets is None:
            print(
                f"  {metric:<12}  {fmt(disp_base):>10}  {fmt(disp_opt):>10}  {fmt(disp_tgt):>10}  {fmt(err, 1):>10}"
            )
        else:
            # Consider velocity aliases: clinical metrics may use a `v_` prefix
            # (e.g. `v_PSV_UA`) while objective targets use the base name
            # (`PSV_UA`). Treat either as membership in the optimization.
            in_obj = "YES" if metric in objective_targets else "NO"
            if in_obj == "NO" and isinstance(metric, str) and metric.startswith("v_"):
                alt = metric[2:]
                if alt in objective_targets:
                    in_obj = "YES"
            print(
                f"  {metric:<12}  {fmt(disp_base):>10}  {fmt(disp_opt):>10}  {fmt(disp_tgt):>10}  {fmt(err, 1):>10}  {in_obj:>6}"
            )


def print_cco_summary(cco: dict[str, float]) -> None:
    cco_sim = safe_float(cco.get("cco_sim_ml_min"))
    co_lv = safe_float(cco.get("co_lv_ml_min"))
    co_rv = safe_float(cco.get("co_rv_ml_min"))
    cco_target = safe_float(cco.get("cco_target_ml_min"))

    print("\nCombined Cardiac Output (CCO):")
    print(f"  CCO_sim:  {fmt(cco_sim, 2)} mL/min")
    print(f"  CO_LV:    {fmt(co_lv, 2)} mL/min")
    print(f"  CO_RV:    {fmt(co_rv, 2)} mL/min")
    print(f"  Target:   {fmt(cco_target, 2)} mL/min")


def print_coronary_summary(coronary: dict[str, float]) -> None:
    frac = safe_float(coronary.get("fraction_sim"))
    frac_pct = safe_float(coronary.get("fraction_pct"))
    target = safe_float(coronary.get("target_fraction"))
    target_pct = target * 100.0 if not math.isnan(target) else float("nan")

    meets = None
    if not math.isnan(frac) and not math.isnan(target):
        meets = frac <= target + 1e-9

    print("\nCoronary fraction (3% rule):")
    print(f"  Fraction_sim: {fmt(frac, 4)} ({fmt(frac_pct, 2)}%)")
    print(f"  Target:       {fmt(target, 4)} ({fmt(target_pct, 2)}%)")
    if meets is None:
        print("  Meets 3% rule: n/a")
    else:
        print(f"  Meets 3% rule: {'YES' if meets else 'NO'}")


def print_womersley_summary(womersley: dict[str, object]) -> None:
    constants = womersley.get("constants", {}) if isinstance(womersley, dict) else {}
    comps = womersley.get("compartments", []) if isinstance(womersley, dict) else []

    print("\nWomersley numbers:")
    if constants:
        print(
            "  Constants: T={t}s HR={hr} bpm omega={om} rad/s rho={rho} kg/m3 mu={mu} Pa*s".format(
                t=fmt(safe_float(constants.get("T_s")), 3),
                hr=fmt(safe_float(constants.get("HR_bpm")), 2),
                om=fmt(safe_float(constants.get("omega_rad_s")), 3),
                rho=fmt(safe_float(constants.get("rho_kg_m3")), 1),
                mu=fmt(safe_float(constants.get("mu_pa_s")), 5),
            )
        )

    if not comps:
        print("  No Womersley data found.")
        return

    print(f"  {'Compartment':<18}  {'Alpha':>10}  {'Status':>14}")
    print("  " + "-" * 46)
    for comp in comps:
        if not isinstance(comp, dict):
            continue
        name = comp.get("name", "unknown")
        alpha_val = safe_float(comp.get("alpha"))
        status = comp.get("status", "unknown")
        alpha_label = fmt(alpha_val, 3)
        print(f"  {name:<18}  {alpha_label:>10}  {status:>14}")


def run_report(
    results_dir: Path,
    t_final: float,
    compute_ai_metrics: bool,
    rho_kg_m3: float,
    mu_pa_s: float,
) -> None:
    with open(results_dir / "optimization_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    nominal_path = results_dir / "nominal_parameter_values.json"
    if nominal_path.exists():
        with open(nominal_path, "r", encoding="utf-8") as f:
            nominal_values = json.load(f)
    else:
        nominal_values = {}

    baseline = results.get("baseline", {})
    optimized = results.get("optimized", {})

    baseline_params = baseline.get("parameters", {})
    optimized_params = optimized.get("parameters", {})

    # Prefer velocity-enhanced outputs when available; overlay them on raw
    baseline_raw = baseline.get("outputs_raw", {}) or {}
    baseline_vel = baseline.get("outputs_with_velocity", {}) or {}
    baseline_outputs = {**baseline_raw, **baseline_vel}

    optimized_raw = optimized.get("outputs_raw", {}) or {}
    optimized_vel = optimized.get("outputs_with_velocity", {}) or {}
    optimized_outputs = {**optimized_raw, **optimized_vel}
    targets = results.get("targets", {})
    patient_metrics = results.get("patient_metrics", {})
    report_only_targets = results.get("report_only_targets", {})
    cardiac_timing = results.get("cardiac_timing", {}) or {}
    objective_targets = dict(targets)
    objective_targets.update(cardiac_timing.get("active_targets") or {})

    velocity_aliases = {
        "PSV_UA": "v_PSV_UA",
        "PSV_ACM": "v_PSV_MCA",
        "EDV_UA": "v_EDV_UA",
        "PSV_MCA": "v_PSV_MCA",
        "EDV_MCA": "v_EDV_MCA",
        "PSV_AI": "v_PSV_AoI",
        "EDV_AI": "v_EDV_AoI",
        "PI_AI": "PI_AoI",
        "DV_S_peak": "v_DV_S_peak",
        "DV_D_peak": "v_DV_D_peak",
        "DV_a_wave": "v_DV_a_wave",
    }

    if patient_metrics:
        clinical_metrics: dict[str, float] = {}
        for key, value in patient_metrics.items():
            metric_key = velocity_aliases.get(key, key)
            clinical_metrics[metric_key] = value
    else:
        clinical_metrics = {**targets, **report_only_targets}

    # Try to supplement clinical metrics from Possible_patients.txt for the
    # current patient if available. The patient id is taken from the results
    # file when present; otherwise this step is skipped.
    possible_patients_path = _PROJECT_ROOT / "Optimization" / "Possible_patients.txt"
    possible_map = {
        "PSV_AoI": "v_PSV_AoI",
        "EDV_AoI": "v_EDV_AoI",
    }
    # Determine patient id from results if present
    patient_id = None
    try:
        with open(results_dir / "optimization_results.json", "r", encoding="utf-8") as fh:
            jr = json.load(fh)
            patient_id = int(jr.get("patient", {}).get("study_id")) if jr.get("patient") else None
    except Exception:
        patient_id = None

    if patient_id is not None:
        possible_metrics = read_possible_patients_metrics(possible_patients_path, patient_id, possible_map)
        for key, value in possible_metrics.items():
            if key not in clinical_metrics or math.isnan(safe_float(clinical_metrics.get(key))):
                clinical_metrics[key] = value

    flow_checks_baseline: dict[str, object] = {}
    flow_checks_optimized: dict[str, object] = {}
    if True:
        # Use the same methodology as the optimizer's _compute_velocity_overlays
        # to convert saved raw flows into velocities. Prefer values already
        # present in outputs_with_velocity when available.
        try:
            # Try to get a model heart-rate if ModelInterface is available
            from SA.model_interface import ModelInterface
            interface = None
            try:
                interface = ModelInterface(
                    lib_path=str(_PROJECT_ROOT),
                    model_path=str(_PROJECT_ROOT / "model_fetal_36" / "Main.cellml"),
                    include_dir=str(_PROJECT_ROOT / "include"),
                    lib_dir=str(_PROJECT_ROOT / "lib"),
                )
                interface.load_model()
                T = float(interface.model.getConstant("Parameters", "T"))
                model_hr_bpm = 60.0 / T if T > 1e-12 else float("nan")
            except Exception:
                interface = None
                model_hr_bpm = float("nan")
        except Exception:
            interface = None
            model_hr_bpm = float("nan")

        def _resolve_bpm(metric_name: str) -> float:
            # prefer patient / results bpm mapping when available
            pmap = (results.get("patient", {}) or {}).get("psv_bpm_by_metric", {})
            val = pmap.get(metric_name) or pmap.get(metric_name.replace("v_", ""))
            try:
                bpm = float(val)
            except Exception:
                bpm = float("nan")
            return bpm if np.isfinite(bpm) and bpm > 0 else model_hr_bpm

        # Read raw and velocity dicts
        br = baseline_raw
        bv = baseline_vel
        oraw = optimized_raw
        ovel = optimized_vel

        patient_ga = safe_float((results.get("patient", {}) or {}).get("GA_weeks"))
        patient_efw = safe_float((results.get("patient", {}) or {}).get("EFW_ecoIMPACT"))
        patient_efw_grams = patient_efw if math.isfinite(patient_efw) and patient_efw > 0 else None
        patient_cpr = _patient_cpr_value(clinical_metrics or {})
        if not math.isfinite(patient_cpr):
            patient_cpr = safe_float((results.get("patient", {}) or {}).get("CPR"))
        clinical_metrics.setdefault("CPR", patient_cpr)

        # Resolve vessel configurations
        ua_vessel = _build_patient_ua_vessel(
            patient_ga,
            patient_cpr,
            efw_grams=patient_efw_grams,
            name="UA_psv",
        )
        try:
            from Optimization.compute_radius import compute_mca_diameter_cm

            mca_diameter_cm = compute_mca_diameter_cm(
                patient_ga if math.isfinite(patient_ga) else 36.0,
                efw_grams=patient_efw_grams,
                is_iugr=bool(results.get("patient", {}).get("is_iugr", 0)),
                model=interface.model if interface is not None else None,
            )
            mca_vessel = VesselConfig(
                name="MCA_psv",
                diameter_cm=mca_diameter_cm,
                methodology="dynamic_womersley",
            )
        except Exception:
            mca_vessel = VesselConfig(name="MCA_psv", diameter_cm=MCA_DIAMETER_CM, methodology="dynamic_womersley")
        try:
            ai_vessel = build_aorta_config(
                "ai",
                ga_weeks=patient_ga if math.isfinite(patient_ga) else None,
                efw_grams=patient_efw_grams,
                is_iugr=bool(results.get("patient", {}).get("is_iugr", 0)),
                model=interface.model if interface is not None else None,
                name="AI_psv",
            )
        except Exception:
            ai_vessel = VesselConfig(name="AI_psv", diameter_cm=AI_REFERENCE_DIAMETER_CM, methodology="dynamic_womersley")
        try:
            dv_vessel = build_ductus_venosus_config(
                ga_weeks=patient_ga if math.isfinite(patient_ga) else None,
                efw_grams=patient_efw_grams,
                is_iugr=bool(results.get("patient", {}).get("is_iugr", 0)),
                model=interface.model if interface is not None else None,
                name="DV_psv",
            )
        except Exception:
            dv_vessel = VesselConfig(name="DV_psv", diameter_cm=DV_REFERENCE_DIAMETER_CM, methodology="dynamic_womersley")

        # Helper to convert a single scalar flow -> velocity, preferring existing
        # velocity value in the outputs_with_velocity dict.
        def _q_to_v_scalar(key: str, raw_dict: dict, vel_dict: dict, bpm_key: str) -> float:
            # if velocity already present, use it
            key_aliases = (key, key.replace("_AoI", "_AI"), key.replace("_AI", "_AoI"))
            for lookup_key in key_aliases:
                if lookup_key in vel_dict and vel_dict.get(lookup_key) is not None:
                    return float(vel_dict.get(lookup_key))
            q = None
            for lookup_key in key_aliases:
                q = raw_dict.get(lookup_key)
                if q is not None:
                    break
            if q is None:
                return float("nan")
            bpm = _resolve_bpm(bpm_key)
            try:
                if key in ("PSV_UA", "EDV_UA"):
                    v = convert_flow_to_velocity([float(q)], ua_vessel, hr_bpm=bpm, kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S)[0]
                elif key in ("PSV_MCA", "EDV_MCA"):
                    v = convert_flow_to_velocity([float(q)], mca_vessel, hr_bpm=bpm, kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S)[0]
                elif key in ("PSV_AoI", "EDV_AoI", "PSV_AI", "EDV_AI"):
                    v = convert_flow_to_velocity([float(q)], ai_vessel, hr_bpm=bpm, kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S)[0]
                else:
                    v = convert_flow_to_velocity([float(q)], dv_vessel, hr_bpm=bpm, kinematic_viscosity_cm2_s=DEFAULT_KINEMATIC_VISCOSITY_CM2_S)[0]
                return float(v)
            except Exception:
                return float("nan")

        # Fill optimized and baseline velocity outputs using same mapping as optimizer
        optimized_outputs["v_PSV_UA"] = safe_float(_q_to_v_scalar("PSV_UA", oraw, ovel, "PSV_UA"))
        optimized_outputs["v_EDV_UA"] = safe_float(_q_to_v_scalar("EDV_UA", oraw, ovel, "PSV_UA"))
        optimized_outputs["v_PSV_MCA"] = safe_float(_q_to_v_scalar("PSV_MCA", oraw, ovel, "PSV_MCA"))
        optimized_outputs["v_EDV_MCA"] = safe_float(_q_to_v_scalar("EDV_MCA", oraw, ovel, "PSV_MCA"))
        optimized_outputs["v_PSV_AoI"] = safe_float(_q_to_v_scalar("PSV_AoI", oraw, ovel, "PSV_AI"))
        optimized_outputs["v_EDV_AoI"] = safe_float(_q_to_v_scalar("EDV_AoI", oraw, ovel, "PSV_AI"))
        optimized_outputs["v_DV_S_peak"] = safe_float(_q_to_v_scalar("DV_S_peak", oraw, ovel, "DV_S_peak"))
        optimized_outputs["v_DV_D_peak"] = safe_float(_q_to_v_scalar("DV_D_peak", oraw, ovel, "DV_D_peak"))
        optimized_outputs["v_DV_a_wave"] = safe_float(_q_to_v_scalar("DV_a_wave", oraw, ovel, "DV_a_wave"))

        baseline_outputs["v_PSV_UA"] = safe_float(_q_to_v_scalar("PSV_UA", br, bv, "PSV_UA"))
        baseline_outputs["v_EDV_UA"] = safe_float(_q_to_v_scalar("EDV_UA", br, bv, "PSV_UA"))
        baseline_outputs["v_PSV_MCA"] = safe_float(_q_to_v_scalar("PSV_MCA", br, bv, "PSV_MCA"))
        baseline_outputs["v_EDV_MCA"] = safe_float(_q_to_v_scalar("EDV_MCA", br, bv, "PSV_MCA"))
        baseline_outputs["v_PSV_AoI"] = safe_float(_q_to_v_scalar("PSV_AoI", br, bv, "PSV_AI"))
        baseline_outputs["v_EDV_AoI"] = safe_float(_q_to_v_scalar("EDV_AoI", br, bv, "PSV_AI"))
        baseline_outputs["v_DV_S_peak"] = safe_float(_q_to_v_scalar("DV_S_peak", br, bv, "DV_S_peak"))
        baseline_outputs["v_DV_D_peak"] = safe_float(_q_to_v_scalar("DV_D_peak", br, bv, "DV_D_peak"))
        baseline_outputs["v_DV_a_wave"] = safe_float(_q_to_v_scalar("DV_a_wave", br, bv, "DV_a_wave"))
        clinical_metrics.setdefault("v_PSV_AoI", float("nan"))
        clinical_metrics.setdefault("v_EDV_AoI", float("nan"))
        clinical_metrics.setdefault("v_PSV_UA", float("nan"))
        clinical_metrics.setdefault("v_EDV_UA", float("nan"))
        clinical_metrics.setdefault("v_PSV_MCA", float("nan"))
        clinical_metrics.setdefault("v_EDV_MCA", float("nan"))

        flow_checks_optimized = {}
        flow_checks_baseline = {}

    print("=" * 70)
    display_pid = patient_id if patient_id is not None else "unknown"
    print(f"Patient {display_pid} optimization analysis (all constraints)")
    print(f"Results dir: {results_dir}")
    print("=" * 70)

    if optimized_params:
        print_parameter_table(baseline_params or nominal_values, optimized_params)
    else:
        print("\nNo optimized parameters found in results.")

    if clinical_metrics:
        print_biomarker_table(
            baseline_outputs,
            optimized_outputs,
            clinical_metrics,
            objective_targets=objective_targets,
            title="Clinical biomarkers (including report-only)",
        )
    else:
        print("\nNo target metrics found in results.")

    patient_ga = safe_float((results.get("patient", {}) or {}).get("GA_weeks"))
    patient_cpr = _patient_cpr_value(clinical_metrics or {})
    if not math.isfinite(patient_cpr):
        patient_cpr = safe_float((results.get("patient", {}) or {}).get("CPR"))
    patient_iugr = _patient_is_iugr(patient_cpr)
    if math.isfinite(patient_ga):
        print(f"\nGestational age: {patient_ga:.1f} weeks")
    else:
        print("\nGestational age: n/a")
    if math.isfinite(patient_cpr):
        status = "possible IUGR / brain-sparing" if patient_iugr else "not suggestive of IUGR"
        print(f"CPR: {patient_cpr:.3f} ({status}; CPR = PI_MCA / PI_UA)")
    else:
        print("CPR: n/a")

    # Prefer CCO computed from the plotted/flow-balance metrics if available
    cco = optimized.get("cco", {})

    # If we computed flow balance metrics above, derive CCO from the valve co_net
    if flow_checks_optimized:
        try:
            aov_co = safe_float(flow_checks_optimized.get("aov", {}).get("co_net"))
            pv_co = safe_float(flow_checks_optimized.get("pv", {}).get("co_net"))
            if not math.isnan(aov_co) or not math.isnan(pv_co):
                derived_cco = {}
                derived_cco["co_lv_ml_min"] = float(aov_co) if not math.isnan(aov_co) else None
                derived_cco["co_rv_ml_min"] = float(pv_co) if not math.isnan(pv_co) else None
                # combined if both present
                if derived_cco["co_lv_ml_min"] is not None and derived_cco["co_rv_ml_min"] is not None:
                    derived_cco["cco_sim_ml_min"] = float(derived_cco["co_lv_ml_min"] + derived_cco["co_rv_ml_min"])
                elif derived_cco["co_lv_ml_min"] is not None:
                    derived_cco["cco_sim_ml_min"] = float(derived_cco["co_lv_ml_min"])
                elif derived_cco["co_rv_ml_min"] is not None:
                    derived_cco["cco_sim_ml_min"] = float(derived_cco["co_rv_ml_min"])
                # Preserve target if present
                derived_cco["cco_target_ml_min"] = safe_float(optimized.get("cco", {}).get("cco_target_ml_min"))
                cco = derived_cco
        except Exception:
            pass

    if cco:
        print_cco_summary(cco)
    else:
        print("\nCCO summary not available in results.")

    coronary = optimized.get("coronary", {})
    if coronary:
        print_coronary_summary(coronary)
    else:
        print("\nCoronary fraction summary not available in results.")

    womersley = optimized.get("womersley", {})
    if womersley:
        print_womersley_summary(womersley)
    else:
        print("\nWomersley data not available in results.")

    if flow_checks_optimized:
        print_flow_balance_table(
            "CCO flow balance checks (optimized vs baseline)",
            flow_checks_baseline,
            flow_checks_optimized,
        )
        print_plotted_cycle_stats(flow_checks_optimized.get("plotted_cycle_stats", {}))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze optimization results for a patient (all constraints)."
    )
    parser.add_argument(
        "--results-dir",
        default="Optimization/results",
        help="Folder containing optimization_results.json and related files.",
    )
    parser.add_argument(
        "--patient-id",
        type=int,
        default=None,
        help="Optional patient study id to report (overrides detection from results file).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Path to log file. Defaults to <results-dir>/analysis_<patient>.log.",
    )
    parser.add_argument(
        "--t-final",
        type=float,
        default=None,
        help="Simulation end time in seconds (default from results, else 20.0).",
    )
    parser.add_argument(
        "--no-ai-psv-edv",
        action="store_true",
        help="Skip computing AI PSV/EDV from waveform.",
    )
    parser.add_argument(
        "--rho-kg-m3",
        type=float,
        default=DEFAULT_BLOOD_DENSITY_KG_M3,
        help="Blood density for AI radius estimate (default: 1060 kg/m3).",
    )
    parser.add_argument(
        "--mu-pa-s",
        type=float,
        default=DEFAULT_BLOOD_VISCOSITY_PA_S,
        help="Blood viscosity for AI radius estimate (default: 0.004 Pa*s).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    results_dir = (project_root / args.results_dir).resolve()
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    # Load results file early to detect patient id and default t_final.
    opt_results = {}
    opt_path = results_dir / "optimization_results.json"
    if opt_path.exists():
        try:
            with open(opt_path, "r", encoding="utf-8") as f:
                opt_results = json.load(f)
        except Exception:
            opt_results = {}

    # Determine t_final (from results or fallback)
    if args.t_final is None:
        t_final = safe_float(opt_results.get("optimization", {}).get("t_final", 20.0))
        if not np.isfinite(t_final) or t_final <= 0:
            t_final = 20.0
    else:
        t_final = float(args.t_final)

    # Determine patient id: CLI override > results file > try parse from dir name
    patient_id = args.patient_id
    if patient_id is None:
        try:
            patient_id = int(opt_results.get("patient", {}).get("study_id")) if opt_results.get("patient") else None
        except Exception:
            patient_id = None
    if patient_id is None:
        # try parse leading digits from folder name
        try:
            name = results_dir.name
            import re

            m = re.match(r"(\d+)", name)
            if m:
                patient_id = int(m.group(1))
        except Exception:
            patient_id = None

    # Compute log path using detected patient id or directory name
    if args.log_file:
        log_path = Path(args.log_file).resolve()
    else:
        pid_part = str(patient_id) if patient_id is not None else results_dir.name
        log_path = results_dir / f"analysis_{pid_part}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as log_file:
        tee_out = Tee(sys.stdout, log_file)
        tee_err = Tee(sys.stderr, log_file)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            run_report(
                results_dir,
                t_final,
                compute_ai_metrics=not args.no_ai_psv_edv,
                rho_kg_m3=args.rho_kg_m3,
                mu_pa_s=args.mu_pa_s,
            )
            print(f"\nLog saved to: {log_path}")

            print("\nGenerating 8 model images...")
            try:
                run_plots(
                    results_dir=results_dir,
                    t_final=t_final,
                    n_cycles_plot=2,
                    output_dir=results_dir,
                    rho_kg_m3=args.rho_kg_m3,
                    mu_pa_s=args.mu_pa_s,
                )
                print("Images generated successfully.")
            except Exception as e:
                print(f"Error generating images: {e}")
                
            print("\nGenerating PDF from images...")
            try:
                pdf_path = build_pdf_for_folder(results_dir, overwrite=True)
                print(f"PDF generated at: {pdf_path}")
            except Exception as e:
                print(f"Error generating PDF: {e}")




# --- Waveform plotting ---

"""Plot comprehensive waveforms with full model visualization.

Generates extensive plots showing heart function, vessel flows/pressures,
and hemodynamic metrics organized by anatomical region.
"""


from SA.model_interface import ModelInterface

class SafeVariableGetter:
    """Safely extract variables from model with fallback handling."""
    
    def __init__(self, model):
        self.model = model
        self.missing_vars = []
    
    def get_variable(self, component: str, variable: str, default=None):
        """Get variable, returning default if not available."""
        try:
            return np.asarray(self.model.getVariable(component, variable))
        except Exception as e:
            self.missing_vars.append((component, variable))
            if default is not None:
                return default
            return None
    
    def get_constant(self, component: str, variable: str, default=None):
        """Get constant, returning default if not available."""
        try:
            return float(self.model.getConstant(component, variable))
        except Exception as e:
            if default is not None:
                return default
            return None

def slice_recent_window(
    time: np.ndarray,
    signal: np.ndarray,
    period: float,
    n_cycles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract last n cardiac cycles from time series."""
    if time.size < 2 or period <= 0:
        return time, signal
    t_start = max(time[-1] - n_cycles * period, time[0])
    mask = time >= t_start
    return time[mask], signal[mask]

def compute_cycle_flow_metrics_tuple(time: np.ndarray, flow: np.ndarray, period: float) -> tuple[float, float]:
    """Compute stroke volume and cardiac output from the positive ejection phase."""
    mask = last_cycle_mask(time, period)
    if mask.sum() < 4:
        return float("nan"), float("nan")

    t_cycle = time[mask]
    q_cycle = flow[mask]
    ejection = q_cycle > 0
    if ejection.sum() < 2:
        return float("nan"), float("nan")

    sv = float(_trapz(q_cycle[ejection], t_cycle[ejection]))
    co = sv / period * 60.0 if period > 0 and np.isfinite(sv) else float("nan")
    return sv, co

def plot_comparison_waveforms(
    ax,
    time: np.ndarray,
    signal: np.ndarray,
    title: str,
    ylabel: str,
    period: float = None,
) -> None:
    """Plot a waveform on given axis with x-axis in cycles."""
    if time.size == 0 or signal.size == 0:
        return

    t_norm = time - time[0]
    
    # Convert time to cycles
    if period is not None and period > 0:
        x_axis = t_norm / period
        x_label = 'Cycle'
    else:
        x_axis = t_norm
        x_label = 'Time (s)'
    
    ax.plot(x_axis, signal, lw=2)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlabel(x_label, fontsize=9)
    ax.grid(alpha=0.3)
    
    # Add vertical lines marking cycle starts (adapt to plotted range)
    if period is not None and period > 0 and x_axis.size > 0:
        n_marks = int(np.ceil(float(x_axis[-1]))) + 1
        for cycle in range(n_marks):
            ax.axvline(x=cycle, color='gray', linestyle='--', linewidth=1, alpha=0.5)

def run_plots(
    results_dir: Path,
    t_final: float,
    n_cycles_plot: int,
    output_dir: Path,
    rho_kg_m3: float,
    mu_pa_s: float,
) -> None:
    """Main plotting workflow: load results, run simulation, generate comprehensive plots."""
    
    # Load optimization results
    with open(results_dir / "optimization_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    optimized_params = results.get("optimized", {}).get("parameters", {})
    if not optimized_params:
        print("ERROR: No optimized parameters found in optimization_results.json")
        return

    print(f"\nLoaded {len(optimized_params)} optimized parameters")
    
    # Setup model interface
    project_root = Path(__file__).resolve().parent.parent
    interface = ModelInterface(
        lib_path=str(project_root),
        model_path=str(project_root / "model_fetal_36" / "Main.cellml"),
        include_dir=str(project_root / "include"),
        lib_dir=str(project_root / "lib"),
    )
    interface.load_model()

    # Run simulation with optimized parameters
    interface.model.resetStatesAndConstants()
    interface.model.t = []
    interface.set_parameters(optimized_params)
    ok = interface.run_simulation(t_final=t_final)
    if not ok:
        print("ERROR: Simulation failed")
        return

    # Get time and basic info
    time = np.asarray(interface.model.t)
    period = float(interface.model.getConstant("Parameters", "T"))
    print(f"Simulation completed: t={time[-1]:.2f}s, period={period:.3f}s")
    
    # Create safe getter for variables
    getter = SafeVariableGetter(interface.model)
    
    print("\n" + "="*80)
    print("EXTRACTING MODEL VARIABLES")
    print("="*80)
    
    # ==================== VENTRICLES ====================
    lv_pressure = getter.get_variable('LV', 'Pi')
    rv_pressure = getter.get_variable('RV', 'Pi')
    lv_volume = getter.get_variable('LV', 'Vcav')
    rv_volume = getter.get_variable('RV', 'Vcav')
    # Use semilunar valve flows for accurate physiological representation
    aov_flow = getter.get_variable('Bif_LVin_AA1out_Coronary_2out', 'Qo1')  # Aortic valve flow
    pv_flow = getter.get_variable('RV', 'Qo')  # Pulmonary valve flow (RV outflow)
    
    # DEBUG: Print flow info
    if aov_flow is not None:
        print(f"DEBUG: AOV flow extracted, size={aov_flow.size}, mean={np.mean(aov_flow):.4f}, max={np.max(aov_flow):.4f}")
    if pv_flow is not None:
        print(f"DEBUG: PV (RV.Qo) flow extracted, size={pv_flow.size}, mean={np.mean(pv_flow):.4f}, max={np.max(pv_flow):.4f}")
    
    # ==================== ATRIA ====================
    la_pressure = getter.get_variable('LA', 'Pi')
    ra_pressure = getter.get_variable('RA', 'Pi')
    la_volume = getter.get_variable('LA', 'Vcav')
    ra_volume = getter.get_variable('RA', 'Vcav')
    la_flow = getter.get_variable('LA', 'Qo')  # Mitral valve flow
    ra_flow = getter.get_variable('RA', 'Qo')  # Tricuspid valve flow
    
    # ==================== MAJOR VESSELS ====================
    ua_flow = getter.get_variable('UA_RC', 'Qo')
    ua_pressure = getter.get_variable('UA_RC', 'Pi')
    
    dv_flow = getter.get_variable('Bif_UVin_DV1out_HE2out', 'Qo1')
    dv_pressure = getter.get_variable('Bif_UVin_DV1out_HE2out', 'Pi')
    
    ai_flow = getter.get_variable('AI_RCL', 'Qo')
    ai_pressure = getter.get_variable('AI_RCL', 'Pi')
    
    # Ductus Arteriosus flow (if available)
    da_flow = getter.get_variable('Bif_PAin_LUNG1out_DA2out', 'Qo2')
    da_pressure = getter.get_variable('Bif_PAin_LUNG1out_DA2out', 'Pi')
    
    # MCA computation (if available)
    try:
        ica_left_flow = getter.get_variable('ICaroAL_RCL', 'Qo')
        ica_right_flow = getter.get_variable('ICaroAR_RCL', 'Qo')
        if ica_left_flow is not None and ica_right_flow is not None:
            mca_flow = 0.75 * (ica_left_flow + ica_right_flow)
            mca_pressure = (getter.get_variable('ICaroAL_RCL', 'Pi') + 
                           getter.get_variable('ICaroAR_RCL', 'Pi')) / 2
        else:
            mca_flow = None
            mca_pressure = None
    except:
        mca_flow = None
        mca_pressure = None
    
    # ==================== PERIPHERAL VESSELS ====================
    # Pulmonary bifurcation branch flows (Qo1 = lung branch, Qo2 = DA branch)
    pa_flow = getter.get_variable('Bif_PAin_LUNG1out_DA2out', 'Qo1')  # Lung branch flow
    pa_pressure = getter.get_variable('Bif_PAin_LUNG1out_DA2out', 'Pi')
    
    # Aorta (ascending) (Qo1 = AA flow to AA_RCL, Qo2 = Coronary flow)
    aorta_flow = getter.get_variable('Bif_LVin_AA1out_Coronary_2out', 'Qo1')  # AA flow (output 1)
    aorta_pressure = getter.get_variable('Bif_LVin_AA1out_Coronary_2out', 'Pi')
    
    print("Variables extracted successfully")
    if getter.missing_vars:
        print(f"Warning: {len(getter.missing_vars)} variables not found:")
        for comp, var in getter.missing_vars[:10]:  # Show first 10
            print(f"  - {comp}.{var}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Prepare time axis: last N cardiac cycles with normalized zero-start time
    # Plot only one cardiac cycle
    n_cycles_detail = 1
    t_end = time[-1]
    t_start = t_end - n_cycles_detail * period
    if t_start < time[0]:
        t_start = time[0]
    detail_mask = (time >= t_start) & (time <= t_end)
    time_detail = time[detail_mask]
    time_detail_norm = time_detail - time_detail[0]  # Normalize to start at 0
    
    # ==================== FIGURE 1: VENTRICLES ====================
    print(f"\nGenerating Figure 1: Ventricles (Pressures, Volumes, Flows - last {n_cycles_detail} cycle(s))...")
    fig1, axes1 = plt.subplots(3, 2, figsize=(14, 11))
    fig1.suptitle(f'Ventricular Function (Last {n_cycles_detail} Cardiac Cycle)', fontsize=14, fontweight='bold')
    
    # LV Pressure
    if lv_pressure is not None and lv_pressure.size > 0:
        plot_comparison_waveforms(axes1[0, 0], time_detail_norm, lv_pressure[detail_mask], 'Left Ventricle Pressure', 'Pressure (mmHg)', period)
    else:
        axes1[0, 0].text(0.5, 0.5, 'LV Pressure not available', ha='center', va='center', transform=axes1[0, 0].transAxes)
    
    # RV Pressure
    if rv_pressure is not None and rv_pressure.size > 0:
        plot_comparison_waveforms(axes1[0, 1], time_detail_norm, rv_pressure[detail_mask], 'Right Ventricle Pressure', 'Pressure (mmHg)', period)
    else:
        axes1[0, 1].text(0.5, 0.5, 'RV Pressure not available', ha='center', va='center', transform=axes1[0, 1].transAxes)
    
    # LV Volume
    if lv_volume is not None and lv_volume.size > 0:
        plot_comparison_waveforms(axes1[1, 0], time_detail_norm, lv_volume[detail_mask], 'Left Ventricle Volume', 'Volume (mL)', period)
    else:
        axes1[1, 0].text(0.5, 0.5, 'LV Volume not available', ha='center', va='center', transform=axes1[1, 0].transAxes)
    
    # RV Volume
    if rv_volume is not None and rv_volume.size > 0:
        plot_comparison_waveforms(axes1[1, 1], time_detail_norm, rv_volume[detail_mask], 'Right Ventricle Volume', 'Volume (mL)', period)
    else:
        axes1[1, 1].text(0.5, 0.5, 'RV Volume not available', ha='center', va='center', transform=axes1[1, 1].transAxes)
    
    # LV Outflow (Aortic valve)
    if aov_flow is not None and aov_flow.size > 0:
        plot_comparison_waveforms(axes1[2, 0], time_detail_norm, aov_flow[detail_mask], 'LV Outflow (Aortic Valve)', 'Flow (mL/s)', period)
    else:
        axes1[2, 0].text(0.5, 0.5, 'AOV Flow not available', ha='center', va='center', transform=axes1[2, 0].transAxes)
    
    # RV Outflow (Pulmonary valve)
    if pv_flow is not None and pv_flow.size > 0:
        plot_comparison_waveforms(axes1[2, 1], time_detail_norm, pv_flow[detail_mask], 'RV Outflow (Pulmonary Valve)', 'Flow (mL/s)', period)
    else:
        axes1[2, 1].text(0.5, 0.5, 'PV Flow not available', ha='center', va='center', transform=axes1[2, 1].transAxes)
    
    for ax in axes1.flat:
        if period and period > 0:
            ax.set_xlim(0, time_detail_norm[-1] / period if time_detail_norm.size > 0 else 4)
        else:
            ax.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig1_path = output_dir / f"01_ventricles_{timestamp}.png"
    fig1.savefig(fig1_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig1_path.name}")
    plt.close(fig1)
    
    # ==================== FIGURE 2: ATRIA ====================
    print(f"Generating Figure 2: Atria (Pressures, Volumes, Flows - last {n_cycles_detail} cycle(s))...")
    fig2, axes2 = plt.subplots(3, 2, figsize=(14, 11))
    fig2.suptitle(f'Atrial Function (Last {n_cycles_detail} Cardiac Cycle)', fontsize=14, fontweight='bold')
    
    # LA Pressure
    if la_pressure is not None and la_pressure.size > 0:
        plot_comparison_waveforms(axes2[0, 0], time_detail_norm, la_pressure[detail_mask], 'Left Atrium Pressure', 'Pressure (mmHg)', period)
    else:
        axes2[0, 0].text(0.5, 0.5, 'LA Pressure not available', ha='center', va='center', transform=axes2[0, 0].transAxes)
    
    # RA Pressure
    if ra_pressure is not None and ra_pressure.size > 0:
        plot_comparison_waveforms(axes2[0, 1], time_detail_norm, ra_pressure[detail_mask], 'Right Atrium Pressure', 'Pressure (mmHg)', period)
    else:
        axes2[0, 1].text(0.5, 0.5, 'RA Pressure not available', ha='center', va='center', transform=axes2[0, 1].transAxes)
    
    # LA Volume
    if la_volume is not None and la_volume.size > 0:
        plot_comparison_waveforms(axes2[1, 0], time_detail_norm, la_volume[detail_mask], 'Left Atrium Volume', 'Volume (mL)', period)
    else:
        axes2[1, 0].text(0.5, 0.5, 'LA Volume not available', ha='center', va='center', transform=axes2[1, 0].transAxes)
    
    # RA Volume
    if ra_volume is not None and ra_volume.size > 0:
        plot_comparison_waveforms(axes2[1, 1], time_detail_norm, ra_volume[detail_mask], 'Right Atrium Volume', 'Volume (mL)', period)
    else:
        axes2[1, 1].text(0.5, 0.5, 'RA Volume not available', ha='center', va='center', transform=axes2[1, 1].transAxes)
    
    # LA Flow (Mitral valve)
    if la_flow is not None and la_flow.size > 0:
        plot_comparison_waveforms(axes2[2, 0], time_detail_norm, la_flow[detail_mask], 'LA Outflow (Mitral Valve)', 'Flow (mL/s)', period)
    else:
        axes2[2, 0].text(0.5, 0.5, 'LA Flow not available', ha='center', va='center', transform=axes2[2, 0].transAxes)
    
    # RA Flow (Tricuspid valve)
    if ra_flow is not None and ra_flow.size > 0:
        plot_comparison_waveforms(axes2[2, 1], time_detail_norm, ra_flow[detail_mask], 'RA Outflow (Tricuspid Valve)', 'Flow (mL/s)', period)
    else:
        axes2[2, 1].text(0.5, 0.5, 'RA Flow not available', ha='center', va='center', transform=axes2[2, 1].transAxes)
    
    for ax in axes2.flat:
        if period and period > 0:
            ax.set_xlim(0, time_detail_norm[-1] / period if time_detail_norm.size > 0 else 4)
        else:
            ax.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig2_path = output_dir / f"02_atria_{timestamp}.png"
    fig2.savefig(fig2_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig2_path.name}")
    plt.close(fig2)
    
    # ==================== FIGURE 3: PLACENTAL & CEREBRAL CIRCULATION ====================
    print(f"Generating Figure 3: Placental & Cerebral Circulation - last {n_cycles_detail} cycle(s)...")
    fig3, axes3 = plt.subplots(3, 2, figsize=(14, 11))
    fig3.suptitle(f'Placental & Cerebral Circulation (Last {n_cycles_detail} Cardiac Cycle)', fontsize=14, fontweight='bold')
    
    # UA Flow
    if ua_flow is not None and ua_flow.size > 0:
        plot_comparison_waveforms(axes3[0, 0], time_detail_norm, ua_flow[detail_mask], 'Umbilical Artery Flow', 'Flow (mL/s)', period)
    else:
        axes3[0, 0].text(0.5, 0.5, 'UA Flow not available', ha='center', va='center', transform=axes3[0, 0].transAxes)
    
    # UA Pressure
    if ua_pressure is not None and ua_pressure.size > 0:
        plot_comparison_waveforms(axes3[0, 1], time_detail_norm, ua_pressure[detail_mask], 'Umbilical Artery Pressure', 'Pressure (mmHg)', period)
    else:
        axes3[0, 1].text(0.5, 0.5, 'UA Pressure not available', ha='center', va='center', transform=axes3[0, 1].transAxes)
    
    # DV Flow
    if dv_flow is not None and dv_flow.size > 0:
        plot_comparison_waveforms(axes3[1, 0], time_detail_norm, dv_flow[detail_mask], 'Ductus Venosus Flow', 'Flow (mL/s)', period)
    else:
        axes3[1, 0].text(0.5, 0.5, 'DV Flow not available', ha='center', va='center', transform=axes3[1, 0].transAxes)
    
    # DV Pressure
    if dv_pressure is not None and dv_pressure.size > 0:
        plot_comparison_waveforms(axes3[1, 1], time_detail_norm, dv_pressure[detail_mask], 'Ductus Venosus Pressure', 'Pressure (mmHg)', period)
    else:
        axes3[1, 1].text(0.5, 0.5, 'DV Pressure not available', ha='center', va='center', transform=axes3[1, 1].transAxes)
    
    # MCA Flow
    if mca_flow is not None and mca_flow.size > 0:
        plot_comparison_waveforms(axes3[2, 0], time_detail_norm, mca_flow[detail_mask], 'Middle Cerebral Artery Flow', 'Flow (mL/s)', period)
    else:
        axes3[2, 0].text(0.5, 0.5, 'MCA Flow not available', ha='center', va='center', transform=axes3[2, 0].transAxes)
    
    # MCA Pressure
    if mca_pressure is not None and mca_pressure.size > 0:
        plot_comparison_waveforms(axes3[2, 1], time_detail_norm, mca_pressure[detail_mask], 'Middle Cerebral Artery Pressure', 'Pressure (mmHg)', period)
    else:
        axes3[2, 1].text(0.5, 0.5, 'MCA Pressure not available', ha='center', va='center', transform=axes3[2, 1].transAxes)
    
    for ax in axes3.flat:
        if period and period > 0:
            ax.set_xlim(0, time_detail_norm[-1] / period if time_detail_norm.size > 0 else 4)
        else:
            ax.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig3_path = output_dir / f"03_placental_cerebral_{timestamp}.png"
    fig3.savefig(fig3_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig3_path.name}")
    plt.close(fig3)
    
    # ==================== FIGURE 4: AORTIC ARCH & DUCTUS ARTERIOSUS ====================
    print(f"Generating Figure 4: Aortic Arch & Ductus Arteriosus - last {n_cycles_detail} cycle(s)...")
    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 8))
    fig4.suptitle(f'Aortic Arch & Ductus Arteriosus (Last {n_cycles_detail} Cardiac Cycle)', fontsize=14, fontweight='bold')
    
    # AI Flow
    if ai_flow is not None and ai_flow.size > 0:
        plot_comparison_waveforms(axes4[0, 0], time_detail_norm, ai_flow[detail_mask], 'Aortic Isthmus Flow', 'Flow (mL/s)', period)
    else:
        axes4[0, 0].text(0.5, 0.5, 'AI Flow not available', ha='center', va='center', transform=axes4[0, 0].transAxes)
    
    # AI Pressure
    if ai_pressure is not None and ai_pressure.size > 0:
        plot_comparison_waveforms(axes4[0, 1], time_detail_norm, ai_pressure[detail_mask], 'Aortic Isthmus Pressure', 'Pressure (mmHg)', period)
    else:
        axes4[0, 1].text(0.5, 0.5, 'AI Pressure not available', ha='center', va='center', transform=axes4[0, 1].transAxes)
    
    # DA Flow
    if da_flow is not None and da_flow.size > 0:
        plot_comparison_waveforms(axes4[1, 0], time_detail_norm, da_flow[detail_mask], 'Ductus Arteriosus Flow', 'Flow (mL/s)', period)
    else:
        axes4[1, 0].text(0.5, 0.5, 'DA Flow not available', ha='center', va='center', transform=axes4[1, 0].transAxes)
    
    # DA Pressure
    if da_pressure is not None and da_pressure.size > 0:
        plot_comparison_waveforms(axes4[1, 1], time_detail_norm, da_pressure[detail_mask], 'Ductus Arteriosus Pressure', 'Pressure (mmHg)', period)
    else:
        axes4[1, 1].text(0.5, 0.5, 'DA Pressure not available', ha='center', va='center', transform=axes4[1, 1].transAxes)
    
    for ax in axes4.flat:
        if period and period > 0:
            ax.set_xlim(0, time_detail_norm[-1] / period if time_detail_norm.size > 0 else 4)
        else:
            ax.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig4_path = output_dir / f"04_aortic_arch_da_{timestamp}.png"
    fig4.savefig(fig4_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig4_path.name}")
    plt.close(fig4)
    
    # ==================== FIGURE 5: PULMONARY & SYSTEMIC FLOWS ====================
    print(f"Generating Figure 5: Pulmonary & Systemic Circulation - last {n_cycles_detail} cycle(s)...")
    fig5, axes5 = plt.subplots(2, 2, figsize=(14, 8))
    fig5.suptitle(f'Pulmonary & Systemic Circulation (Last {n_cycles_detail} Cardiac Cycle)', fontsize=14, fontweight='bold')
    
    # PA branch flow (downstream of pulmonary valve)
    if pa_flow is not None and pa_flow.size > 0:
        plot_comparison_waveforms(axes5[0, 0], time_detail_norm, pa_flow[detail_mask], 'Pulmonary Artery Branch Flow', 'Flow (mL/s)', period)
    else:
        axes5[0, 0].text(0.5, 0.5, 'PA Flow not available', ha='center', va='center', transform=axes5[0, 0].transAxes)
    
    # PA Pressure
    if pa_pressure is not None and pa_pressure.size > 0:
        plot_comparison_waveforms(axes5[0, 1], time_detail_norm, pa_pressure[detail_mask], 'Pulmonary Artery Pressure', 'Pressure (mmHg)', period)
    else:
        axes5[0, 1].text(0.5, 0.5, 'PA Pressure not available', ha='center', va='center', transform=axes5[0, 1].transAxes)
    
    # Aorta Flow (same as aov_flow via Qo1)
    if aov_flow is not None and aov_flow.size > 0:
        plot_comparison_waveforms(axes5[1, 0], time_detail_norm, aov_flow[detail_mask], 'Ascending Aorta Flow', 'Flow (mL/s)', period)
    else:
        axes5[1, 0].text(0.5, 0.5, 'Aorta Flow not available', ha='center', va='center', transform=axes5[1, 0].transAxes)
    
    # Aorta Pressure
    if aorta_pressure is not None and aorta_pressure.size > 0:
        plot_comparison_waveforms(axes5[1, 1], time_detail_norm, aorta_pressure[detail_mask], 'Ascending Aorta Pressure', 'Pressure (mmHg)', period)
    else:
        axes5[1, 1].text(0.5, 0.5, 'Aorta Pressure not available', ha='center', va='center', transform=axes5[1, 1].transAxes)
    
    for ax in axes5.flat:
        if period and period > 0:
            ax.set_xlim(0, time_detail_norm[-1] / period if time_detail_norm.size > 0 else 4)
        else:
            ax.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig5_path = output_dir / f"05_pulmonary_systemic_{timestamp}.png"
    fig5.savefig(fig5_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig5_path.name}")
    plt.close(fig5)
    
    # ==================== FIGURE 6: FLOW WAVEFORMS (Last 4 cycles) ====================
    print(f"Generating Figure 6: Flow Waveforms (Last {n_cycles_detail} cycle(s))...")
    fig6, axes6 = plt.subplots(2, 2, figsize=(14, 8))
    fig6.suptitle(f'Flow Waveforms - Major Vessels (Last {n_cycles_detail} Cardiac Cycle)', fontsize=14, fontweight='bold')
    
    # UA Flow
    if ua_flow is not None and ua_flow.size > 0:
        plot_comparison_waveforms(axes6[0, 0], time_detail_norm, ua_flow[detail_mask], 'Umbilical Artery Flow', 'Flow (mL/s)', period)
    else:
        axes6[0, 0].text(0.5, 0.5, 'UA Flow not available', ha='center', va='center', transform=axes6[0, 0].transAxes)
    
    # DV Flow
    if dv_flow is not None and dv_flow.size > 0:
        plot_comparison_waveforms(axes6[0, 1], time_detail_norm, dv_flow[detail_mask], 'Ductus Venosus Flow', 'Flow (mL/s)', period)
    else:
        axes6[0, 1].text(0.5, 0.5, 'DV Flow not available', ha='center', va='center', transform=axes6[0, 1].transAxes)
    
    # MCA Flow
    if mca_flow is not None and mca_flow.size > 0:
        plot_comparison_waveforms(axes6[1, 0], time_detail_norm, mca_flow[detail_mask], 'Middle Cerebral Artery Flow', 'Flow (mL/s)', period)
    else:
        axes6[1, 0].text(0.5, 0.5, 'MCA Flow not available', ha='center', va='center', transform=axes6[1, 0].transAxes)
    
    # AI Flow
    if ai_flow is not None and ai_flow.size > 0:
        plot_comparison_waveforms(axes6[1, 1], time_detail_norm, ai_flow[detail_mask], 'Aortic Isthmus Flow', 'Flow (mL/s)', period)
    else:
        axes6[1, 1].text(0.5, 0.5, 'AI Flow not available', ha='center', va='center', transform=axes6[1, 1].transAxes)
    
    for ax in axes6.flat:
        if period and period > 0:
            ax.set_xlim(0, time_detail_norm[-1] / period if time_detail_norm.size > 0 else 4)
        else:
            ax.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig6_path = output_dir / f"06_flow_waveforms_{timestamp}.png"
    fig6.savefig(fig6_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig6_path.name}")
    plt.close(fig6)
    
    # ==================== FIGURE 7: FLOW COMPARISON (Last 4 cycles) ====================
    print(f"Generating Figure 7: Major Flow Comparison (Last {n_cycles_detail} cycle(s))...")
    fig7, ax7 = plt.subplots(figsize=(14, 6))
    
    flows_to_plot = []
    
    # Convert time to cycles for x-axis
    if period and period > 0:
        time_cycles = time_detail_norm / period
        x_label = 'Cycle'
    else:
        time_cycles = time_detail_norm
        x_label = 'Time (s)'
    
    # Use correct flow variable names
    if aov_flow is not None and aov_flow.size > 0:
        flows_to_plot.append(('LV outflow (AOV)', time_cycles, aov_flow[detail_mask], 'blue'))
    if pv_flow is not None and pv_flow.size > 0:
        flows_to_plot.append(('RV outflow (PV)', time_cycles, pv_flow[detail_mask], 'red'))
    if ua_flow is not None and ua_flow.size > 0:
        flows_to_plot.append(('UA flow', time_cycles, ua_flow[detail_mask], 'green'))
    if dv_flow is not None and dv_flow.size > 0:
        flows_to_plot.append(('DV flow', time_cycles, dv_flow[detail_mask], 'orange'))
    if ai_flow is not None and ai_flow.size > 0:
        flows_to_plot.append(('AI flow', time_cycles, ai_flow[detail_mask], 'purple'))
    
    for label, t, flow, color in flows_to_plot:
        ax7.plot(t, flow, label=label, linewidth=2, color=color, alpha=0.8)
    
    ax7.set_xlabel(x_label, fontsize=11)
    ax7.set_ylabel('Flow (mL/s)', fontsize=11)
    ax7.set_title(f'Major Vessel Flows - Last {n_cycles_detail} Cardiac Cycle', fontsize=13, fontweight='bold')
    ax7.legend(loc='best', fontsize=10)
    ax7.grid(alpha=0.3)
    
    # Set x-axis limits in cycles and add cycle markers
    if period and period > 0 and time_detail_norm.size > 0:
        max_cycle = float(time_detail_norm[-1]) / period
        ax7.set_xlim(0, max_cycle)
        n_marks = int(np.ceil(max_cycle)) + 1
        for cycle in range(n_marks):
            ax7.axvline(x=cycle, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    else:
        ax7.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig7_path = output_dir / f"07_flow_comparison_{timestamp}.png"
    fig7.savefig(fig7_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig7_path.name}")
    plt.close(fig7)
    
    # ==================== FIGURE 8: PRESSURE COMPARISON (Last 4 cycles) ====================
    print(f"Generating Figure 8: Major Pressure Comparison (Last {n_cycles_detail} cycle(s))...")
    fig8, ax8 = plt.subplots(figsize=(14, 6))
    
    pressures_to_plot = []
    
    # Convert time to cycles for x-axis
    if period and period > 0:
        time_cycles = time_detail_norm / period
        x_label = 'Cycle'
    else:
        time_cycles = time_detail_norm
        x_label = 'Time (s)'
    
    if lv_pressure is not None and lv_pressure.size > 0:
        pressures_to_plot.append(('LV pressure', time_cycles, lv_pressure[detail_mask], 'blue'))
    if rv_pressure is not None and rv_pressure.size > 0:
        pressures_to_plot.append(('RV pressure', time_cycles, rv_pressure[detail_mask], 'red'))
    if ua_pressure is not None and ua_pressure.size > 0:
        pressures_to_plot.append(('UA pressure', time_cycles, ua_pressure[detail_mask], 'green'))
    if ai_pressure is not None and ai_pressure.size > 0:
        pressures_to_plot.append(('AI pressure', time_cycles, ai_pressure[detail_mask], 'purple'))
    if aorta_pressure is not None and aorta_pressure.size > 0:
        pressures_to_plot.append(('Aorta pressure', time_cycles, aorta_pressure[detail_mask], 'gray'))
    
    for label, t, pressure, color in pressures_to_plot:
        ax8.plot(t, pressure, label=label, linewidth=2, color=color, alpha=0.8)
    
    ax8.set_xlabel(x_label, fontsize=11)
    ax8.set_ylabel('Pressure (mmHg)', fontsize=11)
    ax8.set_title(f'Major Vessel Pressures - Last {n_cycles_detail} Cardiac Cycle', fontsize=13, fontweight='bold')
    ax8.legend(loc='best', fontsize=10)
    ax8.grid(alpha=0.3)
    
    # Set x-axis limits in cycles and add cycle markers
    if period and period > 0 and time_detail_norm.size > 0:
        max_cycle = float(time_detail_norm[-1]) / period
        ax8.set_xlim(0, max_cycle)
        n_marks = int(np.ceil(max_cycle)) + 1
        for cycle in range(n_marks):
            ax8.axvline(x=cycle, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    else:
        ax8.set_xlim(time_detail_norm[0], time_detail_norm[-1] if time_detail_norm.size > 0 else 1)
    
    plt.tight_layout()
    fig8_path = output_dir / f"08_pressure_comparison_{timestamp}.png"
    fig8.savefig(fig8_path, dpi=150, bbox_inches='tight')
    print(f"  → {fig8_path.name}")
    plt.close(fig8)
    
    # ==================== PRINT SUMMARY ====================
    print("\n" + "="*80)
    print("SIMULATION SUMMARY")
    print("="*80)
    
    # Compute CCO metrics from semilunar valve flows (already extracted)
    if aov_flow is not None and aov_flow.size > 0 and pv_flow is not None and pv_flow.size > 0:
        # DEBUG: Check last cycle
        mask = last_cycle_mask(time, period)
        print(f"DEBUG: Total time points: {time.size}, Last cycle points: {mask.sum()}, Period: {period:.4f}s")
        if mask.sum() > 0:
            print(f"DEBUG: Last cycle time range: {time[mask][0]:.4f}s to {time[mask][-1]:.4f}s")
        
        sv_lv, co_lv = compute_cycle_flow_metrics_tuple(time, aov_flow, period)
        sv_rv, co_rv = compute_cycle_flow_metrics_tuple(time, pv_flow, period)
        hr = 60.0 / period
        cco = co_lv + co_rv
        
        print(f"LV Stroke Volume: {sv_lv:.2f} mL")
        print(f"RV Stroke Volume: {sv_rv:.2f} mL")
        print(f"Heart Rate: {hr:.1f} bpm")
        print(f"LV Cardiac Output: {co_lv:.1f} mL/min")
        print(f"RV Cardiac Output: {co_rv:.1f} mL/min")
        print(f"Combined Cardiac Output (CCO): {cco:.1f} mL/min")
        if np.isfinite(sv_lv) and sv_lv > 0 and np.isfinite(sv_rv) and sv_rv > 0:
            print(f"Ventricular Balance (RV SV/LV SV): {sv_rv/sv_lv:.3f}")
    else:
        print("ERROR: Cannot compute cardiac output - semilunar valve flows not available")
    
    print(f"\n✓ All plots saved to: {output_dir}")
    print(f"  Total figures generated: 8")
    print("\nFigure summary:")
    print("  01_ventricles_*.png - Ventricular pressures, volumes, flows")
    print("  02_atria_*.png - Atrial pressures, volumes, flows")
    print("  03_placental_cerebral_*.png - UA, DV, MCA flows and pressures")
    print("  04_aortic_arch_da_*.png - AI and DA flows and pressures")
    print("  05_pulmonary_systemic_*.png - PA and aorta flows and pressures")
    print("  06_flow_waveforms_*.png - Flow waveforms")
    print("  07_flow_comparison_*.png - All major flows overlaid")
    print("  08_pressure_comparison_*.png - All major pressures overlaid")

# --- Merged from make_results_pdf.py ---

"""Convert numbered result images in a folder into a single PDF.

The script looks for image files with a leading numeric prefix such as
``01_ventricles.png`` through ``08_pressure_comparison.png``, orders them by
that prefix, and writes a PDF in the same folder.
"""


import argparse

import re

from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def _sort_key(path: Path) -> tuple[int, str]:
    match = re.match(r"^(\d+)[_\- ]", path.stem)
    order = int(match.group(1)) if match else 10**9
    return order, path.name.lower()

def collect_images(folder: Path) -> list[Path]:
    images = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(images, key=_sort_key)

def images_to_pdf(image_paths: list[Path], output_path: Path) -> None:
    if not image_paths:
        raise ValueError("No image files found to convert")

    converted_images: list[Image.Image] = []
    try:
        for image_path in image_paths:
            image = Image.open(image_path)
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            elif image.mode == "L":
                image = image.convert("RGB")
            converted_images.append(image)

        first_image, *rest_images = converted_images
        first_image.save(
            output_path,
            "PDF",
            save_all=True,
            append_images=rest_images,
            resolution=300.0,
        )
    finally:
        for image in converted_images:
            try:
                image.close()
            except Exception:
                pass

def build_pdf_for_folder(folder: Path, overwrite: bool = True) -> Path:
    images = collect_images(folder)
    if not images:
        raise FileNotFoundError(f"No supported image files found in {folder}")

    output_path = folder / f"{folder.name}.pdf"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"PDF already exists: {output_path}")

    images_to_pdf(images, output_path)
    return output_path

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
