#!/usr/bin/env python3
"""
Compare radius and peak velocity: Read_results_Jan.ipynb vs production.

For each vessel (MCA, UA, AoI) the script reports:
  1. Radius from notebook and production methodologies
  2. Peak velocity from notebook and production methodologies
  3. Absolute and relative differences (production − notebook)

Method A (Read_results_Jan.ipynb):
  - GA-based empirical radius polynomials
  - Velocity: V = Q / (0.5 · π · r²)  [static parabolic, k = 0.5]
  - MCA: Q scaled by 0.75 × 0.74312 (ICA → MCA adjustment)

Method B (compute_radius.py + flow_to_velocity.py):
  - Poiseuille inversion from model lumped resistance
  - Vessel-specific profile factor (UA static_parabolic, MCA/AoI dynamic_womersley)
  - UA: Q halved for single-artery clinical Doppler

Run:
    python Optimization/test_radius_velocity_methodology_impact.py
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Optimization.blood_viscosity import (
    resolve_aorta_blood_viscosity_pa_s,
    resolve_mca_blood_viscosity_pa_s,
    resolve_ua_blood_viscosity_pa_s,
)
from Optimization.flow_to_velocity import (
    VesselConfig,
    convert_flow_to_velocity,
    resolve_kinematic_viscosity_cm2_s,
)

MODEL_PARAMETERS_PATH = _PROJECT_ROOT / "model_fetal_36" / "Parameters.cellml"
AOI_IMPLICIT_LENGTH_CM = 0.164985
VESSELS = ("MCA", "UA", "AoI")

_FALLBACK_MODEL_CONSTANTS = {
    "Rua": 1.5274,
    "R_L_ICA": 0.6324,
    "R_R_ICA": 0.6324,
    "Risthm": 0.00782,
}

GA_MIN_WEEKS = 22
GA_MAX_WEEKS = 40
GA_STEP_WEEKS = 1

PLACEHOLDER_Q_PEAK_CM3_S = 5.0
PLACEHOLDER_HR_BPM = 140.0

NOTEBOOK_MCA_FLOW_SCALE = 0.75 * 0.74312
PRODUCTION_UA_FLOW_SCALE = 0.5


@dataclass(frozen=True)
class VesselSpec:
    name: str
    notebook_radius_cm: Callable[[float], float]
    production_radius_cm: Callable[[float], float]
    notebook_methodology: str
    production_methodology: str
    notebook_flow_scale: float
    production_flow_scale: float
    viscosity_vessel_key: str


def abs_diff(new: float, ref: float) -> float:
    if not (np.isfinite(new) and np.isfinite(ref)):
        return float("nan")
    return float(new - ref)


def rel_diff_pct(new: float, ref: float) -> float:
    """Percent change of new relative to ref: 100 × (new − ref) / ref."""
    if not (np.isfinite(new) and np.isfinite(ref)) or abs(ref) < 1e-15:
        return float("nan")
    return float(100.0 * (new - ref) / ref)


# ---------------------------------------------------------------------------
# Notebook radii (Read_results_Jan.ipynb)
# ---------------------------------------------------------------------------

def notebook_radius_mca_cm(ga_weeks: float) -> float:
    return float(0.05 * (0.5863 + 0.07719 * ga_weeks))


def notebook_radius_ua_cm(ga_weeks: float) -> float:
    return float(0.05 * (-0.0045 * ga_weeks**2 + 0.363 * ga_weeks - 3.6897))


def notebook_radius_aoi_cm(ga_weeks: float) -> float:
    return float((-1.39 + 0.189 * ga_weeks) / 20.0)


# ---------------------------------------------------------------------------
# Production radii (compute_radius.py logic, no libcellml)
# ---------------------------------------------------------------------------

def _parse_model_constants(path: Path) -> dict[str, float]:
    wanted = set(_FALLBACK_MODEL_CONSTANTS)
    values: dict[str, float] = {}
    if not path.exists():
        return dict(_FALLBACK_MODEL_CONSTANTS)

    import re

    pattern = re.compile(
        r'<variable[^>]*initial_value="([^"]+)"[^>]*name="([^"]+)"',
        re.IGNORECASE,
    )
    for match in pattern.finditer(path.read_text(encoding="utf-8")):
        name = match.group(2)
        if name in wanted:
            values[name] = float(match.group(1))
    for name, fallback in _FALLBACK_MODEL_CONSTANTS.items():
        values.setdefault(name, fallback)
    return values


def _resolve_ua_length_cm(ga_weeks: float) -> float:
    return 40.0 if ga_weeks < 32.0 else 50.0


def _resolve_mca_length_cm(ga_weeks: float) -> float:
    return 1.1 if ga_weeks < 32.0 else 1.5


def _radius_from_resistance_cm(
    length_cm: float,
    resistance_model: float,
    viscosity_pa_s: float,
    vessel_count_factor: float,
) -> float:
    mu_poise = viscosity_pa_s * 10.0
    resistance_cgs = resistance_model * 1333.2
    if resistance_cgs <= 0 or length_cm <= 0 or viscosity_pa_s <= 0:
        return float("nan")
    return float(
        ((vessel_count_factor * mu_poise * length_cm) / (math.pi * resistance_cgs)) ** 0.25
    )


def build_production_radius_fns(
    constants: dict[str, float],
) -> dict[str, Callable[[float], float]]:
    rua = constants["Rua"]
    r_mca_mean = 0.5 * (constants["R_L_ICA"] + constants["R_R_ICA"])
    risthm = constants["Risthm"]

    def mca(ga: float) -> float:
        return _radius_from_resistance_cm(
            _resolve_mca_length_cm(ga),
            r_mca_mean,
            resolve_mca_blood_viscosity_pa_s(ga, is_iugr=False),
            8.0,
        )

    def ua(ga: float) -> float:
        return _radius_from_resistance_cm(
            _resolve_ua_length_cm(ga),
            rua,
            resolve_ua_blood_viscosity_pa_s(ga, is_iugr=False),
            4.0,
        )

    def aoi(ga: float) -> float:
        return _radius_from_resistance_cm(
            AOI_IMPLICIT_LENGTH_CM,
            risthm,
            resolve_aorta_blood_viscosity_pa_s(ga, is_iugr=False),
            8.0,
        )

    return {"MCA": mca, "UA": ua, "AoI": aoi}


# ---------------------------------------------------------------------------
# Velocity helpers
# ---------------------------------------------------------------------------

def notebook_velocity_cm_s(
    q_peak_cm3_s: float,
    radius_cm: float,
    flow_scale: float,
) -> float:
    if radius_cm <= 0 or q_peak_cm3_s <= 0:
        return float("nan")
    q_eff = q_peak_cm3_s * flow_scale
    area_cm2 = math.pi * radius_cm**2
    return float(q_eff / (0.5 * area_cm2))


def production_velocity_cm_s(
    q_peak_cm3_s: float,
    diameter_cm: float,
    methodology: str,
    ga_weeks: float,
    vessel_key: str,
    flow_scale: float,
) -> float:
    if diameter_cm <= 0 or q_peak_cm3_s <= 0:
        return float("nan")
    q_eff = q_peak_cm3_s * flow_scale
    nu = resolve_kinematic_viscosity_cm2_s(ga_weeks, vessel_key, is_iugr=False)
    vessel = VesselConfig(name=vessel_key, diameter_cm=diameter_cm, methodology=methodology)
    return float(
        convert_flow_to_velocity(
            np.asarray([q_eff], dtype=float),
            vessel,
            hr_bpm=PLACEHOLDER_HR_BPM if methodology == "dynamic_womersley" else None,
            kinematic_viscosity_cm2_s=nu,
        )[0]
    )


def build_vessel_specs(
    production_radius_fns: dict[str, Callable[[float], float]],
) -> list[VesselSpec]:
    return [
        VesselSpec(
            name="MCA",
            notebook_radius_cm=notebook_radius_mca_cm,
            production_radius_cm=production_radius_fns["MCA"],
            notebook_methodology="static_parabolic",
            production_methodology="dynamic_womersley",
            notebook_flow_scale=NOTEBOOK_MCA_FLOW_SCALE,
            production_flow_scale=1.0,
            viscosity_vessel_key="mca",
        ),
        VesselSpec(
            name="UA",
            notebook_radius_cm=notebook_radius_ua_cm,
            production_radius_cm=production_radius_fns["UA"],
            notebook_methodology="static_parabolic",
            production_methodology="static_parabolic",
            notebook_flow_scale=1.0,
            production_flow_scale=PRODUCTION_UA_FLOW_SCALE,
            viscosity_vessel_key="ua",
        ),
        VesselSpec(
            name="AoI",
            notebook_radius_cm=notebook_radius_aoi_cm,
            production_radius_cm=production_radius_fns["AoI"],
            notebook_methodology="static_parabolic",
            production_methodology="dynamic_womersley",
            notebook_flow_scale=1.0,
            production_flow_scale=1.0,
            viscosity_vessel_key="aoi",
        ),
    ]


def run_sweep(production_radius_fns: dict[str, Callable[[float], float]]) -> pd.DataFrame:
    rows: list[dict] = []
    ga_values = np.arange(GA_MIN_WEEKS, GA_MAX_WEEKS + GA_STEP_WEEKS, GA_STEP_WEEKS)

    for vessel in build_vessel_specs(production_radius_fns):
        for ga in ga_values:
            ga_f = float(ga)

            r_notebook = float(vessel.notebook_radius_cm(ga_f))
            r_production = float(vessel.production_radius_cm(ga_f))

            v_notebook = notebook_velocity_cm_s(
                PLACEHOLDER_Q_PEAK_CM3_S,
                r_notebook,
                vessel.notebook_flow_scale,
            )
            v_production = production_velocity_cm_s(
                PLACEHOLDER_Q_PEAK_CM3_S,
                2.0 * r_production,
                vessel.production_methodology,
                ga_f,
                vessel.viscosity_vessel_key,
                vessel.production_flow_scale,
            )

            rows.append(
                {
                    "vessel": vessel.name,
                    "GA_weeks": ga_f,
                    # --- radius ---
                    "radius_notebook_cm": r_notebook,
                    "radius_production_cm": r_production,
                    "radius_abs_diff_cm": abs_diff(r_production, r_notebook),
                    "radius_rel_diff_pct": rel_diff_pct(r_production, r_notebook),
                    # --- velocity ---
                    "velocity_notebook_cm_s": v_notebook,
                    "velocity_production_cm_s": v_production,
                    "velocity_abs_diff_cm_s": abs_diff(v_production, v_notebook),
                    "velocity_rel_diff_pct": rel_diff_pct(v_production, v_notebook),
                    # --- metadata ---
                    "Q_peak_cm3_s": PLACEHOLDER_Q_PEAK_CM3_S,
                    "HR_bpm": PLACEHOLDER_HR_BPM,
                    "notebook_flow_scale": vessel.notebook_flow_scale,
                    "production_flow_scale": vessel.production_flow_scale,
                    "notebook_methodology": vessel.notebook_methodology,
                    "production_methodology": vessel.production_methodology,
                }
            )

    return pd.DataFrame(rows)


def plot_vessel(df: pd.DataFrame, vessel: str, output_png: Path) -> None:
    sub = df[df["vessel"] == vessel].sort_values("GA_weeks")
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    ax_r = axes[0]
    ax_r.plot(sub["GA_weeks"], sub["radius_notebook_cm"], "o-", label="Notebook", markersize=4)
    ax_r.plot(sub["GA_weeks"], sub["radius_production_cm"], "s--", label="Production", markersize=4)
    ax_r.set_ylabel("Radius (cm)")
    ax_r.set_title(f"{vessel} — radius")
    ax_r.legend(loc="best")
    ax_r.grid(alpha=0.3)

    ax_v = axes[1]
    ax_v.plot(sub["GA_weeks"], sub["velocity_notebook_cm_s"], "o-", label="Notebook", markersize=4)
    ax_v.plot(sub["GA_weeks"], sub["velocity_production_cm_s"], "s--", label="Production", markersize=4)
    ax_v.set_ylabel("Peak velocity (cm/s)")
    ax_v.set_title(
        f"{vessel} — velocity (Q={PLACEHOLDER_Q_PEAK_CM3_S} cm³/s, HR={PLACEHOLDER_HR_BPM:.0f} bpm)"
    )
    ax_v.legend(loc="best")
    ax_v.grid(alpha=0.3)

    ax_d = axes[2]
    ax_d.plot(sub["GA_weeks"], sub["radius_rel_diff_pct"], "o-", label="Radius Δ%", markersize=4)
    ax_d.plot(sub["GA_weeks"], sub["velocity_rel_diff_pct"], "s--", label="Velocity Δ%", markersize=4)
    ax_d.axhline(0.0, color="k", linewidth=0.8)
    ax_d.set_xlabel("Gestational age (weeks)")
    ax_d.set_ylabel("Relative diff. (%)")
    ax_d.set_title(f"{vessel} — production vs notebook (relative)")
    ax_d.legend(loc="best")
    ax_d.grid(alpha=0.3)

    fig.suptitle(f"{vessel}: notebook vs production methodology", fontsize=11)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def print_vessel_report(df: pd.DataFrame, vessel: str) -> None:
    sub = df[df["vessel"] == vessel].sort_values("GA_weeks")
    print(f"\n{'=' * 72}")
    print(f"  {vessel}")
    print(f"{'=' * 72}")
    print(
        f"  {'GA':>4}  "
        f"{'R_nb':>8}  {'R_prod':>8}  {'ΔR':>8}  {'ΔR%':>7}  "
        f"{'V_nb':>8}  {'V_prod':>8}  {'ΔV':>8}  {'ΔV%':>7}"
    )
    print(f"  {'-' * 68}")
    for _, row in sub.iterrows():
        print(
            f"  {row['GA_weeks']:4.0f}  "
            f"{row['radius_notebook_cm']:8.4f}  "
            f"{row['radius_production_cm']:8.4f}  "
            f"{row['radius_abs_diff_cm']:+8.4f}  "
            f"{row['radius_rel_diff_pct']:+7.1f}  "
            f"{row['velocity_notebook_cm_s']:8.2f}  "
            f"{row['velocity_production_cm_s']:8.2f}  "
            f"{row['velocity_abs_diff_cm_s']:+8.2f}  "
            f"{row['velocity_rel_diff_pct']:+7.1f}"
        )

    print(f"\n  {vessel} summary ({GA_MIN_WEEKS}–{GA_MAX_WEEKS} wk):")
    print(
        f"    Radius  |Δ| max = {sub['radius_abs_diff_cm'].abs().max():.4f} cm, "
        f"|Δ%| max = {sub['radius_rel_diff_pct'].abs().max():.2f} %"
    )
    print(
        f"    Velocity |Δ| max = {sub['velocity_abs_diff_cm_s'].abs().max():.2f} cm/s, "
        f"|Δ%| max = {sub['velocity_rel_diff_pct'].abs().max():.2f} %"
    )


def main() -> None:
    output_dir = _SCRIPT_DIR / "outputs"
    csv_path = output_dir / "radius_velocity_methodology_impact.csv"

    constants = _parse_model_constants(MODEL_PARAMETERS_PATH)
    print(f"Model constants from {MODEL_PARAMETERS_PATH.name}:")
    for name in sorted(constants):
        print(f"  {name} = {constants[name]:.6g}")

    df = run_sweep(build_production_radius_fns(constants))

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path} ({len(df)} rows)")

    for vessel in VESSELS:
        plot_path = output_dir / f"radius_velocity_{vessel.lower()}_comparison.png"
        plot_vessel(df, vessel, plot_path)
        print(f"Wrote {plot_path}")
        print_vessel_report(df, vessel)

    print()


if __name__ == "__main__":
    main()
