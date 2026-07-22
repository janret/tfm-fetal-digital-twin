#!/usr/bin/env python3
"""
Standalone impact analysis: legacy step-wise vs continuous Welch/Wijngaard viscosity.

Does not modify production modules. Run from repo root or Optimization/:

    python Optimization/test_viscosity_methodology_impact.py
    cd Optimization && python test_viscosity_methodology_impact.py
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

# Headless-safe plotting when run in CI / sandbox
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants mirrored from compute_radius.py / flow_to_velocity.md (read-only)
# ---------------------------------------------------------------------------

GA_MIN_WEEKS = 22
GA_MAX_WEEKS = 40
GA_STEP_WEEKS = 1

# Legacy step-wise dynamic viscosity (Pa·s)
PRE32_MCA_BLOOD_VISCOSITY_PA_S = 0.0033
HEALTHY_MCA_BLOOD_VISCOSITY_PA_S = 0.0033
IUGR_MCA_BLOOD_VISCOSITY_PA_S = 0.0030

PRE32_UA_BLOOD_VISCOSITY_PA_S = 0.0035
HEALTHY_UA_BLOOD_VISCOSITY_PA_S = 0.0040
IUGR_UA_BLOOD_VISCOSITY_PA_S = 0.0055

DEFAULT_AORTA_BLOOD_VISCOSITY_PA_S = 0.0040  # AoI / AI_RCL (fixed in legacy)

PRE32_MCA_LENGTH_CM = 1.1
DEFAULT_MCA_LENGTH_CM = 1.5
PRE32_UA_LENGTH_CM = 40.0
DEFAULT_UA_LENGTH_CM = 50.0
AOI_IMPLICIT_LENGTH_CM = 0.164985

# Placeholder lumped resistances (model units) to isolate μ → R → V scaling
PLACEHOLDER_RESISTANCE = {
    "MCA": 15.5,
    "UA": 2.67,
    "AoI": 0.0571,
}

# Peak flow and heart rate for velocity proxy
PLACEHOLDER_Q_PEAK_CM3_S = 5.0
PLACEHOLDER_HR_BPM = 140.0
BLOOD_DENSITY_KG_M3 = 1060.0

# Method B (production): import continuous viscosity from compute_radius
from Optimization.blood_viscosity import (  # noqa: E402
    kinematic_viscosity_cm2_s_from_dynamic,
    resolve_aorta_blood_viscosity_pa_s,
    resolve_mca_blood_viscosity_pa_s,
    resolve_ua_blood_viscosity_pa_s,
)

MCA_IUGR_SCALE = IUGR_MCA_BLOOD_VISCOSITY_PA_S / HEALTHY_MCA_BLOOD_VISCOSITY_PA_S
UA_IUGR_SCALE = IUGR_UA_BLOOD_VISCOSITY_PA_S / HEALTHY_UA_BLOOD_VISCOSITY_PA_S
AOI_IUGR_SCALE = 1.0  # legacy AoI has no separate IUGR branch

_CONTINUOUS_MU_FN = {
    "MCA": resolve_mca_blood_viscosity_pa_s,
    "UA": resolve_ua_blood_viscosity_pa_s,
    "AoI": resolve_aorta_blood_viscosity_pa_s,
}


@dataclass(frozen=True)
class VesselSpec:
    name: str
    length_cm_fn: Callable[[float], float]
    resistance: float
    poiseuille_factor: float  # 8 single vessel, 4 for parallel UA
    methodology: str  # static_parabolic | dynamic_womersley
    legacy_mu_fn: Callable[[float, bool], float]
    continuous_iugr_scale: float


def legacy_mca_viscosity_pa_s(ga_weeks: float, is_iugr: bool) -> float:
    if ga_weeks < 32.0:
        return PRE32_MCA_BLOOD_VISCOSITY_PA_S
    return IUGR_MCA_BLOOD_VISCOSITY_PA_S if is_iugr else HEALTHY_MCA_BLOOD_VISCOSITY_PA_S


def legacy_ua_viscosity_pa_s(ga_weeks: float, is_iugr: bool) -> float:
    if ga_weeks < 32.0:
        return PRE32_UA_BLOOD_VISCOSITY_PA_S
    return IUGR_UA_BLOOD_VISCOSITY_PA_S if is_iugr else HEALTHY_UA_BLOOD_VISCOSITY_PA_S


def legacy_aoi_viscosity_pa_s(ga_weeks: float, is_iugr: bool) -> float:
    """Aortic isthmus: fixed μ in legacy (no GA / IUGR steps)."""
    return DEFAULT_AORTA_BLOOD_VISCOSITY_PA_S


def production_viscosity_pa_s(vessel_name: str, ga_weeks: float, is_iugr: bool) -> float:
    resolver = _CONTINUOUS_MU_FN[vessel_name]
    return float(resolver(ga_weeks, is_iugr=is_iugr))


def legacy_mca_length_cm(ga_weeks: float) -> float:
    return PRE32_MCA_LENGTH_CM if ga_weeks < 32.0 else DEFAULT_MCA_LENGTH_CM


def legacy_ua_length_cm(ga_weeks: float) -> float:
    return PRE32_UA_LENGTH_CM if ga_weeks < 32.0 else DEFAULT_UA_LENGTH_CM


def radius_from_resistance_cm(
    length_cm: float,
    resistance_model: float,
    viscosity_pa_s: float,
    vessel_count_factor: float,
) -> float:
    """Poiseuille inversion: R ∝ μ^0.25 (same as compute_radius._radius_from_resistance)."""
    mu_poise = viscosity_pa_s * 10.0
    resistance_cgs = resistance_model * 1333.2
    if resistance_cgs <= 0 or length_cm <= 0 or viscosity_pa_s <= 0:
        return float("nan")
    return float(
        ((vessel_count_factor * mu_poise * length_cm) / (math.pi * resistance_cgs)) ** 0.25
    )


def womersley_number(diameter_cm: float, hr_bpm: float, nu_cm2_s: float) -> float:
    if diameter_cm <= 0 or hr_bpm <= 0 or nu_cm2_s <= 0:
        return float("nan")
    frequency_hz = hr_bpm / 60.0
    return float(
        diameter_cm * math.sqrt((frequency_hz * math.pi) / (2.0 * nu_cm2_s))
    )


def profile_k_factor(methodology: str, diameter_cm: float, hr_bpm: float, nu_cm2_s: float) -> float:
    if methodology == "static_parabolic":
        return 0.5
    if methodology == "dynamic_womersley":
        w = womersley_number(diameter_cm, hr_bpm, nu_cm2_s)
        w_sq = w * w
        k = 0.5 + 0.5 * (w_sq / (w_sq + 2.0))
        return min(max(k, 0.5), 1.0)
    raise ValueError(f"Unknown methodology: {methodology}")


def peak_velocity_cm_s(
    q_peak_cm3_s: float,
    diameter_cm: float,
    methodology: str,
    hr_bpm: float,
    dynamic_viscosity_pa_s: float,
) -> float:
    """V = Q / (A · k) with A = π (d/2)²."""
    if diameter_cm <= 0 or q_peak_cm3_s <= 0:
        return float("nan")
    area_cm2 = math.pi * (diameter_cm / 2.0) ** 2
    nu = kinematic_viscosity_cm2_s_from_dynamic(dynamic_viscosity_pa_s)
    k = profile_k_factor(methodology, diameter_cm, hr_bpm, nu)
    return float(q_peak_cm3_s / (area_cm2 * k))


def pct_change(new: float, old: float) -> float:
    if not (np.isfinite(new) and np.isfinite(old)) or abs(old) < 1e-15:
        return float("nan")
    return 100.0 * (new - old) / old


def build_vessel_specs() -> list[VesselSpec]:
    return [
        VesselSpec(
            name="MCA",
            length_cm_fn=legacy_mca_length_cm,
            resistance=PLACEHOLDER_RESISTANCE["MCA"],
            poiseuille_factor=8.0,
            methodology="dynamic_womersley",
            legacy_mu_fn=legacy_mca_viscosity_pa_s,
            continuous_iugr_scale=MCA_IUGR_SCALE,
        ),
        VesselSpec(
            name="UA",
            length_cm_fn=legacy_ua_length_cm,
            resistance=PLACEHOLDER_RESISTANCE["UA"],
            poiseuille_factor=4.0,
            methodology="static_parabolic",
            legacy_mu_fn=legacy_ua_viscosity_pa_s,
            continuous_iugr_scale=UA_IUGR_SCALE,
        ),
        VesselSpec(
            name="AoI",
            length_cm_fn=lambda _ga: AOI_IMPLICIT_LENGTH_CM,
            resistance=PLACEHOLDER_RESISTANCE["AoI"],
            poiseuille_factor=8.0,
            methodology="dynamic_womersley",
            legacy_mu_fn=legacy_aoi_viscosity_pa_s,
            continuous_iugr_scale=AOI_IUGR_SCALE,
        ),
    ]


def run_sweep() -> pd.DataFrame:
    rows: list[dict] = []
    vessels = build_vessel_specs()
    ga_values = np.arange(GA_MIN_WEEKS, GA_MAX_WEEKS + GA_STEP_WEEKS, GA_STEP_WEEKS)

    for ga in ga_values:
        ga_f = float(ga)
        for profile, is_iugr in (("Healthy", False), ("IUGR", True)):
            for vessel in vessels:
                length_cm = float(vessel.length_cm_fn(ga_f))
                mu_a = float(vessel.legacy_mu_fn(ga_f, is_iugr))
                mu_b = production_viscosity_pa_s(vessel.name, ga_f, is_iugr)

                r_a = radius_from_resistance_cm(
                    length_cm, vessel.resistance, mu_a, vessel.poiseuille_factor
                )
                r_b = radius_from_resistance_cm(
                    length_cm, vessel.resistance, mu_b, vessel.poiseuille_factor
                )
                d_a, d_b = 2.0 * r_a, 2.0 * r_b

                v_a = peak_velocity_cm_s(
                    PLACEHOLDER_Q_PEAK_CM3_S,
                    d_a,
                    vessel.methodology,
                    PLACEHOLDER_HR_BPM,
                    mu_a,
                )
                v_b = peak_velocity_cm_s(
                    PLACEHOLDER_Q_PEAK_CM3_S,
                    d_b,
                    vessel.methodology,
                    PLACEHOLDER_HR_BPM,
                    mu_b,
                )

                rows.append(
                    {
                        "GA_weeks": ga_f,
                        "profile": profile,
                        "vessel": vessel.name,
                        "mu_legacy_Pa_s": mu_a,
                        "mu_continuous_Pa_s": mu_b,
                        "mu_abs_diff_Pa_s": mu_b - mu_a,
                        "mu_pct_diff": pct_change(mu_b, mu_a),
                        "length_cm": length_cm,
                        "resistance_placeholder": vessel.resistance,
                        "radius_legacy_cm": r_a,
                        "radius_continuous_cm": r_b,
                        "radius_abs_diff_cm": r_b - r_a,
                        "radius_pct_diff": pct_change(r_b, r_a),
                        "diameter_legacy_cm": d_a,
                        "diameter_continuous_cm": d_b,
                        "velocity_legacy_cm_s": v_a,
                        "velocity_continuous_cm_s": v_b,
                        "velocity_abs_diff_cm_s": v_b - v_a,
                        "velocity_pct_diff": pct_change(v_b, v_a),
                        "methodology": vessel.methodology,
                        "Q_peak_cm3_s": PLACEHOLDER_Q_PEAK_CM3_S,
                        "HR_bpm": PLACEHOLDER_HR_BPM,
                    }
                )

    return pd.DataFrame(rows)


def plot_comparison(df: pd.DataFrame, output_png: Path) -> None:
    ga_grid = np.arange(GA_MIN_WEEKS, GA_MAX_WEEKS + GA_STEP_WEEKS, GA_STEP_WEEKS)

    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

    # Panel 1: viscosity vs GA (MCA representative for steps; include UA + AoI in legend subset)
    ax0 = axes[0]
    for vessel in ("MCA", "UA"):
        for profile, linestyle in (("Healthy", "-"), ("IUGR", "--")):
            sub = df[(df["vessel"] == vessel) & (df["profile"] == profile)].sort_values("GA_weeks")
            ax0.plot(
                sub["GA_weeks"],
                sub["mu_legacy_Pa_s"] * 1000.0,
                linestyle=linestyle,
                marker="o",
                markersize=3,
                label=f"Legacy {profile} {vessel}",
            )
            ax0.plot(
                sub["GA_weeks"],
                sub["mu_continuous_Pa_s"] * 1000.0,
                linestyle=linestyle,
                marker="s",
                markersize=3,
                alpha=0.85,
                label=f"Continuous {profile} {vessel}",
            )
    ax0.axvline(32.0, color="gray", linewidth=0.8, linestyle=":", label="GA = 32 wk")
    ax0.set_ylabel("Dynamic viscosity (mPa·s)")
    ax0.set_title("Method A (step-wise) vs Method B (continuous empirical)")
    ax0.legend(loc="upper left", fontsize=7, ncol=2)
    ax0.grid(alpha=0.3)

    # Panel 2: AoI radius vs GA
    ax1 = axes[1]
    for profile, color in (("Healthy", "C0"), ("IUGR", "C3")):
        sub = df[(df["vessel"] == "AoI") & (df["profile"] == profile)].sort_values("GA_weeks")
        ax1.plot(
            sub["GA_weeks"],
            sub["radius_legacy_cm"],
            color=color,
            linestyle="-",
            marker="o",
            label=f"Legacy {profile}",
        )
        ax1.plot(
            sub["GA_weeks"],
            sub["radius_continuous_cm"],
            color=color,
            linestyle="--",
            marker="s",
            label=f"Continuous {profile}",
        )
    ax1.axvline(32.0, color="gray", linewidth=0.8, linestyle=":")
    ax1.set_ylabel("Aortic isthmus radius (cm)")
    ax1.set_title(
        f"AoI radius from Poiseuille (L={AOI_IMPLICIT_LENGTH_CM} cm, "
        f"R={PLACEHOLDER_RESISTANCE['AoI']})"
    )
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(alpha=0.3)

    # Panel 3: % change peak velocity (AoI, healthy + IUGR)
    ax2 = axes[2]
    for profile, color in (("Healthy", "C0"), ("IUGR", "C3")):
        sub = df[(df["vessel"] == "AoI") & (df["profile"] == profile)].sort_values("GA_weeks")
        ax2.plot(
            sub["GA_weeks"],
            sub["velocity_pct_diff"],
            color=color,
            marker="o",
            label=f"{profile}",
        )
    ax2.axhline(0.0, color="k", linewidth=0.8)
    ax2.axvline(32.0, color="gray", linewidth=0.8, linestyle=":")
    ax2.set_xlabel("Gestational age (weeks)")
    ax2.set_ylabel("Δ peak velocity (%)")
    ax2.set_title(
        f"AoI: continuous vs legacy peak V "
        f"(Q={PLACEHOLDER_Q_PEAK_CM3_S} cm³/s, HR={PLACEHOLDER_HR_BPM:.0f} bpm)"
    )
    ax2.legend(loc="best")
    ax2.grid(alpha=0.3)

    fig.suptitle(
        "Fetal viscosity methodology impact (placeholder R, forward-flow isolated via μ only)",
        fontsize=11,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== Viscosity methodology impact (22–40 weeks) ===\n")
    for vessel in ("MCA", "UA", "AoI"):
        sub = df[df["vessel"] == vessel]
        print(f"--- {vessel} ---")
        for profile in ("Healthy", "IUGR"):
            s = sub[sub["profile"] == profile]
            print(
                f"  {profile}: |Δμ| max = {s['mu_abs_diff_Pa_s'].abs().max()*1000:.3f} mPa·s, "
                f"|ΔR| max = {s['radius_abs_diff_cm'].abs().max():.4f} cm, "
                f"|ΔV| max = {s['velocity_pct_diff'].abs().max():.2f} %"
            )
        print()

    aoi = df[(df["vessel"] == "AoI") & (df["profile"] == "Healthy")].sort_values("GA_weeks")
    print("AoI healthy — sample (GA, μ_legacy, μ_cont, R_legacy, R_cont, V%Δ):")
    for _, row in aoi.iterrows():
        print(
            f"  GA={row['GA_weeks']:.0f}: μ {row['mu_legacy_Pa_s']*1000:.3f} → "
            f"{row['mu_continuous_Pa_s']*1000:.3f} mPa·s | "
            f"R {row['radius_legacy_cm']:.4f} → {row['radius_continuous_cm']:.4f} cm | "
            f"V Δ {row['velocity_pct_diff']:+.2f}%"
        )
    print()


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "outputs"
    csv_path = output_dir / "viscosity_impact_analysis.csv"
    png_path = output_dir / "viscosity_comparison.png"

    df = run_sweep()
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(df)} rows)")

    plot_comparison(df, png_path)
    print(f"Wrote {png_path}")

    print_summary(df)

    # RV dominance-style check: document continuous μ at 36 wk vs legacy plateaus
    ga36 = df[df["GA_weeks"] == 36.0]
    print("At GA = 36 weeks (legacy step boundary):")
    for _, row in ga36.iterrows():
        print(
            f"  {row['profile']} {row['vessel']}: "
            f"μ_legacy={row['mu_legacy_Pa_s']*1000:.3f} mPa·s, "
            f"μ_cont={row['mu_continuous_Pa_s']*1000:.3f} mPa·s"
        )


if __name__ == "__main__":
    main()
