"""flow_velocity_conversion.py
================================
Vectorized conversion utilities between volumetric flow rate Q(t) and peak
centerline Doppler velocity V_M(t) for fetal circulation vessels.

Implements:
  - Static (a priori) profile assumptions: plug and parabolic flow.
  - Dynamic Womersley-based profile correction (Ponzini-inspired mapping).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import math
import numpy as np

DEFAULT_KINEMATIC_VISCOSITY_CM2_S = 0.04
ALLOWED_METHODOLOGIES = {"static_plug", "static_parabolic", "dynamic_womersley"}


@dataclass(frozen=True)
class VesselConfig:
    """Configuration metadata for a vessel conversion."""

    name: str
    diameter_cm: float
    methodology: str

    def validate(self) -> None:
        if self.diameter_cm <= 0:
            raise ValueError(f"Vessel '{self.name}' requires a positive diameter.")
        if self.methodology not in ALLOWED_METHODOLOGIES:
            raise ValueError(
                f"Vessel '{self.name}' has unsupported methodology '{self.methodology}'."
            )


def build_vessel_registry(vessels: Iterable[VesselConfig]) -> dict[str, VesselConfig]:
    """Return a registry mapping vessel name → VesselConfig."""
    registry: dict[str, VesselConfig] = {}
    for vessel in vessels:
        if vessel.name in registry:
            raise ValueError(f"Duplicate vessel name '{vessel.name}' in registry.")
        registry[vessel.name] = vessel
    return registry


def build_umbilical_artery_config(
    ga_weeks: float,
    *,
    efw_grams: float | None = None,
    is_iugr: bool = False,
    model=None,
    t_final: float = 20.0,
    name: str = "Umbilical_Artery",
) -> VesselConfig:
    """Build a UA vessel config using the radius API from Optimization.compute_radius."""
    from Optimization.compute_radius import compute_ua_diameter_cm

    diameter_cm = compute_ua_diameter_cm(
        ga_weeks,
        efw_grams=efw_grams,
        is_iugr=is_iugr,
        model=model,
        t_final=t_final,
    )
    vessel = VesselConfig(name=name, diameter_cm=diameter_cm, methodology="static_parabolic")
    vessel.validate()
    return vessel


def build_ductus_venosus_config(
    *,
    ga_weeks: float | None = None,
    efw_grams: float | None = None,
    is_iugr: bool = False,
    model=None,
    t_final: float = 20.0,
    name: str = "Ductus_Venosus",
) -> VesselConfig:
    """Build a DV vessel config from the model's Adv area (legacy), GA/EFW-scaled.

    DV has no notebook anatomical radius; uses compute_radius_legacy Adv area.
    When `efw_grams` is set, effective anatomical GA is used for GA scaling.
    """
    from Optimization.anatomical_radius import resolve_anatomical_ga_weeks
    from Optimization.compute_radius import compute_dv_diameter_cm

    ga_for_dv = (
        resolve_anatomical_ga_weeks(ga_weeks, efw_grams=efw_grams)
        if ga_weeks is not None or efw_grams is not None
        else None
    )
    diameter_cm = compute_dv_diameter_cm(
        model=model,
        t_final=t_final,
        ga_weeks=ga_for_dv,
        is_iugr=is_iugr,
        use_ga_scaling=True,
    )
    vessel = VesselConfig(name=name, diameter_cm=diameter_cm, methodology="dynamic_womersley")
    vessel.validate()
    return vessel


def resolve_kinematic_viscosity_cm2_s(
    ga_weeks: float,
    vessel: str,
    *,
    is_iugr: bool = False,
) -> float:
    """ν [cm²/s] from vessel-specific continuous μ(GA) and blood density."""
    from Optimization.blood_viscosity import (
        DEFAULT_MODEL_GA_WEEKS,
        kinematic_viscosity_cm2_s_from_dynamic,
        resolve_aorta_blood_viscosity_pa_s,
        resolve_healthy_blood_viscosity_pa_s,
        resolve_mca_blood_viscosity_pa_s,
        resolve_ua_blood_viscosity_pa_s,
    )

    ga = float(ga_weeks) if ga_weeks > 0 else DEFAULT_MODEL_GA_WEEKS
    key = vessel.strip().lower()
    if key == "ua":
        mu_pa_s = resolve_ua_blood_viscosity_pa_s(ga, is_iugr=is_iugr)
    elif key == "mca":
        mu_pa_s = resolve_mca_blood_viscosity_pa_s(ga, is_iugr=is_iugr)
    elif key in ("aorta", "aoi", "ai"):
        mu_pa_s = resolve_aorta_blood_viscosity_pa_s(ga, is_iugr=is_iugr)
    elif key == "dv":
        mu_pa_s = resolve_healthy_blood_viscosity_pa_s(ga)
    else:
        raise ValueError(f"Unsupported vessel '{vessel}' for kinematic viscosity.")
    return kinematic_viscosity_cm2_s_from_dynamic(mu_pa_s)


def build_aorta_config(
    segment: str = "ao2",
    *,
    ga_weeks: float | None = None,
    efw_grams: float | None = None,
    is_iugr: bool = False,
    model=None,
    t_final: float = 20.0,
    name: str | None = None,
) -> VesselConfig:
    """Build an aortic vessel config for the requested model segment."""
    from Optimization.compute_radius import compute_aorta_diameter_cm

    diameter_cm = compute_aorta_diameter_cm(
        segment,
        model=model,
        t_final=t_final,
        ga_weeks=ga_weeks,
        efw_grams=efw_grams,
        is_iugr=is_iugr,
    )
    vessel = VesselConfig(
        name=name or f"Aorta_{segment}",
        diameter_cm=diameter_cm,
        methodology="dynamic_womersley",
    )
    vessel.validate()
    return vessel


def _area_from_diameter(diameter_cm: float) -> float:
    """Return cross-sectional area (cm²) from vessel diameter (cm)."""
    if diameter_cm <= 0:
        raise ValueError("diameter_cm must be positive.")
    return math.pi * (diameter_cm / 2.0) ** 2


def compute_womersley(
    diameter_cm: float,
    hr_bpm: float,
    kinematic_viscosity_cm2_s: float = DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
) -> float:
    """Compute Womersley number W for a given vessel diameter and heart rate."""
    if diameter_cm <= 0:
        raise ValueError("diameter_cm must be positive.")
    if hr_bpm <= 0:
        raise ValueError("hr_bpm must be positive.")
    if kinematic_viscosity_cm2_s <= 0:
        raise ValueError("kinematic_viscosity_cm2_s must be positive.")

    frequency_hz = hr_bpm / 60.0
    return float(
        diameter_cm
        * math.sqrt((frequency_hz * math.pi) / (2.0 * kinematic_viscosity_cm2_s))
    )


def _womersley_to_k(womersley: float) -> float:
    """
    Smooth Ponzini-inspired approximation of k(W).

    k → 0.5 for W→0 (parabolic) and k → 1.0 for W→∞ (plug-like).
    """
    wom = float(womersley)
    if wom < 0:
        raise ValueError("Womersley number must be non-negative.")
    wom_sq = wom**2
    k = 0.5 + 0.5 * (wom_sq / (wom_sq + 2.0))
    return min(max(k, 0.5), 1.0)


def resolve_k_factor(methodology: str, womersley: float | None = None) -> float:
    """Return the profile correction factor k for a given methodology."""
    if methodology == "static_plug":
        return 1.0
    if methodology == "static_parabolic":
        return 0.5
    if methodology == "dynamic_womersley":
        if womersley is None:
            raise ValueError("womersley must be provided for dynamic_womersley.")
        return _womersley_to_k(womersley)
    raise ValueError(f"Unsupported methodology '{methodology}'.")


def _resolve_denominator(
    vessel_config: VesselConfig,
    hr_bpm: float | None,
    kinematic_viscosity_cm2_s: float,
) -> float:
    vessel_config.validate()
    womersley = None
    if vessel_config.methodology == "dynamic_womersley":
        if hr_bpm is None:
            raise ValueError("hr_bpm must be provided for dynamic_womersley.")
        womersley = compute_womersley(
            vessel_config.diameter_cm, hr_bpm, kinematic_viscosity_cm2_s
        )
    k = resolve_k_factor(vessel_config.methodology, womersley)
    area = _area_from_diameter(vessel_config.diameter_cm)
    denominator = area * float(k)
    if denominator <= 0:
        raise ValueError("Non-positive conversion denominator encountered.")
    return denominator


def convert_flow_to_velocity(
    q_array: np.ndarray | list[float],
    vessel_config: VesselConfig,
    hr_bpm: float | None = None,
    kinematic_viscosity_cm2_s: float = DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
) -> np.ndarray:
    """Convert flow waveform Q(t) [cm³/s] to V_M(t) [cm/s]."""
    q = np.asarray(q_array, dtype=float)
    denominator = _resolve_denominator(vessel_config, hr_bpm, kinematic_viscosity_cm2_s)
    return q / denominator


def convert_velocity_to_flow(
    v_array: np.ndarray | list[float],
    vessel_config: VesselConfig,
    hr_bpm: float | None = None,
    kinematic_viscosity_cm2_s: float = DEFAULT_KINEMATIC_VISCOSITY_CM2_S,
) -> np.ndarray:
    """Convert velocity waveform V_M(t) [cm/s] back to Q(t) [cm³/s]."""
    v = np.asarray(v_array, dtype=float)
    denominator = _resolve_denominator(vessel_config, hr_bpm, kinematic_viscosity_cm2_s)
    return v * denominator


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    hr_example = 140.0
    ua_example = build_umbilical_artery_config(ga_weeks=36.0)
    diameter_cm = ua_example.diameter_cm
    nu_cm2_s = DEFAULT_KINEMATIC_VISCOSITY_CM2_S

    t_cycle = 60.0 / hr_example
    t = np.linspace(0.0, t_cycle, 500)
    q_waveform = 2.0 + 6.0 * np.sin(2.0 * np.pi * t / t_cycle)

    static_vessel = VesselConfig(
        name="Umbilical_Artery_Static",
        diameter_cm=diameter_cm,
        methodology="static_parabolic",
    )
    dynamic_vessel = VesselConfig(
        name="Umbilical_Artery_Dynamic",
        diameter_cm=diameter_cm,
        methodology="dynamic_womersley",
    )

    v_static = convert_flow_to_velocity(
        q_waveform, static_vessel, hr_bpm=hr_example, kinematic_viscosity_cm2_s=nu_cm2_s
    )
    v_dynamic = convert_flow_to_velocity(
        q_waveform, dynamic_vessel, hr_bpm=hr_example, kinematic_viscosity_cm2_s=nu_cm2_s
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(t, q_waveform, label="Q(t) [cm³/s]")
    axes[0].axhline(0.0, color="k", linewidth=0.8)
    axes[0].set_ylabel("Flow")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, v_static, label="V_M(t) static (k=0.5)")
    axes[1].plot(t, v_dynamic, label="V_M(t) dynamic Womersley")
    axes[1].axhline(0.0, color="k", linewidth=0.8)
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Velocity")
    axes[1].legend(loc="upper right")

    fig.suptitle("Flow → Velocity conversion (static vs dynamic profile)")
    fig.tight_layout()
    plt.show()
