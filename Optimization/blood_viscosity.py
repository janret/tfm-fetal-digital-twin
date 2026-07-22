"""Gestational-age and IUGR blood viscosity for Poiseuille radii and Womersley ν.

Healthy continuous law (Welch 1994 / van den Wijngaard 2006):
  μ_healthy(GA) = (1.15 + 0.075·GA) × 10⁻³ Pa·s

IUGR applies vessel-specific multipliers vs μ_healthy (legacy GA ≥ 32 plateau ratios).
"""

from __future__ import annotations

# Continuous healthy viscosity law (Pa·s)
HEALTHY_VISCOSITY_INTERCEPT_PA_S = 1.15e-3
HEALTHY_VISCOSITY_SLOPE_PA_S_PER_WEEK = 0.075e-3
BLOOD_DENSITY_KG_M3 = 1060.0
DEFAULT_MODEL_GA_WEEKS = 36.0

# IUGR multipliers vs healthy continuous μ (ratios from legacy GA ≥ 32 plateaus)
_LEGACY_HEALTHY_UA_VISCOSITY_PA_S = 0.0040
_LEGACY_IUGR_UA_VISCOSITY_PA_S = 0.0055
UA_IUGR_VISCOSITY_SCALE = _LEGACY_IUGR_UA_VISCOSITY_PA_S / _LEGACY_HEALTHY_UA_VISCOSITY_PA_S

_LEGACY_HEALTHY_MCA_VISCOSITY_PA_S = 0.0033
_LEGACY_IUGR_MCA_VISCOSITY_PA_S = 0.0030
MCA_IUGR_VISCOSITY_SCALE = _LEGACY_IUGR_MCA_VISCOSITY_PA_S / _LEGACY_HEALTHY_MCA_VISCOSITY_PA_S

DEFAULT_AORTA_BLOOD_VISCOSITY_PA_S = (
	HEALTHY_VISCOSITY_INTERCEPT_PA_S + HEALTHY_VISCOSITY_SLOPE_PA_S_PER_WEEK * DEFAULT_MODEL_GA_WEEKS
)


def resolve_healthy_blood_viscosity_pa_s(ga_weeks: float) -> float:
	"""Continuous healthy fetal dynamic viscosity μ(GA) in Pa·s."""
	return HEALTHY_VISCOSITY_INTERCEPT_PA_S + HEALTHY_VISCOSITY_SLOPE_PA_S_PER_WEEK * float(ga_weeks)


def resolve_blood_viscosity_with_iugr_scale(
	ga_weeks: float,
	is_iugr: bool,
	iugr_scale: float,
) -> float:
	mu_healthy = resolve_healthy_blood_viscosity_pa_s(ga_weeks)
	return mu_healthy * iugr_scale if is_iugr else mu_healthy


def resolve_ua_blood_viscosity_pa_s(ga_weeks: float, is_iugr: bool = False) -> float:
	return resolve_blood_viscosity_with_iugr_scale(ga_weeks, is_iugr, UA_IUGR_VISCOSITY_SCALE)


def resolve_mca_blood_viscosity_pa_s(ga_weeks: float, is_iugr: bool = False) -> float:
	return resolve_blood_viscosity_with_iugr_scale(ga_weeks, is_iugr, MCA_IUGR_VISCOSITY_SCALE)


def resolve_aorta_blood_viscosity_pa_s(ga_weeks: float, is_iugr: bool = False) -> float:
	"""Aortic segments use the healthy continuous law (no separate IUGR branch)."""
	_ = is_iugr
	return resolve_healthy_blood_viscosity_pa_s(ga_weeks)


def kinematic_viscosity_cm2_s_from_dynamic(dynamic_viscosity_pa_s: float) -> float:
	"""Kinematic viscosity ν [cm²/s] from dynamic μ [Pa·s] and blood density."""
	if dynamic_viscosity_pa_s <= 0:
		raise ValueError("dynamic_viscosity_pa_s must be positive.")
	return (dynamic_viscosity_pa_s / BLOOD_DENSITY_KG_M3) * 1.0e4
