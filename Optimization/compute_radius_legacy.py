"""LEGACY vessel radius API (Poiseuille / model resistance).

Preserved for rollback and for ductus-venosus geometry (no notebook formula).
Production code uses Optimization.compute_radius (anatomical GA/EFW polynomials).

The fetal model exposes lumped vascular resistance constants. This module
turns those model values into radius estimates using vessel-specific length
and blood-viscosity rules driven by gestational age and IUGR status.

Dynamic blood viscosity (healthy, continuous in GA):
  μ_healthy(GA) = (1.15 + 0.075·GA) × 10⁻³ Pa·s  (Welch 1994 / van den Wijngaard 2006)
IUGR applies vessel-specific multipliers vs μ_healthy (legacy plateau ratios).

Umbilical artery (two parallel arteries):
- length: 40.0 cm if GA < 32 weeks, else 50.0 cm
- μ: μ_healthy(GA), or μ_healthy × (0.0055/0.0040) when IUGR

Middle cerebral artery proxy (single ICA branch):
- length: 1.1 cm if GA < 32 weeks, else 1.5 cm
- μ: μ_healthy(GA), or μ_healthy × (0.0030/0.0033) when IUGR

Ductus venosus:
- fixed effective orifice geometry from the model area: 0.7 * Adv.

Aorta:
- segment-aware helpers; clinical abdominal/descending Ao Doppler uses AO2_RCL.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "model_fetal_36" / "Main.cellml"
SUNDIALS_INCLUDE = PROJECT_ROOT / "include"
SUNDIALS_LIB = PROJECT_ROOT / "lib"

if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper  # noqa: E402
from libcellmlSolver.model import ModelSolver  # noqa: E402


UA_RESISTANCE_CANDIDATES = (
	("Parameters", "Rua"),
	("Parameters", "R_L_ub"),
)
MCA_RESISTANCE_CANDIDATES = (
	("Parameters", "R_L_ICA"),
	("Parameters", "R_R_ICA"),
)
MCA_CAPACITANCE_CANDIDATES = (
	("Parameters", "C_L_ICA"),
	("Parameters", "C_R_ICA"),
)
MCA_INERTANCE_CANDIDATES = (
	("Parameters", "L_L_ICA"),
	("Parameters", "L_R_ICA"),
)
DV_AREA_CANDIDATES = (("Parameters", "Adv"),)
AORTA_SEGMENTS = {
	"aa": {
		"label": "ascending_aorta",
		"component": "AA_RCL",
		"resistance": "Raa",
		"capacitance": "Caa",
		"inertance": "Laa",
		"implicit_length_cm": 4.41728,
	},
	"lvo": {
		"alias_for": "aa",
	},
	"aaa": {
		"label": "proximal_arch",
		"component": "AAA_RCL",
		"resistance": "RaAoA",
		"capacitance": "CaAoA",
		"inertance": "LaAoA",
		"implicit_length_cm": 0.883129,
	},
	"daa": {
		"label": "distal_arch",
		"component": "DAA_RCL",
		"resistance": "RdAoA",
		"capacitance": "CdAoA",
		"inertance": "LdAoA",
		"implicit_length_cm": 1.12403,
	},
	"ai": {
		"label": "aortic_isthmus",
		"component": "AI_RCL",
		"resistance": "Risthm",
		"capacitance": "Cisthm",
		"inertance": "Listhm",
		"implicit_length_cm": 0.164985,
	},
	"isthmus": {
		"alias_for": "ai",
	},
	"ao": {
		"alias_for": "ao2",
	},
	"ao2": {
		"label": "descending_abdominal_aorta",
		"component": "AO2_RCL",
		"resistance": "Rdaao",
		"capacitance": "Cao2",
		"inertance": None,
		"diameter_area_param": "Aao",
	},
	"descending": {
		"alias_for": "ao2",
	},
}
from Optimization.blood_viscosity import (  # noqa: E402
	BLOOD_DENSITY_KG_M3,
	DEFAULT_AORTA_BLOOD_VISCOSITY_PA_S,
	DEFAULT_MODEL_GA_WEEKS,
	kinematic_viscosity_cm2_s_from_dynamic,
	resolve_aorta_blood_viscosity_pa_s,
	resolve_healthy_blood_viscosity_pa_s,
	resolve_mca_blood_viscosity_pa_s,
	resolve_ua_blood_viscosity_pa_s,
)

PRE32_UA_LENGTH_CM = 40.0
DEFAULT_UA_LENGTH_CM = 50.0
PRE32_MCA_LENGTH_CM = 1.1
DEFAULT_MCA_LENGTH_CM = 1.5
DV_EFFECTIVE_AREA_FACTOR = 1.0

# Gestational-age -> DV area guidance (cm^2). Linear interpolation between
# values chosen to reflect small fetal DV at ~20wk and a near-term DV area
# around 0.04 cm^2 (approx 2.25 mm diameter). These are conservative
# physiological targets to avoid artificially tiny effective areas.
_DV_GA_MIN_WEEKS = 20.0
_DV_GA_MAX_WEEKS = 40.0
_DV_AREA_AT_MIN_CM2 = 0.008
_DV_AREA_AT_MAX_CM2 = 0.04


def _ga_based_dv_area_cm2(ga_weeks: Optional[float]) -> Optional[float]:
	"""Return a GA-interpolated target DV area (cm^2), or None if GA unknown.

	The function linearly interpolates between _DV_AREA_AT_MIN_CM2 at
	_DV_GA_MIN_WEEKS and _DV_AREA_AT_MAX_CM2 at _DV_GA_MAX_WEEKS. Values
	outside the range are clamped to the end values.
	"""
	if ga_weeks is None:
		return None
	t = (ga_weeks - _DV_GA_MIN_WEEKS) / (_DV_GA_MAX_WEEKS - _DV_GA_MIN_WEEKS)
	if t <= 0.0:
		return float(_DV_AREA_AT_MIN_CM2)
	if t >= 1.0:
		return float(_DV_AREA_AT_MAX_CM2)
	return float(_DV_AREA_AT_MIN_CM2 + t * (_DV_AREA_AT_MAX_CM2 - _DV_AREA_AT_MIN_CM2))
@dataclass(frozen=True)
class DVRadiusResult:
	area_name: tuple[str, str]
	area_cm2: float
	effective_area_factor: float
	effective_area_cm2: float
	radius_cm: float
	diameter_cm: float


@dataclass(frozen=True)
class AortaRadiusResult:
	segment: str
	label: str
	component: str
	method: str
	viscosity_pa_s: float
	length_cm: Optional[float]
	resistance_name: Optional[tuple[str, str]]
	resistance_value: Optional[float]
	capacitance_name: Optional[tuple[str, str]]
	capacitance_value: Optional[float]
	inertance_name: Optional[tuple[str, str]]
	inertance_value: Optional[float]
	area_name: Optional[tuple[str, str]]
	area_value_cm2: Optional[float]
	radius_cm: float
	diameter_cm: float
	rc_time_constant: Optional[float]


@dataclass(frozen=True)
class MCARadiusResult:
	ga_weeks: float
	is_iugr: bool
	side: str
	viscosity_pa_s: float
	length_cm: float
	resistance_name: tuple[str, str]
	resistance_value: float
	capacitance_name: Optional[tuple[str, str]]
	capacitance_value: Optional[float]
	inertance_name: Optional[tuple[str, str]]
	inertance_value: Optional[float]
	radius_from_resistance_cm: float
	radius_from_inertance_cm: float
	radius_cm: float
	rc_time_constant: Optional[float]


def _find_constant(model: ModelSolver, candidates: Iterable[tuple[str, str]]) -> tuple[Optional[float], Optional[tuple[str, str]]]:
	for component, variable in candidates:
		try:
			return float(model.getConstant(component, variable)), (component, variable)
		except Exception:
			continue
	return None, None


def resolve_ua_length_cm(ga_weeks: float) -> float:
	if ga_weeks < 32.0:
		return PRE32_UA_LENGTH_CM
	return DEFAULT_UA_LENGTH_CM


def resolve_mca_length_cm(ga_weeks: float) -> float:
	if ga_weeks < 32.0:
		return PRE32_MCA_LENGTH_CM
	return DEFAULT_MCA_LENGTH_CM


def _radius_from_resistance(length_cm: float, resistance_model_units: float, viscosity_pa_s: float, vessel_count_factor: float) -> float:
	mu_poise = viscosity_pa_s * 10.0
	resistance_cgs = resistance_model_units * 1333.2
	return ((vessel_count_factor * mu_poise * length_cm) / (math.pi * resistance_cgs)) ** 0.25


def _radius_from_inertance(length_cm: float, inertance_model_units: float, density_g_cm3: float = 1.06) -> float:
	inertance_cgs = inertance_model_units * 133320.0
	return math.sqrt((density_g_cm3 * length_cm) / (math.pi * inertance_cgs))


def _area_radius_cm(area_cm2: float) -> float:
	if area_cm2 <= 0:
		raise ValueError("area_cm2 must be positive.")
	return math.sqrt(area_cm2 / math.pi)


def build_model_solver() -> ModelSolver:
	wrapper = LibcellMLWrapper.createFromCellML(
		str(MODEL_PATH),
		sundials_include_path=str(SUNDIALS_INCLUDE),
		sundials_lib_path=str(SUNDIALS_LIB),
	)
	return ModelSolver(wrapper=wrapper)


def run_baseline(model: ModelSolver, t_final: float) -> None:
	model.resetStatesAndConstants()
	model.solve(tFinal=t_final)


def compute_ua_radius_cm(
	ga_weeks: float,
	*,
	is_iugr: bool = False,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
) -> float:
	"""Return the umbilical-artery radius in cm for a gestational-age scenario."""
	working_model = model if model is not None else build_model_solver()
	if model is None:
		run_baseline(working_model, t_final=t_final)

	resistance_value, resistance_name = _find_constant(working_model, UA_RESISTANCE_CANDIDATES)
	if resistance_value is None or resistance_name is None:
		raise ValueError("UA resistance constant is not exposed by the model.")

	viscosity_pa_s = resolve_ua_blood_viscosity_pa_s(ga_weeks, is_iugr=is_iugr)
	length_cm = resolve_ua_length_cm(ga_weeks)
	return _radius_from_resistance(
		length_cm=length_cm,
		resistance_model_units=resistance_value,
		viscosity_pa_s=viscosity_pa_s,
		vessel_count_factor=4.0,
	)


def compute_ua_diameter_cm(
	ga_weeks: float,
	*,
	is_iugr: bool = False,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
) -> float:
	return 2.0 * compute_ua_radius_cm(
		ga_weeks,
		is_iugr=is_iugr,
		model=model,
		t_final=t_final,
	)


def _resolve_mca_side_names(side: str) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
	if side == "left":
		return (MCA_RESISTANCE_CANDIDATES[0], MCA_CAPACITANCE_CANDIDATES[0], MCA_INERTANCE_CANDIDATES[0])
	if side == "right":
		return (MCA_RESISTANCE_CANDIDATES[1], MCA_CAPACITANCE_CANDIDATES[1], MCA_INERTANCE_CANDIDATES[1])
	raise ValueError("side must be 'left' or 'right' when resolving branch-specific MCA constants")


def _compute_mca_branch_radius_result(
	ga_weeks: float,
	*,
	is_iugr: bool,
	side: str,
	model: ModelSolver,
) -> MCARadiusResult:
	resistance_name, capacitance_name, inertance_name = _resolve_mca_side_names(side)
	resistance_value, resolved_resistance_name = _find_constant(model, (resistance_name,))
	capacitance_value, resolved_capacitance_name = _find_constant(model, (capacitance_name,))
	inertance_value, resolved_inertance_name = _find_constant(model, (inertance_name,))
	if resistance_value is None or resolved_resistance_name is None:
		raise ValueError("MCA resistance constant is not exposed by the model.")

	viscosity_pa_s = resolve_mca_blood_viscosity_pa_s(ga_weeks, is_iugr=is_iugr)
	length_cm = resolve_mca_length_cm(ga_weeks)
	radius_from_resistance_cm = _radius_from_resistance(
		length_cm=length_cm,
		resistance_model_units=resistance_value,
		viscosity_pa_s=viscosity_pa_s,
		vessel_count_factor=8.0,
	)
	radius_from_inertance_cm = (
		radius_from_resistance_cm
		if inertance_value is None
		else _radius_from_inertance(length_cm, inertance_value)
	)
	rc_time_constant = None
	if capacitance_value is not None:
		rc_time_constant = resistance_value * capacitance_value

	return MCARadiusResult(
		ga_weeks=float(ga_weeks),
		is_iugr=bool(is_iugr),
		side=side,
		viscosity_pa_s=float(viscosity_pa_s),
		length_cm=float(length_cm),
		resistance_name=resolved_resistance_name,
		resistance_value=float(resistance_value),
		capacitance_name=resolved_capacitance_name,
		capacitance_value=None if capacitance_value is None else float(capacitance_value),
		inertance_name=resolved_inertance_name,
		inertance_value=None if inertance_value is None else float(inertance_value),
		radius_from_resistance_cm=float(radius_from_resistance_cm),
		radius_from_inertance_cm=float(radius_from_inertance_cm),
		radius_cm=float(radius_from_resistance_cm),
		rc_time_constant=rc_time_constant,
	)


def compute_mca_radius_result(
	ga_weeks: float,
	*,
	is_iugr: bool = False,
	side: str = "mean",
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
) -> MCARadiusResult:
	"""Return MCA proxy radius details using resistance radius as primary."""
	working_model = model if model is not None else build_model_solver()
	if model is None:
		run_baseline(working_model, t_final=t_final)

	if side == "mean":
		left_result = _compute_mca_branch_radius_result(ga_weeks, is_iugr=is_iugr, side="left", model=working_model)
		right_result = _compute_mca_branch_radius_result(ga_weeks, is_iugr=is_iugr, side="right", model=working_model)
		return MCARadiusResult(
			ga_weeks=float(ga_weeks),
			is_iugr=bool(is_iugr),
			side="mean",
			viscosity_pa_s=left_result.viscosity_pa_s,
			length_cm=left_result.length_cm,
			resistance_name=left_result.resistance_name,
			resistance_value=0.5 * (left_result.resistance_value + right_result.resistance_value),
			capacitance_name=left_result.capacitance_name,
			capacitance_value=None if left_result.capacitance_value is None or right_result.capacitance_value is None else 0.5 * (left_result.capacitance_value + right_result.capacitance_value),
			inertance_name=left_result.inertance_name,
			inertance_value=None if left_result.inertance_value is None or right_result.inertance_value is None else 0.5 * (left_result.inertance_value + right_result.inertance_value),
			radius_from_resistance_cm=0.5 * (left_result.radius_from_resistance_cm + right_result.radius_from_resistance_cm),
			radius_from_inertance_cm=0.5 * (left_result.radius_from_inertance_cm + right_result.radius_from_inertance_cm),
			radius_cm=0.5 * (left_result.radius_cm + right_result.radius_cm),
			rc_time_constant=None if left_result.rc_time_constant is None or right_result.rc_time_constant is None else 0.5 * (left_result.rc_time_constant + right_result.rc_time_constant),
		)

	return _compute_mca_branch_radius_result(ga_weeks, is_iugr=is_iugr, side=side, model=working_model)


def compute_mca_radius_cm(
	ga_weeks: float,
	*,
	is_iugr: bool = False,
	side: str = "mean",
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
) -> float:
	"""Return the resistance-derived MCA proxy radius in cm."""
	return compute_mca_radius_result(
		ga_weeks,
		is_iugr=is_iugr,
		side=side,
		model=model,
		t_final=t_final,
	).radius_cm


def compute_mca_diameter_cm(
	ga_weeks: float,
	*,
	is_iugr: bool = False,
	side: str = "mean",
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
) -> float:
	return 2.0 * compute_mca_radius_cm(
		ga_weeks,
		is_iugr=is_iugr,
		side=side,
		model=model,
		t_final=t_final,
	)


def compute_dv_radius_result(
	*,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	effective_area_factor: float = DV_EFFECTIVE_AREA_FACTOR,
	use_ga_scaling: bool = True,
) -> DVRadiusResult:
	"""Return fixed DV effective-orifice radius from Adv with optional GA scaling.

	By default (`use_ga_scaling=True`) the computed effective area will be the
	maximum of `effective_area_factor * Adv` and a gestational-age informed
	target area. This prevents unrealistically small effective orifices for the
	DV in older fetuses while remaining backwards-compatible when `ga_weeks` is
	not supplied.
	"""
	working_model = model if model is not None else build_model_solver()
	if model is None:
		run_baseline(working_model, t_final=t_final)

	area_value, area_name = _find_constant(working_model, DV_AREA_CANDIDATES)
	if area_value is None or area_name is None:
		raise ValueError("DV area constant Adv is not exposed by the model.")
	raw_effective_area_cm2 = float(effective_area_factor) * float(area_value)
	# Optionally apply GA-informed lower bound on effective area to avoid
	# unrealistically small cross-sections that produce very large velocities.
	effective_area_cm2 = raw_effective_area_cm2
	if use_ga_scaling:
		ga_area = _ga_based_dv_area_cm2(ga_weeks)
		if ga_area is not None:
			# Use the larger (more conservative) area between the model-derived
			# effective area and the GA-based anatomical target.
			effective_area_cm2 = max(raw_effective_area_cm2, ga_area)
	radius_cm = _area_radius_cm(effective_area_cm2)
	return DVRadiusResult(
		area_name=area_name,
		area_cm2=float(area_value),
		effective_area_factor=float(effective_area_factor),
		effective_area_cm2=effective_area_cm2,
		radius_cm=radius_cm,
		diameter_cm=2.0 * radius_cm,
	)


def compute_dv_radius_cm(
	*,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	effective_area_factor: float = DV_EFFECTIVE_AREA_FACTOR,
	use_ga_scaling: bool = True,
) -> float:
	return compute_dv_radius_result(
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		is_iugr=is_iugr,
		effective_area_factor=effective_area_factor,
		use_ga_scaling=use_ga_scaling,
	).radius_cm


def compute_dv_diameter_cm(
	*,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	effective_area_factor: float = DV_EFFECTIVE_AREA_FACTOR,
	use_ga_scaling: bool = True,
) -> float:
	return 2.0 * compute_dv_radius_cm(
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		is_iugr=is_iugr,
		effective_area_factor=effective_area_factor,
		use_ga_scaling=use_ga_scaling,
	)


def _canonical_aorta_segment(segment: str) -> str:
	key = segment.strip().lower()
	seen = set()
	while True:
		if key not in AORTA_SEGMENTS:
			raise ValueError(f"Unsupported aortic segment '{segment}'.")
		if key in seen:
			raise ValueError(f"Circular aortic segment alias for '{segment}'.")
		seen.add(key)
		alias_for = AORTA_SEGMENTS[key].get("alias_for")
		if not alias_for:
			return key
		key = str(alias_for)


def _resolve_aorta_viscosity_pa_s(
	ga_weeks: Optional[float],
	is_iugr: bool,
	viscosity_pa_s: Optional[float],
) -> float:
	if viscosity_pa_s is not None:
		return float(viscosity_pa_s)
	ga = DEFAULT_MODEL_GA_WEEKS if ga_weeks is None else float(ga_weeks)
	return resolve_aorta_blood_viscosity_pa_s(ga, is_iugr=is_iugr)


def compute_aorta_radius_result(
	segment: str = "ao2",
	*,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	viscosity_pa_s: Optional[float] = None,
) -> AortaRadiusResult:
	"""Return a segment-specific aortic radius for Doppler conversion.

	For AA/AAA/DAA/AI this uses the implicit R-L consistency length from the
	diagnostic sweep and recomputes the radius from the current resistance.
	For AO2, the model has no segment inertance/length, so the abdominal Ao
	Doppler conversion uses the explicit aortic valve area Aao as a stable
	area proxy rather than inventing a length.
	"""
	working_model = model if model is not None else build_model_solver()
	if model is None:
		run_baseline(working_model, t_final=t_final)

	viscosity_pa_s = _resolve_aorta_viscosity_pa_s(ga_weeks, is_iugr, viscosity_pa_s)

	key = _canonical_aorta_segment(segment)
	config = AORTA_SEGMENTS[key]
	resistance_name = config.get("resistance")
	capacitance_name = config.get("capacitance")
	inertance_name = config.get("inertance")
	area_param = config.get("diameter_area_param")

	r_val = c_val = l_val = area_val = None
	r_resolved = c_resolved = l_resolved = area_resolved = None
	if resistance_name:
		r_val, r_resolved = _find_constant(working_model, (("Parameters", str(resistance_name)),))
	if capacitance_name:
		c_val, c_resolved = _find_constant(working_model, (("Parameters", str(capacitance_name)),))
	if inertance_name:
		l_val, l_resolved = _find_constant(working_model, (("Parameters", str(inertance_name)),))
	if area_param:
		area_val, area_resolved = _find_constant(working_model, (("Parameters", str(area_param)),))

	length_cm = config.get("implicit_length_cm")
	if key == "ao2":
		if area_val is None:
			raise ValueError("AO2 radius requires area proxy Aao.")
		radius_cm = _area_radius_cm(float(area_val))
		method = "area_proxy_Aao_for_descending_Ao"
	else:
		if r_val is None or length_cm is None:
			raise ValueError(f"Aortic segment '{segment}' requires resistance and implicit length.")
		radius_cm = _radius_from_resistance(float(length_cm), float(r_val), viscosity_pa_s, vessel_count_factor=8.0)
		method = "resistance_from_implicit_RL_length"

	rc_time_constant = None
	if r_val is not None and c_val is not None:
		rc_time_constant = float(r_val) * float(c_val)

	return AortaRadiusResult(
		segment=key,
		label=str(config["label"]),
		component=str(config["component"]),
		method=method,
		viscosity_pa_s=float(viscosity_pa_s),
		length_cm=None if length_cm is None else float(length_cm),
		resistance_name=r_resolved,
		resistance_value=None if r_val is None else float(r_val),
		capacitance_name=c_resolved,
		capacitance_value=None if c_val is None else float(c_val),
		inertance_name=l_resolved,
		inertance_value=None if l_val is None else float(l_val),
		area_name=area_resolved,
		area_value_cm2=None if area_val is None else float(area_val),
		radius_cm=float(radius_cm),
		diameter_cm=float(2.0 * radius_cm),
		rc_time_constant=rc_time_constant,
	)


def compute_aorta_radius_cm(
	segment: str = "ao2",
	*,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	viscosity_pa_s: Optional[float] = None,
) -> float:
	return compute_aorta_radius_result(
		segment,
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		is_iugr=is_iugr,
		viscosity_pa_s=viscosity_pa_s,
	).radius_cm


def compute_aorta_diameter_cm(
	segment: str = "ao2",
	*,
	model: Optional[ModelSolver] = None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	viscosity_pa_s: Optional[float] = None,
) -> float:
	return 2.0 * compute_aorta_radius_cm(
		segment,
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		is_iugr=is_iugr,
		viscosity_pa_s=viscosity_pa_s,
	)


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Compute a Doppler-conversion vessel radius from the fetal model.")
	parser.add_argument("--vessel", choices=("ua", "mca", "dv", "aorta"), default="ua", help="Vessel radius to compute (default: ua).")
	parser.add_argument("--ga-weeks", type=float, required=True, help="Gestational age in weeks.")
	parser.add_argument("--iugr", action="store_true", help="Apply IUGR vessel-specific viscosity scaling vs the healthy continuous law.")
	parser.add_argument("--side", choices=("left", "right", "mean"), default="mean", help="MCA proxy side to use when --vessel mca.")
	parser.add_argument("--aorta-segment", choices=tuple(sorted(AORTA_SEGMENTS)), default="ao2", help="Aortic segment when --vessel aorta.")
	parser.add_argument("--t-final", type=float, default=20.0, help="Optional baseline solve horizon in seconds.")
	parser.add_argument("--sundials-include", type=Path, default=SUNDIALS_INCLUDE, help="SUNDIALS include directory.")
	parser.add_argument("--sundials-lib", type=Path, default=SUNDIALS_LIB, help="SUNDIALS library directory.")
	return parser


def run(args: argparse.Namespace) -> int:
	global SUNDIALS_INCLUDE, SUNDIALS_LIB
	SUNDIALS_INCLUDE = Path(args.sundials_include)
	SUNDIALS_LIB = Path(args.sundials_lib)

	print(f"Model: {MODEL_PATH}")
	if args.vessel == "mca":
		result = compute_mca_radius_result(args.ga_weeks, is_iugr=args.iugr, side=args.side, t_final=args.t_final)
		print(f"GA={result.ga_weeks:.3f} weeks, iugr={result.is_iugr}, vessel=MCA, side={result.side}")
		print(f"Selected blood viscosity: {result.viscosity_pa_s:.6g} Pa·s")
		print(f"Selected MCA length: {result.length_cm:.6g} cm")
		print(f"Selected resistance: {result.resistance_name[0]}.{result.resistance_name[1]} = {result.resistance_value:.6g}")
		if result.capacitance_name is not None and result.capacitance_value is not None:
			print(f"Selected capacitance: {result.capacitance_name[0]}.{result.capacitance_name[1]} = {result.capacitance_value:.6g}")
		if result.inertance_name is not None and result.inertance_value is not None:
			print(f"Selected inertance: {result.inertance_name[0]}.{result.inertance_name[1]} = {result.inertance_value:.6g}")
		print(f"Radius from resistance: {result.radius_from_resistance_cm:.6g} cm")
		print(f"Radius from inertance: {result.radius_from_inertance_cm:.6g} cm")
		if result.rc_time_constant is not None:
			print(f"RC time constant: {result.rc_time_constant:.6g}")
		print(f"Computed MCA radius: {result.radius_cm:.6g} cm")
	elif args.vessel == "dv":
		result = compute_dv_radius_result(
			ga_weeks=args.ga_weeks,
			is_iugr=args.iugr,
			t_final=args.t_final,
			use_ga_scaling=True,
		)
		print(f"GA={args.ga_weeks:.3f} weeks, iugr={args.iugr}, vessel=DV")
		print(f"Area parameter: {result.area_name[0]}.{result.area_name[1]} = {result.area_cm2:.6g} cm2")
		print(f"Effective area factor: {result.effective_area_factor:.6g}")
		print(f"Effective DV area: {result.effective_area_cm2:.6g} cm2")
		print(f"Computed DV radius: {result.radius_cm:.6g} cm")
		print(f"Computed DV diameter: {result.diameter_cm:.6g} cm")
	elif args.vessel == "aorta":
		result = compute_aorta_radius_result(
			args.aorta_segment,
			t_final=args.t_final,
			ga_weeks=args.ga_weeks,
			is_iugr=args.iugr,
		)
		print(f"Selected blood viscosity: {result.viscosity_pa_s:.6g} Pa·s")
		print(f"GA={args.ga_weeks:.3f} weeks, iugr={args.iugr}, vessel=Aorta, segment={result.segment}")
		print(f"Component: {result.component} ({result.label})")
		print(f"Method: {result.method}")
		if result.length_cm is not None:
			print(f"Implicit length: {result.length_cm:.6g} cm")
		if result.resistance_name is not None and result.resistance_value is not None:
			print(f"Resistance: {result.resistance_name[0]}.{result.resistance_name[1]} = {result.resistance_value:.6g}")
		if result.capacitance_name is not None and result.capacitance_value is not None:
			print(f"Capacitance: {result.capacitance_name[0]}.{result.capacitance_name[1]} = {result.capacitance_value:.6g}")
		if result.inertance_name is not None and result.inertance_value is not None:
			print(f"Inertance: {result.inertance_name[0]}.{result.inertance_name[1]} = {result.inertance_value:.6g}")
		if result.area_name is not None and result.area_value_cm2 is not None:
			print(f"Area proxy: {result.area_name[0]}.{result.area_name[1]} = {result.area_value_cm2:.6g} cm2")
		if result.rc_time_constant is not None:
			print(f"RC time constant: {result.rc_time_constant:.6g}")
		print(f"Computed aortic radius: {result.radius_cm:.6g} cm")
		print(f"Computed aortic diameter: {result.diameter_cm:.6g} cm")
	else:
		radius_cm = compute_ua_radius_cm(args.ga_weeks, is_iugr=args.iugr, t_final=args.t_final)
		viscosity_pa_s = resolve_ua_blood_viscosity_pa_s(args.ga_weeks, is_iugr=args.iugr)
		length_cm = resolve_ua_length_cm(args.ga_weeks)
		print(f"GA={args.ga_weeks:.3f} weeks, iugr={args.iugr}, vessel=UA")
		print(f"Selected blood viscosity: {viscosity_pa_s:.6g} Pa·s")
		print(f"Selected UA length: {length_cm:.6g} cm")
		print(f"Computed UA radius: {radius_cm:.6g} cm")

	return 0


def main() -> int:
	args = build_parser().parse_args()
	return run(args)


if __name__ == "__main__":
	raise SystemExit(main())
