"""Vessel radius API for Doppler velocity conversion.

Primary methodology: anatomical GA polynomials from Read_results_Jan.ipynb.
When estimated fetal weight (EFW) is available, an effective anatomical GA is
derived via the Gallivan growth inversion and used instead of chronological GA.

Ductus venosus still uses the legacy model-area helper (no notebook formula);
see compute_radius_legacy.py for the previous Poiseuille/resistance approach.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "model_fetal_36" / "Main.cellml"
SUNDIALS_INCLUDE = PROJECT_ROOT / "include"
SUNDIALS_LIB = PROJECT_ROOT / "lib"

if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from Optimization.anatomical_radius import (  # noqa: E402
	AORTA_SEGMENT_RADIUS_ATTR,
	AnatomicalRadiiCm,
	compute_anatomical_radii_cm,
	get_effective_ga_from_efw,
	resolve_anatomical_ga_weeks,
)
from Optimization.blood_viscosity import (  # noqa: E402
	resolve_aorta_blood_viscosity_pa_s,
	resolve_mca_blood_viscosity_pa_s,
	resolve_ua_blood_viscosity_pa_s,
)
# Aortic segment aliases (no libcellml dependency)
AORTA_SEGMENTS = {
	"aa": {"label": "ascending_aorta", "component": "AA_RCL"},
	"lvo": {"alias_for": "aa"},
	"aaa": {"label": "proximal_arch", "component": "AAA_RCL"},
	"daa": {"label": "distal_arch", "component": "DAA_RCL"},
	"ai": {"label": "aortic_isthmus", "component": "AI_RCL"},
	"isthmus": {"alias_for": "ai"},
	"ao": {"alias_for": "ao2"},
	"ao2": {"label": "descending_abdominal_aorta", "component": "AO2_RCL"},
	"descending": {"alias_for": "ao2"},
}

DV_EFFECTIVE_AREA_FACTOR = 1.0

# Re-export legacy aliases used by tests / docs
UA_RESISTANCE_CANDIDATES = (
	("Parameters", "Rua"),
	("Parameters", "R_L_ub"),
)
MCA_RESISTANCE_CANDIDATES = (
	("Parameters", "R_L_ICA"),
	("Parameters", "R_R_ICA"),
)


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
	ga_weeks_used: float
	ga_source: str
	efw_grams: Optional[float]


@dataclass(frozen=True)
class MCARadiusResult:
	ga_weeks: float
	ga_weeks_chronological: Optional[float]
	ga_source: str
	efw_grams: Optional[float]
	is_iugr: bool
	side: str
	viscosity_pa_s: float
	length_cm: Optional[float]
	resistance_name: Optional[tuple[str, str]]
	resistance_value: Optional[float]
	capacitance_name: Optional[tuple[str, str]]
	capacitance_value: Optional[float]
	inertance_name: Optional[tuple[str, str]]
	inertance_value: Optional[float]
	radius_from_resistance_cm: float
	radius_from_inertance_cm: float
	radius_cm: float
	rc_time_constant: Optional[float]
	method: str


def _import_legacy():
	from Optimization import compute_radius_legacy as legacy

	return legacy


def build_model_solver():
	return _import_legacy().build_model_solver()


def run_baseline(model, t_final: float) -> None:
	return _import_legacy().run_baseline(model, t_final=t_final)


def compute_dv_radius_result(
	*,
	model=None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	effective_area_factor: float = DV_EFFECTIVE_AREA_FACTOR,
	use_ga_scaling: bool = True,
):
	"""DV radius from legacy model Adv area (no notebook anatomical formula)."""
	return _import_legacy().compute_dv_radius_result(
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		is_iugr=is_iugr,
		effective_area_factor=effective_area_factor,
		use_ga_scaling=use_ga_scaling,
	)


def compute_dv_radius_cm(
	*,
	model=None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	effective_area_factor: float = DV_EFFECTIVE_AREA_FACTOR,
	use_ga_scaling: bool = True,
) -> float:
	return _import_legacy().compute_dv_radius_cm(
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		is_iugr=is_iugr,
		effective_area_factor=effective_area_factor,
		use_ga_scaling=use_ga_scaling,
	)


def compute_dv_diameter_cm(
	*,
	model=None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	is_iugr: bool = False,
	effective_area_factor: float = DV_EFFECTIVE_AREA_FACTOR,
	use_ga_scaling: bool = True,
) -> float:
	return _import_legacy().compute_dv_diameter_cm(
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


def _load_anatomical_radii(
	ga_weeks: Optional[float],
	efw_grams: Optional[float],
) -> AnatomicalRadiiCm:
	return compute_anatomical_radii_cm(ga_weeks, efw_grams=efw_grams)


def compute_ua_radius_cm(
	ga_weeks: float,
	*,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	model=None,
	t_final: float = 20.0,
) -> float:
	"""Umbilical artery radius (cm) from anatomical GA/EFW polynomial."""
	_ = is_iugr, model, t_final
	radii = _load_anatomical_radii(ga_weeks, efw_grams)
	return float(radii.r_ua)


def compute_ua_diameter_cm(
	ga_weeks: float,
	*,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	model=None,
	t_final: float = 20.0,
) -> float:
	return 2.0 * compute_ua_radius_cm(
		ga_weeks,
		efw_grams=efw_grams,
		is_iugr=is_iugr,
		model=model,
		t_final=t_final,
	)


def compute_mca_radius_result(
	ga_weeks: float,
	*,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	side: str = "mean",
	model=None,
	t_final: float = 20.0,
) -> MCARadiusResult:
	"""MCA proxy radius from anatomical polynomial (same formula as renal artery proxy)."""
	_ = side, model, t_final
	radii = _load_anatomical_radii(ga_weeks, efw_grams)
	ga_used = radii.ga_weeks_used
	radius_cm = float(radii.r_MCA)
	viscosity_pa_s = resolve_mca_blood_viscosity_pa_s(ga_used, is_iugr=is_iugr)

	return MCARadiusResult(
		ga_weeks=ga_used,
		ga_weeks_chronological=radii.ga_weeks_chronological,
		ga_source=radii.ga_source,
		efw_grams=radii.efw_grams,
		is_iugr=bool(is_iugr),
		side=side,
		viscosity_pa_s=float(viscosity_pa_s),
		length_cm=None,
		resistance_name=None,
		resistance_value=None,
		capacitance_name=None,
		capacitance_value=None,
		inertance_name=None,
		inertance_value=None,
		radius_from_resistance_cm=radius_cm,
		radius_from_inertance_cm=radius_cm,
		radius_cm=radius_cm,
		rc_time_constant=None,
		method="anatomical_ga_polynomial",
	)


def compute_mca_radius_cm(
	ga_weeks: float,
	*,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	side: str = "mean",
	model=None,
	t_final: float = 20.0,
) -> float:
	return compute_mca_radius_result(
		ga_weeks,
		efw_grams=efw_grams,
		is_iugr=is_iugr,
		side=side,
		model=model,
		t_final=t_final,
	).radius_cm


def compute_mca_diameter_cm(
	ga_weeks: float,
	*,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	side: str = "mean",
	model=None,
	t_final: float = 20.0,
) -> float:
	return 2.0 * compute_mca_radius_cm(
		ga_weeks,
		efw_grams=efw_grams,
		is_iugr=is_iugr,
		side=side,
		model=model,
		t_final=t_final,
	)


def compute_aorta_radius_result(
	segment: str = "ao2",
	*,
	model=None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	viscosity_pa_s: Optional[float] = None,
) -> AortaRadiusResult:
	"""Segment-specific aortic radius from anatomical polynomials."""
	_ = model, t_final
	radii = _load_anatomical_radii(ga_weeks, efw_grams)
	ga_used = radii.ga_weeks_used
	key = _canonical_aorta_segment(segment)
	config = AORTA_SEGMENTS[key]

	attr = AORTA_SEGMENT_RADIUS_ATTR.get(key)
	if attr is None:
		raise ValueError(f"No anatomical radius mapping for aortic segment '{segment}'.")
	radius_cm = float(getattr(radii, attr))

	if viscosity_pa_s is None:
		viscosity_pa_s = resolve_aorta_blood_viscosity_pa_s(ga_used, is_iugr=is_iugr)
	else:
		viscosity_pa_s = float(viscosity_pa_s)

	method = f"anatomical_ga_polynomial_{attr}"
	if radii.ga_source == "efw":
		method = f"anatomical_efw_derived_ga_{attr}"

	label = str(config.get("label", key))
	component = str(config.get("component", key))

	return AortaRadiusResult(
		segment=key,
		label=label,
		component=component,
		method=method,
		viscosity_pa_s=float(viscosity_pa_s),
		length_cm=None,
		resistance_name=None,
		resistance_value=None,
		capacitance_name=None,
		capacitance_value=None,
		inertance_name=None,
		inertance_value=None,
		area_name=None,
		area_value_cm2=None,
		radius_cm=radius_cm,
		diameter_cm=2.0 * radius_cm,
		rc_time_constant=None,
		ga_weeks_used=ga_used,
		ga_source=radii.ga_source,
		efw_grams=radii.efw_grams,
	)


def compute_aorta_radius_cm(
	segment: str = "ao2",
	*,
	model=None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	viscosity_pa_s: Optional[float] = None,
) -> float:
	return compute_aorta_radius_result(
		segment,
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		efw_grams=efw_grams,
		is_iugr=is_iugr,
		viscosity_pa_s=viscosity_pa_s,
	).radius_cm


def compute_aorta_diameter_cm(
	segment: str = "ao2",
	*,
	model=None,
	t_final: float = 20.0,
	ga_weeks: Optional[float] = None,
	efw_grams: Optional[float] = None,
	is_iugr: bool = False,
	viscosity_pa_s: Optional[float] = None,
) -> float:
	return 2.0 * compute_aorta_radius_cm(
		segment,
		model=model,
		t_final=t_final,
		ga_weeks=ga_weeks,
		efw_grams=efw_grams,
		is_iugr=is_iugr,
		viscosity_pa_s=viscosity_pa_s,
	)


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description="Compute anatomical vessel radii for Doppler conversion."
	)
	parser.add_argument(
		"--vessel",
		choices=("ua", "mca", "dv", "aorta"),
		default="ua",
		help="Vessel radius to compute (default: ua).",
	)
	parser.add_argument("--ga-weeks", type=float, default=None, help="Chronological gestational age in weeks.")
	parser.add_argument(
		"--efw-grams",
		type=float,
		default=None,
		help="Estimated fetal weight in grams (overrides GA for anatomical radii).",
	)
	parser.add_argument(
		"--iugr",
		action="store_true",
		help="IUGR flag (viscosity only; anatomical radii use effective GA).",
	)
	parser.add_argument(
		"--side",
		choices=("left", "right", "mean"),
		default="mean",
		help="MCA side label (anatomical radius is branch-agnostic).",
	)
	parser.add_argument(
		"--aorta-segment",
		choices=tuple(sorted(AORTA_SEGMENTS)),
		default="ao2",
		help="Aortic segment when --vessel aorta.",
	)
	parser.add_argument("--t-final", type=float, default=20.0, help="Baseline solve horizon for DV (legacy).")
	parser.add_argument("--sundials-include", type=Path, default=SUNDIALS_INCLUDE)
	parser.add_argument("--sundials-lib", type=Path, default=SUNDIALS_LIB)
	return parser


def run(args: argparse.Namespace) -> int:
	if args.ga_weeks is None and args.efw_grams is None:
		raise SystemExit("Provide --ga-weeks and/or --efw-grams.")

	ga_weeks = args.ga_weeks
	efw_grams = args.efw_grams
	ga_used = resolve_anatomical_ga_weeks(ga_weeks, efw_grams=efw_grams)

	print(f"Chronological GA: {ga_weeks if ga_weeks is not None else 'n/a'} weeks")
	print(f"EFW: {efw_grams if efw_grams is not None else 'n/a'} g")
	print(f"Effective anatomical GA: {ga_used:.3f} weeks")

	if args.vessel == "mca":
		result = compute_mca_radius_result(
			ga_weeks if ga_weeks is not None else ga_used,
			efw_grams=efw_grams,
			is_iugr=args.iugr,
			side=args.side,
			t_final=args.t_final,
		)
		print(f"Method: {result.method}, GA source: {result.ga_source}")
		print(f"Blood viscosity: {result.viscosity_pa_s:.6g} Pa·s")
		print(f"Computed MCA radius: {result.radius_cm:.6g} cm")
	elif args.vessel == "dv":
		print("DV uses legacy model Adv area (see compute_radius_legacy.py).")
		result = compute_dv_radius_result(
			ga_weeks=ga_used,
			is_iugr=args.iugr,
			t_final=args.t_final,
			use_ga_scaling=True,
		)
		print(f"Area parameter: {result.area_name[0]}.{result.area_name[1]} = {result.area_cm2:.6g} cm2")
		print(f"Effective DV area: {result.effective_area_cm2:.6g} cm2")
		print(f"Computed DV radius: {result.radius_cm:.6g} cm")
	elif args.vessel == "aorta":
		result = compute_aorta_radius_result(
			args.aorta_segment,
			ga_weeks=ga_weeks,
			efw_grams=efw_grams,
			is_iugr=args.iugr,
		)
		print(f"Segment: {result.segment} ({result.label})")
		print(f"Method: {result.method}")
		print(f"Blood viscosity: {result.viscosity_pa_s:.6g} Pa·s")
		print(f"Computed aortic radius: {result.radius_cm:.6g} cm")
	else:
		radius_cm = compute_ua_radius_cm(
			ga_weeks if ga_weeks is not None else ga_used,
			efw_grams=efw_grams,
			is_iugr=args.iugr,
		)
		viscosity_pa_s = resolve_ua_blood_viscosity_pa_s(ga_used, is_iugr=args.iugr)
		print(f"Blood viscosity: {viscosity_pa_s:.6g} Pa·s")
		print(f"Computed UA radius: {radius_cm:.6g} cm")

	return 0


def main() -> int:
	args = build_parser().parse_args()
	return run(args)


if __name__ == "__main__":
	raise SystemExit(main())
