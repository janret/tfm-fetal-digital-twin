"""Aortic segment radius experiments.

The fetal model exposes RCL parameters for aortic arch segments but does not
expose anatomical segment lengths. This script reports the available R/C/L
parameters and performs length-sweep and R-L consistency checks.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = SCRIPT_DIR / "aorta_radius_test.log"

if str(SCRIPT_DIR) not in sys.path:
	sys.path.insert(0, str(SCRIPT_DIR))

import compute_radius_legacy as radius_api  # noqa: E402


DEFAULT_LENGTHS_CM = (0.5, 1.0, 1.5, 2.0, 3.0)
DEFAULT_VISCOSITY_PA_S = 0.0040
DEFAULT_DENSITY_G_CM3 = 1.06


@dataclass(frozen=True)
class AorticSegment:
	label: str
	component: str
	r_name: str
	c_name: str
	l_name: str
	bhere_name: str | None = None
	bprox_name: str | None = None


AORTIC_SEGMENTS = (
	AorticSegment("ascending_aorta", "AA_RCL", "Raa", "Caa", "Laa"),
	AorticSegment("proximal_arch", "AAA_RCL", "RaAoA", "CaAoA", "LaAoA"),
	AorticSegment("distal_arch", "DAA_RCL", "RdAoA", "CdAoA", "LdAoA"),
	AorticSegment("aortic_isthmus", "AI_RCL", "Risthm", "Cisthm", "Listhm", "Bisthm", "BdAoA"),
)


class Tee:
	def __init__(self, *streams):
		self.streams = streams

	def write(self, data: str) -> int:
		for stream in self.streams:
			stream.write(data)
		return len(data)

	def flush(self) -> None:
		for stream in self.streams:
			stream.flush()


def _constant(model, name: str) -> float:
	return float(model.getConstant("Parameters", name))


def _radius_from_resistance(length_cm: float, resistance_model_units: float, viscosity_pa_s: float) -> float:
	mu_poise = viscosity_pa_s * 10.0
	resistance_cgs = resistance_model_units * 1333.2
	return ((8.0 * mu_poise * length_cm) / (math.pi * resistance_cgs)) ** 0.25


def _radius_from_inertance(length_cm: float, inertance_model_units: float, density_g_cm3: float) -> float:
	inertance_cgs = inertance_model_units * 133320.0
	return math.sqrt((density_g_cm3 * length_cm) / (math.pi * inertance_cgs))


def _rl_consistent_length_cm(resistance_model_units: float, inertance_model_units: float, viscosity_pa_s: float, density_g_cm3: float) -> float:
	mu_poise = viscosity_pa_s * 10.0
	resistance_cgs = resistance_model_units * 1333.2
	inertance_cgs = inertance_model_units * 133320.0
	return (8.0 * mu_poise * math.pi * inertance_cgs**2) / (resistance_cgs * density_g_cm3**2)


def _fmt(value: float) -> str:
	return f"{value:.6g}"


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Run aortic RCL radius consistency experiments.")
	parser.add_argument("--lengths-cm", type=float, nargs="+", default=list(DEFAULT_LENGTHS_CM), help="Candidate aortic segment lengths in cm.")
	parser.add_argument("--mu-pa-s", type=float, default=DEFAULT_VISCOSITY_PA_S, help="Blood viscosity in Pa*s.")
	parser.add_argument("--rho-g-cm3", type=float, default=DEFAULT_DENSITY_G_CM3, help="Blood density in g/cm3.")
	parser.add_argument("--sundials-include", type=Path, default=radius_api.SUNDIALS_INCLUDE, help="SUNDIALS include directory.")
	parser.add_argument("--sundials-lib", type=Path, default=radius_api.SUNDIALS_LIB, help="SUNDIALS library directory.")
	parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH, help=f"Path to save run output (default: {DEFAULT_LOG_PATH}).")
	return parser


def _run(args: argparse.Namespace) -> int:
	radius_api.SUNDIALS_INCLUDE = Path(args.sundials_include)
	radius_api.SUNDIALS_LIB = Path(args.sundials_lib)
	model = radius_api.build_model_solver()

	print("Aortic RCL radius experiment")
	print(f"Model: {radius_api.MODEL_PATH}")
	print("")
	print("Model topology found:")
	print("  AA_RCL  -> ascending aorta, regular RCL: Raa, Caa, Laa")
	print("  AAA_RCL -> proximal aortic arch, regular RCL: RaAoA, CaAoA, LaAoA")
	print("  DAA_RCL -> distal aortic arch, regular RCL: RdAoA, CdAoA, LdAoA")
	print("  AI_RCL  -> aortic isthmus, nonlinear RCL: Risthm, Cisthm, Listhm, Bisthm, BdAoA")
	print("  AO2_RCL -> descending aorta bed uses Rdaao, Cao2, and Lfoo; no usable segment inertance.")
	print("")
	print("Length information:")
	print("  No explicit anatomical aortic segment lengths were found in model_fetal_36.")
	print("  Therefore radii below are length-sweep and R-L consistency diagnostics.")
	print("")
	print(f"Using mu={_fmt(args.mu_pa_s)} Pa*s and rho={_fmt(args.rho_g_cm3)} g/cm3")

	for segment in AORTIC_SEGMENTS:
		r_val = _constant(model, segment.r_name)
		c_val = _constant(model, segment.c_name)
		l_val = _constant(model, segment.l_name)
		print("")
		print(f"Segment: {segment.label} ({segment.component})")
		print(f"  R = {segment.r_name} = {_fmt(r_val)}")
		print(f"  C = {segment.c_name} = {_fmt(c_val)}")
		print(f"  L = {segment.l_name} = {_fmt(l_val)}")
		print(f"  RC time constant = {_fmt(r_val * c_val)}")
		if segment.bhere_name and segment.bprox_name:
			bhere = _constant(model, segment.bhere_name)
			bprox = _constant(model, segment.bprox_name)
			print(f"  nonlinear Bhere = {segment.bhere_name} = {_fmt(bhere)}")
			print(f"  nonlinear Bprox = {segment.bprox_name} = {_fmt(bprox)}")
			print(f"  nonlinear delta B = {_fmt(bhere - bprox)}")
		consistent_length = _rl_consistent_length_cm(r_val, l_val, args.mu_pa_s, args.rho_g_cm3)
		consistent_radius = _radius_from_resistance(consistent_length, r_val, args.mu_pa_s)
		print(f"  R-L equal-radius length = {_fmt(consistent_length)} cm")
		print(f"  R-L equal-radius radius = {_fmt(consistent_radius)} cm")
		print("  length_cm  r_R_cm    r_L_cm")
		print("  ----------------------------")
		for length_cm in args.lengths_cm:
			r_r = _radius_from_resistance(length_cm, r_val, args.mu_pa_s)
			r_l = _radius_from_inertance(length_cm, l_val, args.rho_g_cm3)
			print(f"  {length_cm:9.4g}  {r_r:8.6g}  {r_l:8.6g}")

	print("")
	print("Proposed experiment decision:")
	print("  Do not hard-code one aortic radius yet. Use this sweep to choose whether")
	print("  the velocity-conversion vessel should be ascending aorta or isthmus.")
	print("  For aortic-isthmus Doppler targets, AI_RCL/Risthm/Listhm is the relevant")
	print("  segment; for LV outflow/aortic valve targets, AA_RCL is more appropriate.")
	return 0


def run(args: argparse.Namespace) -> int:
	log_path = Path(args.log_file).expanduser().resolve()
	log_path.parent.mkdir(parents=True, exist_ok=True)
	with open(log_path, "w", encoding="utf-8") as log_file:
		tee_out = Tee(sys.stdout, log_file)
		tee_err = Tee(sys.stderr, log_file)
		with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
			status = _run(args)
			print(f"Log saved to: {log_path}")
			return status


def main() -> int:
	return run(build_parser().parse_args())


if __name__ == "__main__":
	raise SystemExit(main())
