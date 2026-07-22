"""Ductus venosus radius experiments.

The fetal model does not expose an anatomical DV length. It does expose the
FO-directed DV area Adv, two DV split resistances, two nonlinear K terms, and a
shared DV inertance. This script reports the directly modeled area radius and a
short-length sweep for R/L-derived radii so the assumptions are visible.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = SCRIPT_DIR / "DV_radius_test.log"

if str(SCRIPT_DIR) not in sys.path:
	sys.path.insert(0, str(SCRIPT_DIR))

import compute_radius_legacy as radius_api  # noqa: E402


DEFAULT_LENGTHS_CM = (0.5, 1.0, 1.5, 2.0)
DEFAULT_VISCOSITY_PA_S = 0.0033
DEFAULT_DENSITY_G_CM3 = 1.06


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


def _fmt(value: float) -> str:
	return f"{value:.6g}"


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Run DV radius consistency experiments.")
	parser.add_argument("--lengths-cm", type=float, nargs="+", default=list(DEFAULT_LENGTHS_CM), help="Candidate DV anatomical lengths in cm.")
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

	rdv_fo = _constant(model, "Rdv_fo")
	rdv_ra = _constant(model, "Rdv_ra")
	kdv_fo = _constant(model, "Kdv_fo")
	kdv_ra = _constant(model, "Kdv_ra")
	ldv = _constant(model, "Ldv")
	adv_cm2 = _constant(model, "Adv")

	adv_radius_cm = math.sqrt(adv_cm2 / math.pi)
	effective_adv_radius_cm = math.sqrt((0.7 * adv_cm2) / math.pi)

	print("Ductus venosus radius experiment")
	print(f"Model: {radius_api.MODEL_PATH}")
	print("")
	print("Model topology found:")
	print("  Bif_UVin_DV1out_HE2out: UV splits toward DV and hepatic branch.")
	print("  Bif_DVin_FO1out_RA2out: DV splits toward FO and RA.")
	print("  FO-directed DV branch uses Rdv_fo, Kdv_fo, Adv, and Ldv.")
	print("  RA-directed DV branch uses Rdv_ra, Kdv_ra, and Ldv.")
	print("")
	print("Model constants:")
	print(f"  Rdv_fo = {_fmt(rdv_fo)}")
	print(f"  Rdv_ra = {_fmt(rdv_ra)}")
	print(f"  Kdv_fo = {_fmt(kdv_fo)}")
	print(f"  Kdv_ra = {_fmt(kdv_ra)}")
	print(f"  Ldv    = {_fmt(ldv)}")
	print(f"  Adv    = {_fmt(adv_cm2)} cm2-equivalent")
	print("")
	print("Length information:")
	print("  No explicit anatomical DV length was found in model_fetal_36.")
	print("  Therefore R/L-derived radii below are length-sweep diagnostics.")
	print("")
	print("Area-derived radius:")
	print(f"  radius from Adv:        {_fmt(adv_radius_cm)} cm")
	print(f"  radius from 0.7 * Adv:  {_fmt(effective_adv_radius_cm)} cm")
	print("  The model velocity equation uses v1 = Qo1 / (0.7 * Adv).")
	print("")
	print(f"R/L sweep using mu={_fmt(args.mu_pa_s)} Pa*s and rho={_fmt(args.rho_g_cm3)} g/cm3:")
	print("  length_cm  r_R_fo_cm  r_R_ra_cm  r_Ldv_cm")
	print("  -------------------------------------------")
	for length_cm in args.lengths_cm:
		r_fo = _radius_from_resistance(length_cm, rdv_fo, args.mu_pa_s)
		r_ra = _radius_from_resistance(length_cm, rdv_ra, args.mu_pa_s)
		r_l = _radius_from_inertance(length_cm, ldv, args.rho_g_cm3)
		print(f"  {length_cm:9.4g}  {r_fo:9.6g}  {r_ra:9.6g}  {r_l:8.6g}")
	print("")
	print("Proposed experiment decision:")
	print("  Use the explicit area-derived effective radius for DV velocity conversion.")
	print("  Keep R/L-derived radii as diagnostics only, because DV has no model length")
	print("  and the FO/RA split is nonlinear rather than a single RCL vessel.")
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
