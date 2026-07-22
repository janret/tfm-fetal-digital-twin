"""Middle-cerebral-artery radius reporting helper.

The MCA radius calculation lives in compute_radius.py so the optimization
pipeline can use it exactly like the umbilical-artery radius API. This script
keeps the standalone MCA report and log-file behavior.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = SCRIPT_DIR / "MCA_radius.log"

if str(SCRIPT_DIR) not in sys.path:
	sys.path.insert(0, str(SCRIPT_DIR))

import compute_radius as radius_api  # noqa: E402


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


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Compute an MCA radius from the fetal model and gestational age.")
	parser.add_argument("--ga-weeks", type=float, default=36.0, help="Chronological gestational age in weeks (default: 36.0).")
	parser.add_argument("--efw-grams", type=float, default=None, help="Estimated fetal weight in grams (overrides GA for anatomical radius).")
	parser.add_argument("--iugr", action="store_true", help="Use the IUGR blood-viscosity setting when GA is at or above 32 weeks.")
	parser.add_argument("--side", choices=("left", "right", "mean"), default="mean", help="Which ICA branch to use as the MCA proxy.")
	parser.add_argument("--t-final", type=float, default=20.0, help="Optional baseline solve horizon in seconds.")
	parser.add_argument("--sundials-include", type=Path, default=radius_api.SUNDIALS_INCLUDE, help="SUNDIALS include directory.")
	parser.add_argument("--sundials-lib", type=Path, default=radius_api.SUNDIALS_LIB, help="SUNDIALS library directory.")
	parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH, help=f"Path to save run output (default: {DEFAULT_LOG_PATH}).")
	return parser


def _run(args: argparse.Namespace) -> int:
	radius_api.SUNDIALS_INCLUDE = Path(args.sundials_include)
	radius_api.SUNDIALS_LIB = Path(args.sundials_lib)
	result = radius_api.compute_mca_radius_result(
		args.ga_weeks,
		efw_grams=args.efw_grams,
		is_iugr=args.iugr,
		side=args.side,
		t_final=args.t_final,
	)

	print(f"Radius API: {radius_api.__doc__.split(chr(10))[0]}")
	print(f"Effective GA={result.ga_weeks:.3f} weeks (source={result.ga_source}), iugr={result.is_iugr}, side={result.side}")
	if result.efw_grams is not None:
		print(f"EFW={result.efw_grams:.1f} g")
	if result.ga_weeks_chronological is not None:
		print(f"Chronological GA={result.ga_weeks_chronological:.3f} weeks")
	print(f"Method: {result.method}")
	print(f"Blood viscosity: {result.viscosity_pa_s:.6g} Pa*s")
	print(f"Computed MCA radius: {result.radius_cm:.6g} cm")
	print(f"Computed MCA diameter: {2.0 * result.radius_cm:.6g} cm")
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
	args = build_parser().parse_args()
	return run(args)


if __name__ == "__main__":
	raise SystemExit(main())
