#!/usr/bin/env python3
"""Build a JSON report of parameters present in Morris but not in Sobol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_first_column_parameters(csv_path: Path, skip_header: bool = True) -> set[str]:
	"""Read non-empty values from the first CSV column as parameter names."""
	params: set[str] = set()
	with csv_path.open("r", newline="", encoding="utf-8") as csvfile:
		reader = csv.reader(csvfile)
		if skip_header:
			next(reader, None)
		for row in reader:
			if not row:
				continue
			value = row[0].strip()
			if value:
				params.add(value)
	return params


def build_report(morris_params: set[str], sobol_params: set[str]) -> dict:
	"""Build output payload for downstream filtering and validation."""
	morris_only = sorted(morris_params - sobol_params)
	common = sorted(morris_params & sobol_params)

	report = {
		"actual_morris_only_count": len(morris_only),
		"morris_only_parameters": morris_only,
		"in_both_count": len(common),
	}
	return report


def parse_args() -> argparse.Namespace:
	script_dir = Path(__file__).resolve().parent
	default_morris = script_dir.parent / "results_morris_then_sobol" / "morris_stats_CPR.csv"
	default_sobol = script_dir.parent / "results_morris_then_sobol" / "sobol_stats_CPR.csv"
	default_output = script_dir / "morris_not_in_sobol.json"

	parser = argparse.ArgumentParser(
		description="Generate JSON with parameters in Morris CSV but not in Sobol CSV."
	)
	parser.add_argument("--morris", type=Path, default=default_morris, help="Path to Morris CSV")
	parser.add_argument("--sobol", type=Path, default=default_sobol, help="Path to Sobol CSV")
	parser.add_argument(
		"--output",
		type=Path,
		default=default_output,
		help="Output JSON path",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	morris_params = read_first_column_parameters(args.morris)
	sobol_params = read_first_column_parameters(args.sobol)
	report = build_report(morris_params, sobol_params)

	args.output.parent.mkdir(parents=True, exist_ok=True)
	with args.output.open("w", encoding="utf-8") as outfile:
		json.dump(report, outfile, indent=2)
		outfile.write("\n")

	print(f"Wrote report to: {args.output}")
	print(f"Morris-only count: {report['actual_morris_only_count']}")


if __name__ == "__main__":
	main()
