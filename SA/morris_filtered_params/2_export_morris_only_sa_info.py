#!/usr/bin/env python3
"""Export SA parameter details for parameters listed in morris_not_in_sobol.json."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_json = script_dir / "morris_not_in_sobol.json"
    default_sa_csv = script_dir.parent / "SA_parameters.csv"
    default_output = script_dir / "morris_not_in_sobol_with_sa_info.csv"

    parser = argparse.ArgumentParser(
        description=(
            "Join morris_not_in_sobol parameter names with SA_parameters.csv details "
            "and export as CSV."
        )
    )
    parser.add_argument("--json", type=Path, default=default_json, help="Path to JSON file")
    parser.add_argument("--sa-csv", type=Path, default=default_sa_csv, help="Path to SA_parameters.csv")
    parser.add_argument("--output", type=Path, default=default_output, help="Output CSV path")
    return parser.parse_args()


def load_json_parameters(json_path: Path) -> list[str]:
    with json_path.open("r", encoding="utf-8") as infile:
        data = json.load(infile)
    return data.get("morris_only_parameters", [])


def load_sa_rows(sa_csv_path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with sa_csv_path.open("r", encoding="utf-8", newline="") as infile:
        reader = csv.DictReader(infile)
        if not reader.fieldnames:
            raise ValueError("SA CSV has no header row")
        headers = list(reader.fieldnames)
        if "PARAMETER" not in headers:
            raise ValueError("SA CSV must contain a 'PARAMETER' column")

        by_parameter: dict[str, dict[str, str]] = {}
        for row in reader:
            key = (row.get("PARAMETER") or "").strip()
            if key:
                by_parameter[key] = row

    return headers, by_parameter


def build_output_rows(
    parameters: list[str], headers: list[str], sa_rows_by_parameter: dict[str, dict[str, str]]
) -> list[dict[str, str]]:
    output_rows: list[dict[str, str]] = []

    for parameter in parameters:
        row = sa_rows_by_parameter.get(parameter)
        if row is None:
            empty_row = {header: "" for header in headers}
            empty_row["PARAMETER"] = parameter
            empty_row["FOUND_IN_SA_PARAMETERS"] = "NO"
            output_rows.append(empty_row)
            continue

        copied = {header: row.get(header, "") for header in headers}
        copied["FOUND_IN_SA_PARAMETERS"] = "YES"
        output_rows.append(copied)

    return output_rows


def main() -> None:
    args = parse_args()

    parameters = load_json_parameters(args.json)
    headers, sa_rows_by_parameter = load_sa_rows(args.sa_csv)

    output_rows = build_output_rows(parameters, headers, sa_rows_by_parameter)
    output_headers = headers + ["FOUND_IN_SA_PARAMETERS"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=output_headers)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote joined CSV to: {args.output}")
    print(f"Rows exported: {len(output_rows)}")


if __name__ == "__main__":
    main()
