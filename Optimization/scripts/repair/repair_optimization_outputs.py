#!/usr/bin/env python3
"""
Repair completed optimization result folders after a failed optimization_log.csv write.

Rebuilds optimization_log.csv from generation_states/*/best_candidate_record
(one row per saved generation snapshot) and optionally runs analyze.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def _eval_log_csv_fieldnames(eval_log: List[Dict]) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for record in eval_log:
        for key in record.keys():
            if key not in seen:
                seen.add(key)
                ordered.append(key)
    if "objective" in ordered:
        ordered.remove("objective")
        ordered.append("objective")
    return ordered


def _write_eval_log_csv(eval_log: List[Dict], log_path: Path) -> None:
    fieldnames = _eval_log_csv_fieldnames(eval_log)
    with open(log_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(eval_log)


def _load_generation_records(states_dir: Path) -> List[Dict]:
    if not states_dir.is_dir():
        return []

    by_generation: Dict[int, Dict] = {}
    for path in sorted(states_dir.glob("generation_*.json")):
        try:
            gen_num = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        record = payload.get("best_candidate_record")
        if isinstance(record, dict):
            by_generation[gen_num] = dict(record)

    for fallback in ("last.json", "best.json"):
        path = states_dir / fallback
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        gen_num = int(payload.get("generation", 0))
        record = payload.get("best_candidate_record")
        if isinstance(record, dict) and gen_num > 0:
            by_generation.setdefault(gen_num, dict(record))

    return [by_generation[k] for k in sorted(by_generation)]


def _patient_id_from_results(results_dir: Path) -> int | None:
    results_json = results_dir / "optimization_results.json"
    if not results_json.exists():
        return None
    payload = json.loads(results_json.read_text(encoding="utf-8"))
    patient = payload.get("patient", {})
    study_id = patient.get("study_id")
    return int(study_id) if study_id is not None else None


def repair_results_dir(
    results_dir: Path,
    run_analysis: bool,
    python_bin: str,
) -> None:
    results_dir = results_dir.resolve()
    states_dir = results_dir / "generation_states"
    log_path = results_dir / "optimization_log.csv"

    records = _load_generation_records(states_dir)
    if records:
        _write_eval_log_csv(records, log_path)
        print(f"[ok] Wrote {log_path} ({len(records)} generation-best rows)")
    else:
        print(f"[skip] No generation snapshots found in {states_dir}")

    if not run_analysis:
        return

    if not (results_dir / "optimization_results.json").exists():
        print(f"[skip] No optimization_results.json in {results_dir}")
        return

    patient_id = _patient_id_from_results(results_dir)
    analysis_log = results_dir / f"analysis_{patient_id}.log" if patient_id else None
    if analysis_log is None:
        analysis_log = results_dir / "analysis.log"

    cmd = [
        python_bin,
        str(Path(__file__).resolve().parent / "analyze.py"),
        "--results-dir",
        str(results_dir),
        "--log-file",
        str(analysis_log),
    ]
    if patient_id is not None:
        cmd.extend(["--patient-id", str(patient_id)])

    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair optimization_log.csv and run analyze.py on completed runs."
    )
    parser.add_argument(
        "results_dirs",
        nargs="+",
        help="Result folders (e.g. Optimization/results/814_20260608_175958)",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Only rebuild optimization_log.csv; do not run analyze.py",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter for analyze.py",
    )
    args = parser.parse_args()

    for results_dir in args.results_dirs:
        print(f"=== {results_dir} ===")
        repair_results_dir(
            Path(results_dir),
            run_analysis=not args.no_analyze,
            python_bin=args.python,
        )


if __name__ == "__main__":
    main()
