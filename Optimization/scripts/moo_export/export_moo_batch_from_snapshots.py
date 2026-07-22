#!/usr/bin/env python3
"""
Batch-export optimization_results.json for interrupted MOO runs.

Scans result directories for pareto_states/ without optimization_results.json,
re-simulates the knee solution, and optionally runs analyze_pareto.py + analyze.py.

Typical workflow after HPC timeout or manual stop:
  1. rsync pareto_states/ (or full results dir) from the cluster
  2. python export_moo_batch_from_snapshots.py --patients 814 924 933 952
  3. python generate_moo_thesis_materials.py

Usage:
    python Optimization/export_moo_batch_from_snapshots.py
    python Optimization/export_moo_batch_from_snapshots.py --patients 952 933 --run-analyze
    python Optimization/export_moo_batch_from_snapshots.py --results-dir results/814_20260622_121956_moo
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from export_moo_from_pareto_snapshot import (
    _parse_patient_id_from_dir,
    has_exportable_snapshot,
    try_export_if_missing,
)

_SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = _SCRIPT_DIR / "results"
DEFAULT_XLSX = _SCRIPT_DIR / "excels" / "IMPACT_optimisation_patients.xlsx"

logger = logging.getLogger("export_moo_batch")


def _discover_candidates(
    results_root: Path,
    *,
    patients: Optional[List[int]] = None,
    only_dirs: Optional[List[Path]] = None,
) -> List[Path]:
    if only_dirs:
        return [Path(p).resolve() for p in only_dirs]

    candidates: List[Path] = []
    for path in sorted(results_root.glob("*_moo")):
        if not path.is_dir():
            continue
        if patients is not None:
            try:
                pid = _parse_patient_id_from_dir(path)
            except ValueError:
                continue
            if pid not in patients:
                continue
        if (path / "optimization_results.json").is_file():
            continue
        if has_exportable_snapshot(path):
            candidates.append(path)
    return candidates


def _run_analyze(results_dir: Path, patient_id: int) -> None:
    analyze_pareto = _SCRIPT_DIR / "analyze_pareto.py"
    analyze = _SCRIPT_DIR / "analyze.py"
    subprocess.run(
        [sys.executable, str(analyze_pareto), "--results-dir", str(results_dir)],
        check=True,
    )
    log_path = results_dir / f"analysis_{patient_id}.log"
    subprocess.run(
        [
            sys.executable,
            str(analyze),
            "--results-dir",
            str(results_dir),
            "--log-file",
            str(log_path),
            "--patient-id",
            str(patient_id),
        ],
        check=True,
    )


def export_batch(
    *,
    results_root: Path,
    patients: Optional[List[int]] = None,
    only_dirs: Optional[List[Path]] = None,
    clinical_xlsx: Path,
    run_analyze: bool = False,
    force: bool = False,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    candidates = _discover_candidates(results_root, patients=patients, only_dirs=only_dirs)

    if not candidates:
        logger.warning("No exportable MOO runs found under %s", results_root)
        return results

    for results_dir in candidates:
        patient_id = _parse_patient_id_from_dir(results_dir)
        entry: Dict[str, Any] = {
            "results_dir": str(results_dir),
            "patient_id": patient_id,
            "status": "skipped",
        }

        if force and (results_dir / "optimization_results.json").is_file():
            (results_dir / "optimization_results.json").unlink()

        try:
            summary = try_export_if_missing(
                results_dir,
                patient_id=patient_id,
                clinical_xlsx=clinical_xlsx,
                termination_reason="exported_from_interrupted_run",
            )
            if summary is None:
                entry["status"] = "already_exported"
            else:
                entry["status"] = "exported"
                entry.update(summary)
                if run_analyze:
                    _run_analyze(results_dir, patient_id)
                    entry["analyzed"] = True
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            logger.exception("Failed to export %s", results_dir)

        results.append(entry)
        logger.info(
            "%s patient %s: %s",
            results_dir.name,
            patient_id,
            entry["status"],
        )

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch export MOO knee solutions from pareto_states snapshots.",
    )
    p.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_DIR,
        help="Root directory containing *_moo result folders",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        action="append",
        default=None,
        help="Export a single run directory (repeatable)",
    )
    p.add_argument(
        "--patients",
        type=int,
        nargs="*",
        default=None,
        help="Limit to patient IDs (e.g. 814 924 933 952)",
    )
    p.add_argument(
        "--clinical-data-xlsx",
        type=Path,
        default=DEFAULT_XLSX,
    )
    p.add_argument(
        "--run-analyze",
        action="store_true",
        help="Run analyze_pareto.py and analyze.py after each export",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-export even if optimization_results.json exists",
    )
    p.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write batch summary JSON to this path",
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    only_dirs = [Path(p) for p in args.results_dir] if args.results_dir else None

    results = export_batch(
        results_root=args.results_root.resolve(),
        patients=args.patients,
        only_dirs=only_dirs,
        clinical_xlsx=args.clinical_data_xlsx.resolve(),
        run_analyze=args.run_analyze,
        force=args.force,
    )

    summary = {
        "n_candidates": len(results),
        "n_exported": sum(1 for r in results if r["status"] == "exported"),
        "n_failed": sum(1 for r in results if r["status"] == "failed"),
        "runs": results,
    }
    out_path = args.json_out or (args.results_root / "moo_snapshot_export_summary.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if summary["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
