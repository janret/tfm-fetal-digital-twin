#!/usr/bin/env python3
"""Repair optimization runs that failed during optimization_log.csv export.

The June 2026 cluster runs completed CMA-ES and wrote optimization_results.json,
but crashed when writing optimization_log.csv (fieldnames taken from the first
failed-eval record only). This script:

1. Rebuilds optimization_log.csv from generation_states/best.json (global-best eval).
2. Appends the normal completion lines to terminal_output.log.

Full per-evaluation logs cannot be recovered; only the best candidate record
is available in generation snapshots.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent

logger = logging.getLogger("repair_finalize")


def _load_best_eval_record(results_dir: Path) -> dict:
    best_path = results_dir / "generation_states" / "best.json"
    if not best_path.exists():
        raise FileNotFoundError(f"Missing {best_path}")

    with open(best_path, encoding="utf-8") as fh:
        payload = json.load(fh)

    record = payload.get("best_candidate_record")
    if not isinstance(record, dict) or not record:
        raise ValueError(f"No best_candidate_record in {best_path}")
    return {str(k): v for k, v in record.items()}


def _write_eval_csv(results_dir: Path, record: dict) -> Path:
    log_path = results_dir / "optimization_log.csv"
    fieldnames = list(record.keys())
    with open(log_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(record)
    return log_path


def _append_completion_log(results_dir: Path, log_path: Path) -> None:
    terminal_log = results_dir / "terminal_output.log"
    stamp = datetime.now().strftime("%H:%M:%S")
    lines = [
        "",
        f"{stamp} [INFO] repair_finalize: Recovered optimization_log.csv from generation_states/best.json "
        "(full per-eval history was lost when the original run crashed on CSV export).",
        f"{stamp} [INFO] optimise: Log -> {log_path}",
        f"{stamp} [INFO] optimise: " + "=" * 65,
        f"{stamp} [INFO] optimise: OPTIMIZATION COMPLETE",
        f"{stamp} [INFO] optimise: " + "=" * 65,
    ]
    with open(terminal_log, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def repair_results_dir(results_dir: Path) -> None:
    results_dir = results_dir.resolve()
    opt_json = results_dir / "optimization_results.json"
    if not opt_json.exists():
        raise FileNotFoundError(f"Missing {opt_json}")

    record = _load_best_eval_record(results_dir)
    log_path = _write_eval_csv(results_dir, record)
    _append_completion_log(results_dir, log_path)
    logger.info("Repaired %s -> %s", results_dir.name, log_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dirs",
        nargs="+",
        help="One or more optimization result directories to repair.",
    )
    args = parser.parse_args()

    failed = []
    for raw in args.results_dirs:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        try:
            repair_results_dir(path)
        except Exception as exc:
            logger.error("Failed to repair %s: %s", path, exc)
            failed.append(path)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
