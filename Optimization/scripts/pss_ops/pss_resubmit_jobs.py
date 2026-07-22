#!/usr/bin/env python3
"""Submit SLURM retries for incomplete PSS jobs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from pss_job_registry import (
    DEFAULT_REGISTRY_PATH,
    list_resubmit_candidates,
    mark_submitted,
    write_failure_report,
)

_SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Resubmit incomplete PSS SLURM jobs")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    candidates = list_resubmit_candidates(args.registry)
    if not candidates:
        print("No PSS jobs need resubmission.")
        write_failure_report(args.registry)
        return

    print(f"Resubmitting {len(candidates)} PSS job(s)...")
    for job in candidates:
        key = job["key"]
        patient = job["patient"]
        pss_set = job["pss_set"]
        seed = job["seed"]
        output_dir = job.get("output_dir") or str(
            _SCRIPT_DIR / "pss_experiment_results" / key
        )
        attempt = int(job.get("attempt") or 1) + 1

        warm_start = Path(output_dir) / "generation_states" / "best.json"
        lambda_val = subprocess.check_output(
            [_SCRIPT_DIR / "pss_popsize.sh", pss_set],
            text=True,
        ).strip()

        python_bin = os.environ.get("PYTHON_BIN")
        if not python_bin:
            conda_py = Path.home() / ".conda/envs/tfm_sa/bin/python3"
            python_bin = str(conda_py) if conda_py.is_file() else sys.executable
        registry = os.environ.get(
            "PSS_REGISTRY", str(args.registry.resolve())
        )
        export_parts = [
            f"ALL,PSS_JOB_KEY={key}",
            f"PSS_ATTEMPT={attempt}",
            "PSS_STABLE_OUTPUT=1",
            f"OUTPUT_DIR={output_dir}",
            f"NO_PARAMETER_BOUNDS={os.environ.get('NO_PARAMETER_BOUNDS', '1')}",
            f"PYTHON_BIN={python_bin}",
            f"PSS_REGISTRY={registry}",
        ]
        if warm_start.is_file():
            export_parts.append(f"WARM_START_JSON={warm_start}")

        cmd = [
            "sbatch",
            "--parsable",
            f"--cpus-per-task={lambda_val}",
            f"--export={','.join(export_parts)}",
            str(_SCRIPT_DIR / "run_pss_experiment.sh"),
            str(patient),
            pss_set,
            str(seed),
        ]

        print(f"  {key}: attempt {attempt}, output={output_dir}")
        if warm_start.is_file():
            print(f"    warm-start: {warm_start}")
        else:
            print("    warm-start: (none)")

        if args.dry_run:
            print(f"    [dry-run] {' '.join(cmd)}")
            continue

        proc = subprocess.run(cmd, cwd=_SCRIPT_DIR, capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stderr or proc.stdout, file=sys.stderr)
            sys.exit(proc.returncode)
        job_id = proc.stdout.strip().split(";")[-1]
        mark_submitted(
            key,
            attempt=attempt,
            output_dir=output_dir,
            slurm_job_id=job_id,
            path=args.registry,
        )
        print(f"    submitted SLURM job {job_id}")

    write_failure_report(args.registry)


if __name__ == "__main__":
    main()
