#!/usr/bin/env python3
"""
PSS HPC job registry: track submissions, timeouts, retries, and permanent failures.

Registry file: Optimization/pss_results/pss_job_registry.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REGISTRY_PATH = _SCRIPT_DIR / "pss_results" / "pss_job_registry.json"
RUN_STATUS_FILE = "pss_run_status.json"
MAX_ATTEMPTS_DEFAULT = 2

TERMINAL_OK = {"completed"}
TERMINAL_BAD = {"failed", "timeout", "error", "incomplete"}
RESUBMIT_OK = {"timeout", "incomplete", "error"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def job_key(patient: str | int, pss_set: str, seed: str | int) -> str:
    return f"{patient}_{pss_set}_seed{seed}"


def parse_job_key(key: str) -> Dict[str, Any]:
    m = re.match(r"^(?P<patient>.+)_(?P<pss_set>[ABC])_seed(?P<seed>\d+)$", key)
    if not m:
        raise ValueError(f"Invalid job key: {key}")
    return {
        "patient": m.group("patient"),
        "pss_set": m.group("pss_set"),
        "seed": int(m.group("seed")),
        "key": key,
    }


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    if not path.exists():
        return {"version": 1, "max_attempts": MAX_ATTEMPTS_DEFAULT, "jobs": {}}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("jobs", {})
    data.setdefault("max_attempts", MAX_ATTEMPTS_DEFAULT)
    return data


def save_registry(data: Dict[str, Any], path: Path = DEFAULT_REGISTRY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def _get_job(reg: Dict[str, Any], key: str) -> Dict[str, Any]:
    jobs = reg.setdefault("jobs", {})
    if key not in jobs:
        meta = parse_job_key(key)
        jobs[key] = {
            "key": key,
            "patient": meta["patient"],
            "pss_set": meta["pss_set"],
            "seed": meta["seed"],
            "attempt": 0,
            "status": "pending",
            "output_dir": None,
            "slurm_job_ids": [],
            "events": [],
        }
    return jobs[key]


def _append_event(job: Dict[str, Any], event: str, **extra: Any) -> None:
    job.setdefault("events", []).append({"at": _utc_now(), "event": event, **extra})


def init_batch(
    patients: List[str],
    sets: List[str],
    seeds: List[int],
    *,
    output_root: Path,
    max_attempts: int = MAX_ATTEMPTS_DEFAULT,
    path: Path = DEFAULT_REGISTRY_PATH,
) -> None:
    reg = load_registry(path)
    reg["max_attempts"] = max_attempts
    reg["initialized_at"] = _utc_now()
    for patient in patients:
        for pss_set in sets:
            for seed in seeds:
                key = job_key(patient, pss_set, seed)
                job = _get_job(reg, key)
                job.update(
                    {
                        "patient": str(patient),
                        "pss_set": pss_set,
                        "seed": int(seed),
                        "status": "pending",
                        "output_dir": str(output_root / key),
                        "max_attempts": max_attempts,
                    }
                )
                _append_event(job, "init_batch")
    save_registry(reg, path)


def mark_started(
    key: str,
    *,
    attempt: int,
    output_dir: str,
    slurm_job_id: Optional[str] = None,
    path: Path = DEFAULT_REGISTRY_PATH,
) -> None:
    reg = load_registry(path)
    job = _get_job(reg, key)
    job["attempt"] = int(attempt)
    job["status"] = "running"
    job["output_dir"] = output_dir
    job["started_at"] = _utc_now()
    if slurm_job_id:
        job.setdefault("slurm_job_ids", []).append(str(slurm_job_id))
        job["last_slurm_job_id"] = str(slurm_job_id)
    _append_event(job, "started", attempt=attempt, output_dir=output_dir, slurm_job_id=slurm_job_id)
    save_registry(reg, path)


def mark_submitted(
    key: str,
    *,
    attempt: int,
    output_dir: str,
    slurm_job_id: str,
    path: Path = DEFAULT_REGISTRY_PATH,
) -> None:
    reg = load_registry(path)
    job = _get_job(reg, key)
    job["attempt"] = int(attempt)
    job["status"] = "submitted"
    job["output_dir"] = output_dir
    job.setdefault("slurm_job_ids", []).append(str(slurm_job_id))
    job["last_slurm_job_id"] = str(slurm_job_id)
    job["submitted_at"] = _utc_now()
    _append_event(
        job,
        "submitted",
        attempt=attempt,
        output_dir=output_dir,
        slurm_job_id=slurm_job_id,
    )
    save_registry(reg, path)


def mark_completed(key: str, *, output_dir: str, path: Path = DEFAULT_REGISTRY_PATH) -> None:
    reg = load_registry(path)
    job = _get_job(reg, key)
    job["status"] = "completed"
    job["output_dir"] = output_dir
    job["completed_at"] = _utc_now()
    _append_event(job, "completed", attempt=job.get("attempt"), output_dir=output_dir)
    save_registry(reg, path)


def mark_incomplete(
    key: str,
    *,
    reason: str,
    exit_code: Optional[int] = None,
    output_dir: Optional[str] = None,
    path: Path = DEFAULT_REGISTRY_PATH,
) -> None:
    reg = load_registry(path)
    job = _get_job(reg, key)
    attempt = int(job.get("attempt") or 1)
    max_attempts = int(job.get("max_attempts") or reg.get("max_attempts") or MAX_ATTEMPTS_DEFAULT)
    if output_dir:
        job["output_dir"] = output_dir
    job["last_exit_code"] = exit_code
    job["failure_reason"] = reason
    job["ended_at"] = _utc_now()

    if attempt >= max_attempts:
        job["status"] = "failed"
        _append_event(
            job,
            "failed_permanent",
            reason=reason,
            exit_code=exit_code,
            attempt=attempt,
        )
    else:
        job["status"] = reason if reason in {"timeout", "error", "incomplete"} else "incomplete"
        _append_event(
            job,
            "incomplete",
            reason=reason,
            exit_code=exit_code,
            attempt=attempt,
            will_retry=True,
        )
    save_registry(reg, path)


def is_run_complete(output_dir: Path) -> bool:
    status_path = output_dir / RUN_STATUS_FILE
    if status_path.exists():
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
            if payload.get("status") == "complete":
                return True
        except json.JSONDecodeError:
            pass
    results = output_dir / "optimization_results.json"
    analysis_glob = list(output_dir.glob("analysis_*.log"))
    return results.is_file() and bool(analysis_glob)


def write_run_status(
    output_dir: Path,
    *,
    key: str,
    attempt: int,
    status: str = "complete",
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "job_key": key,
        "attempt": attempt,
        "status": status,
        "completed_at": _utc_now(),
    }
    if extra:
        payload.update(extra)
    (output_dir / RUN_STATUS_FILE).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def classify_exit_code(exit_code: int) -> str:
    if exit_code in (137, 143, 124, -9, -15):
        return "timeout"
    if exit_code == 0:
        return "complete"
    return "error"


def list_resubmit_candidates(path: Path = DEFAULT_REGISTRY_PATH) -> List[Dict[str, Any]]:
    reg = load_registry(path)
    max_attempts = int(reg.get("max_attempts") or MAX_ATTEMPTS_DEFAULT)
    out: List[Dict[str, Any]] = []
    for key, job in reg.get("jobs", {}).items():
        if job.get("status") == "completed":
            continue
        attempt = int(job.get("attempt") or 0)
        if attempt >= max_attempts:
            continue
        if job.get("status") in RESUBMIT_OK:
            out.append(job)
    return sorted(out, key=lambda j: j["key"])


def list_permanent_failures(path: Path = DEFAULT_REGISTRY_PATH) -> List[Dict[str, Any]]:
    reg = load_registry(path)
    return sorted(
        [j for j in reg.get("jobs", {}).values() if j.get("status") == "failed"],
        key=lambda j: j["key"],
    )


def sync_from_filesystem(
    results_root: Path,
    *,
    path: Path = DEFAULT_REGISTRY_PATH,
) -> None:
    """Reconcile registry with output dirs (e.g. after manual inspection)."""
    reg = load_registry(path)
    for key, job in reg.get("jobs", {}).items():
        out = Path(job.get("output_dir") or results_root / key)
        if is_run_complete(out):
            job["status"] = "completed"
            job["output_dir"] = str(out)
    save_registry(reg, path)


def write_failure_report(path: Path = DEFAULT_REGISTRY_PATH) -> Path:
    reg = load_registry(path)
    report_path = path.parent / "pss_job_failures.md"
    failures = list_permanent_failures(path)
    incomplete = [
        j
        for j in reg.get("jobs", {}).values()
        if j.get("status") not in TERMINAL_OK | {"failed", "running", "submitted", "pending"}
    ]
    lines = ["# PSS job failures and incomplete runs\n\n"]
    lines.append(f"Updated: {_utc_now()}\n\n")
    lines.append(f"Max attempts per job: {reg.get('max_attempts', MAX_ATTEMPTS_DEFAULT)}\n\n")

    if failures:
        lines.append("## Permanent failures (inspect manually)\n\n")
        for job in failures:
            lines.append(
                f"- **{job['key']}** — attempt {job.get('attempt')}, "
                f"reason: {job.get('failure_reason', 'unknown')}, "
                f"exit: {job.get('last_exit_code')}, "
                f"dir: `{job.get('output_dir')}`\n"
            )
        lines.append("\n")
    else:
        lines.append("## Permanent failures\n\nNone.\n\n")

    retryable = list_resubmit_candidates(path)
    if retryable:
        lines.append("## Awaiting resubmit\n\n")
        for job in retryable:
            lines.append(
                f"- **{job['key']}** — status `{job.get('status')}`, "
                f"attempt {job.get('attempt')}, dir: `{job.get('output_dir')}`\n"
            )
        lines.append("\n")

    if incomplete and not retryable:
        lines.append("## Other incomplete\n\n")
        for job in incomplete:
            lines.append(f"- **{job['key']}** — `{job.get('status')}`\n")

    report_path.write_text("".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="PSS HPC job registry")
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Path to pss_job_registry.json",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-batch", help="Initialize registry for a full benchmark")
    p_init.add_argument("--patients", default="814,952,933,924")
    p_init.add_argument("--sets", default="A,B,C")
    p_init.add_argument("--seeds", default="42,123,456")
    p_init.add_argument(
        "--output-root",
        type=Path,
        default=_SCRIPT_DIR / "pss_experiment_results",
    )
    p_init.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS_DEFAULT)

    p_sub = sub.add_parser("mark-submitted")
    p_sub.add_argument("--key", required=True)
    p_sub.add_argument("--attempt", type=int, required=True)
    p_sub.add_argument("--output-dir", required=True)
    p_sub.add_argument("--slurm-job-id", required=True)

    p_start = sub.add_parser("mark-started")
    p_start.add_argument("--key", required=True)
    p_start.add_argument("--attempt", type=int, required=True)
    p_start.add_argument("--output-dir", required=True)
    p_start.add_argument("--slurm-job-id", default=None)

    p_done = sub.add_parser("mark-completed")
    p_done.add_argument("--key", required=True)
    p_done.add_argument("--output-dir", required=True)

    p_inc = sub.add_parser("mark-incomplete")
    p_inc.add_argument("--key", required=True)
    p_inc.add_argument("--reason", required=True)
    p_inc.add_argument("--exit-code", type=int, default=None)
    p_inc.add_argument("--output-dir", default=None)

    sub.add_parser("list-resubmit", help="Print JSON list of jobs to resubmit")
    sub.add_parser("write-failure-report", help="Write pss_job_failures.md")
    sub.add_parser("sync-filesystem", help="Mark completed jobs from pss_run_status.json")

    args = parser.parse_args()

    if args.cmd == "init-batch":
        init_batch(
            [p.strip() for p in args.patients.split(",") if p.strip()],
            [s.strip() for s in args.sets.split(",") if s.strip()],
            [int(s.strip()) for s in args.seeds.split(",") if s.strip()],
            output_root=args.output_root,
            max_attempts=args.max_attempts,
            path=args.registry,
        )
        print(f"Initialized registry: {args.registry}")
        return

    if args.cmd == "mark-submitted":
        mark_submitted(
            args.key,
            attempt=args.attempt,
            output_dir=args.output_dir,
            slurm_job_id=args.slurm_job_id,
            path=args.registry,
        )
        return

    if args.cmd == "mark-started":
        mark_started(
            args.key,
            attempt=args.attempt,
            output_dir=args.output_dir,
            slurm_job_id=args.slurm_job_id,
            path=args.registry,
        )
        return

    if args.cmd == "mark-completed":
        mark_completed(args.key, output_dir=args.output_dir, path=args.registry)
        return

    if args.cmd == "mark-incomplete":
        mark_incomplete(
            args.key,
            reason=args.reason,
            exit_code=args.exit_code,
            output_dir=args.output_dir,
            path=args.registry,
        )
        return

    if args.cmd == "list-resubmit":
        print(json.dumps(list_resubmit_candidates(args.registry), indent=2))
        return

    if args.cmd == "write-failure-report":
        report = write_failure_report(args.registry)
        print(f"Wrote {report}")
        return

    if args.cmd == "sync-filesystem":
        sync_from_filesystem(_SCRIPT_DIR / "pss_experiment_results", path=args.registry)
        write_failure_report(args.registry)
        print(f"Synced {args.registry}")
        return


if __name__ == "__main__":
    main()
