#!/usr/bin/env python3
"""Collect knee-selected best MOO solutions from the showcase batch into one bundle."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from moo_showcase_runs import SHOWCASE_SLOTS, ShowcaseSlot


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _target_keys(results: Dict[str, Any]) -> List[str]:
    keys: List[str] = []
    for block in (results.get("targets") or {}, (results.get("cardiac_timing") or {}).get("active_targets") or {}):
        for key in block:
            if key not in keys:
                keys.append(key)
    return keys


def _biomarker_comparison(results: Dict[str, Any]) -> Dict[str, Dict[str, Optional[float]]]:
    targets = dict(results.get("targets") or {})
    timing = dict((results.get("cardiac_timing") or {}).get("active_targets") or {})
    targets.update(timing)
    optimized = dict((results.get("optimized") or {}).get("outputs_raw") or {})
    baseline = dict((results.get("baseline") or {}).get("outputs_raw") or {})

    comparison: Dict[str, Dict[str, Optional[float]]] = {}
    for metric, target in targets.items():
        t = _safe_float(target)
        m = _safe_float(optimized.get(metric))
        b = _safe_float(baseline.get(metric))
        rel_err = None
        if t is not None and m is not None and abs(t) > 1e-12:
            rel_err = (m - t) / t
        comparison[metric] = {
            "target": t,
            "baseline": b,
            "optimized": m,
            "rel_error": rel_err,
        }
    return comparison


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _build_slot_entry(
    slot: ShowcaseSlot,
    opt_dir: Path,
    *,
    selection_method: str,
) -> Dict[str, Any]:
    opt_path = opt_dir / "optimization_results.json"
    meta_path = opt_dir / "moo_meta.json"
    pareto_path = opt_dir / "pareto_front.json"

    if not opt_path.is_file():
        raise FileNotFoundError(f"Missing {opt_path}")

    results = _load_json(opt_path)
    meta = _load_json(meta_path) if meta_path.is_file() else {}
    formulation = dict(meta.get("formulation") or {})
    selection = dict(meta.get("selection") or {})
    algorithm = dict(meta.get("algorithm") or {})
    front_summary = dict(meta.get("front_summary") or {})

    optimized = dict(results.get("optimized") or {})
    entry: Dict[str, Any] = {
        "slot": slot.slot,
        "patient_id": slot.patient_id,
        "label": slot.label,
        "job_id": slot.job_id,
        "notes": slot.notes,
        "results_dir": str(opt_dir.relative_to(opt_dir.parent.parent)),
        "selection_method": selection.get("method", selection_method),
        "selected_index": results.get("optimization", {}).get("moo_selected_index", selection.get("selected_index")),
        "formulation": {
            "mode": formulation.get("mode"),
            "n_obj": formulation.get("n_obj"),
            "objective_names": formulation.get("objective_names"),
            "include_velocity_objectives": formulation.get("include_velocity_objectives"),
        },
        "algorithm": algorithm,
        "front_summary": {
            "n_feasible": front_summary.get("n_feasible"),
            "n_total": front_summary.get("n_total"),
        },
        "selection": {
            "F_raw": selection.get("F_raw") or optimized.get("moo_F"),
            "F_normalized": selection.get("F_normalized"),
            "distance_to_ideal": selection.get("distance_to_ideal"),
            "feasible": selection.get("feasible"),
        },
        "patient": results.get("patient"),
        "patient_metrics": results.get("patient_metrics"),
        "biomarker_comparison": _biomarker_comparison(results),
        "optimized_parameters": optimized.get("parameters"),
        "optimized_outputs_raw": optimized.get("outputs_raw"),
        "baseline_parameters": (results.get("baseline") or {}).get("parameters"),
        "baseline_outputs_raw": (results.get("baseline") or {}).get("outputs_raw"),
        "source_files": {
            "optimization_results": str(opt_path),
            "moo_meta": str(meta_path) if meta_path.is_file() else None,
            "pareto_front": str(pareto_path) if pareto_path.is_file() else None,
        },
    }
    return entry


def _write_summary_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    metric_keys: List[str] = []
    for row in rows:
        for key in row.get("biomarker_comparison", {}):
            if key not in metric_keys:
                metric_keys.append(key)

    fieldnames = [
        "slot",
        "patient_id",
        "label",
        "formulation_mode",
        "n_obj",
        "selected_index",
        "selection_method",
        "distance_to_ideal",
        "n_feasible",
        "n_total",
        "termination_reason",
        "snapshot_generation",
        "results_dir",
    ]
    for metric in metric_keys:
        fieldnames.extend(
            [
                f"{metric}_target",
                f"{metric}_optimized",
                f"{metric}_rel_error",
            ]
        )

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            formulation = row.get("formulation") or {}
            selection = row.get("selection") or {}
            algorithm = row.get("algorithm") or {}
            front = row.get("front_summary") or {}
            out: Dict[str, Any] = {
                "slot": row["slot"],
                "patient_id": row["patient_id"],
                "label": row["label"],
                "formulation_mode": formulation.get("mode"),
                "n_obj": formulation.get("n_obj"),
                "selected_index": row.get("selected_index"),
                "selection_method": row.get("selection_method"),
                "distance_to_ideal": selection.get("distance_to_ideal"),
                "n_feasible": front.get("n_feasible"),
                "n_total": front.get("n_total"),
                "termination_reason": algorithm.get("termination_reason")
                or ("exported_from_snapshot" if algorithm.get("exported_from_snapshot") else None),
                "snapshot_generation": algorithm.get("snapshot_generation"),
                "results_dir": row.get("results_dir"),
            }
            for metric, comp in (row.get("biomarker_comparison") or {}).items():
                out[f"{metric}_target"] = comp.get("target")
                out[f"{metric}_optimized"] = comp.get("optimized")
                out[f"{metric}_rel_error"] = comp.get("rel_error")
            writer.writerow(out)


def collect_best_solutions(
    *,
    output_dir: Path,
    selection_method: str = "knee",
    copy_full_results: bool = False,
) -> Dict[str, Any]:
    script_dir = Path(__file__).resolve().parent
    output_dir = output_dir.resolve()
    solutions_dir = output_dir / "solutions"
    full_dir = output_dir / "optimization_results"
    solutions_dir.mkdir(parents=True, exist_ok=True)
    if copy_full_results:
        full_dir.mkdir(parents=True, exist_ok=True)

    entries: List[Dict[str, Any]] = []
    missing: List[str] = []

    for slot in SHOWCASE_SLOTS:
        opt_dir = (script_dir / slot.results_dir).resolve()
        try:
            entry = _build_slot_entry(slot, opt_dir, selection_method=selection_method)
        except FileNotFoundError as exc:
            missing.append(f"slot {slot.slot} ({slot.patient_id} {slot.label}): {exc}")
            continue

        solution_path = solutions_dir / slot.solution_filename
        with open(solution_path, "w", encoding="utf-8") as fh:
            json.dump(entry, fh, indent=2)

        if copy_full_results:
            dest = full_dir / slot.solution_filename
            shutil.copy2(opt_dir / "optimization_results.json", dest)

        entries.append(entry)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_method": selection_method,
        "n_slots": len(SHOWCASE_SLOTS),
        "n_collected": len(entries),
        "missing": missing,
        "slots": entries,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    _write_summary_csv(entries, output_dir / "summary_table.csv")

    readme = output_dir / "README.txt"
    readme.write_text(
        "\n".join(
            [
                "MOO showcase best solutions (knee selection)",
                "============================================",
                "",
                f"Created: {manifest['created_at_utc']}",
                f"Slots collected: {len(entries)}/{len(SHOWCASE_SLOTS)}",
                "",
                "Files:",
                "  manifest.json       — full metadata for all collected slots",
                "  summary_table.csv   — compact table (targets vs optimized)",
                "  solutions/          — one JSON per slot (trimmed best solution)",
                "",
                "Each solution JSON contains optimized parameters, model outputs,",
                "objective vector F at the knee, and biomarker comparison vs targets.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect MOO knee solutions from showcase runs.")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "moo_results" / "best_solutions",
    )
    p.add_argument("--selection-method", default="knee")
    p.add_argument(
        "--copy-full-results",
        action="store_true",
        help="Also copy optimization_results.json per slot into optimization_results/",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    manifest = collect_best_solutions(
        output_dir=args.output_dir,
        selection_method=args.selection_method,
        copy_full_results=args.copy_full_results,
    )
    print(json.dumps(
        {
            "output_dir": str(args.output_dir.resolve()),
            "n_collected": manifest["n_collected"],
            "missing": manifest["missing"],
        },
        indent=2,
    ))
    return 1 if manifest["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
