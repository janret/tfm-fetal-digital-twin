#!/usr/bin/env python3
"""
Report how often PSS runs hit SA bounds during search and at the best solution.

Usage:
    python Optimization/analyze_pss_bound_hits.py
    python Optimization/analyze_pss_bound_hits.py --results-dir Optimization/pss_experiment_results
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_SA_CFG_PATH = _SCRIPT_DIR.parent / "SA" / "sa_constraints_config.json"


def _classify_xnorm(x: float) -> str:
    if x < 0:
        return "outside_low"
    if x > 1:
        return "outside_high"
    if x <= 0.05:
        return "near_low"
    if x >= 0.95:
        return "near_high"
    if x <= 0.15:
        return "low_quarter"
    if x >= 0.85:
        return "high_quarter"
    return "interior"


def _load_bounds() -> Dict[str, tuple]:
    cfg = json.loads(_SA_CFG_PATH.read_text(encoding="utf-8"))["parameters"]
    out = {}
    for pname, meta in cfg.items():
        mult = meta.get("variation", {}).get("bounds_multiplier")
        if mult and len(mult) == 2:
            out[pname] = (float(mult[0]), float(mult[1]))
    return out


def analyze(results_root: Path, output_dir: Path) -> None:
    bounds = _load_bounds()
    best_rows: List[dict] = []
    eval_rows: List[dict] = []

    for run_dir in sorted(results_root.iterdir()):
        if not run_dir.is_dir():
            continue
        m = re.match(r"^(?P<patient>\d+)_(?P<pss_set>[ABC])_seed(?P<seed>\d+)", run_dir.name)
        if not m:
            continue
        patient = m.group("patient")
        pss_set = m.group("pss_set")
        seed = int(m.group("seed"))

        log_path = run_dir / "optimization_log.csv"
        if log_path.exists():
            log = pd.read_csv(log_path)
            eval_rows.append(
                {
                    "patient": patient,
                    "pss_set": pss_set,
                    "seed": seed,
                    "n_evals": len(log),
                    "bounds_invalid_rate": float((log["invalid_reason"] == "bounds").mean()),
                    "solver_invalid_rate": float((log["invalid_reason"] == "solver").mean()),
                }
            )

        best_json = run_dir / "generation_states" / "best.json"
        if not best_json.exists():
            continue
        bj = json.loads(best_json.read_text(encoding="utf-8"))
        xnorm = bj.get("parameters", {}).get("normalized", {})
        for param, x in xnorm.items():
            lo_m, hi_m = bounds.get(param, (np.nan, np.nan))
            best_rows.append(
                {
                    "patient": patient,
                    "pss_set": pss_set,
                    "seed": seed,
                    "param": param,
                    "x_norm": float(x),
                    "status": _classify_xnorm(float(x)),
                    "lo_mult": lo_m,
                    "hi_mult": hi_m,
                    "global_best_objective": bj.get("global_best_objective"),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    best_df = pd.DataFrame(best_rows)
    eval_df = pd.DataFrame(eval_rows)

    best_path = output_dir / "pss_bound_hits_at_best.csv"
    eval_path = output_dir / "pss_bound_invalid_rates.csv"
    summary_path = output_dir / "pss_bound_hits_summary.md"

    best_df.to_csv(best_path, index=False)
    eval_df.to_csv(eval_path, index=False)

    lines = ["# PSS bound-hit analysis\n\n"]
    if not eval_df.empty:
        lines.append("## Eval invalid rates (search)\n\n")
        agg = (
            eval_df.groupby("pss_set")[["bounds_invalid_rate", "solver_invalid_rate"]]
            .agg(["mean", "max"])
            .round(4)
        )
        lines.append(agg.to_string())
        lines.append("\n\n")

    if not best_df.empty:
        lines.append("## Best solution x_norm status (0=lo SA bound, 0.5=nominal, 1=hi)\n\n")
        for pss_set in ["A", "B", "C"]:
            sub = best_df[best_df["pss_set"] == pss_set]
            if sub.empty:
                continue
            lines.append(f"### Set {pss_set}\n\n")
            lines.append(sub["status"].value_counts().to_string())
            lines.append("\n\n")
            lines.append("Mean x_norm by parameter (Set A only shown for all sets):\n\n")
            mean_x = (
                sub.groupby("param")["x_norm"]
                .agg(["mean", "min", "max", "count"])
                .sort_values("mean")
                .round(3)
            )
            lines.append(mean_x.to_string())
            lines.append("\n\n")

    summary_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {best_path} ({len(best_df)} rows)")
    print(f"Wrote {eval_path} ({len(eval_df)} rows)")
    print(f"Wrote {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SA bound hits in PSS runs")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_SCRIPT_DIR / "pss_experiment_results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_SCRIPT_DIR / "pss_results",
    )
    args = parser.parse_args()
    analyze(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
