#!/usr/bin/env python3
"""Visualize and explore NSGA-II Pareto fronts; optional manual solution export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pareto_utils import (
    ANGLE_INDEPENDENT_METRICS,
    TIMING_METRICS,
    export_knee_optimization_results,
    normalize_objectives,
    select_index,
)
from moo_constraints import is_feasible


def _load_pareto(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _objective_labels(payload: dict) -> list[str]:
    formulation = payload.get("formulation") or {}
    names = list(formulation.get("objective_names") or [])
    if names:
        return names
    F = np.asarray(payload["F_raw"], dtype=np.float64)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    return [f"f{k + 1}" for k in range(F.shape[1])]


def export_solutions_table(payload: dict, out_csv: Path) -> None:
    import csv

    X = np.asarray(payload["X"], dtype=np.float64)
    F = np.asarray(payload["F_raw"], dtype=np.float64)
    G = np.asarray(payload["G"], dtype=np.float64)
    records = payload.get("records") or []
    names = payload.get("parameter_names") or []
    objective_labels = _objective_labels(payload)
    rows = []
    for i in range(X.shape[0]):
        rec = records[i] if i < len(records) else {}
        row = {
            "index": i,
            "feasible": is_feasible(G[i]),
        }
        for j, label in enumerate(objective_labels):
            row[f"f_{label}"] = F[i, j] if F.shape[1] > j else float("nan")
        for m in (*ANGLE_INDEPENDENT_METRICS, *TIMING_METRICS):
            if m in rec:
                row[m] = rec[m]
        for j, pname in enumerate(names):
            row[f"norm_{pname.split('.')[-1]}"] = X[i, j]
        rows.append(row)
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_pareto(payload: dict, output_dir: Path, selected_index) -> None:
    F = np.asarray(payload["F_raw"], dtype=np.float64)
    feasible = np.asarray(payload.get("feasible_mask") or [is_feasible(g) for g in payload["G"]])
    F_norm = np.asarray(payload.get("F_normalized") or normalize_objectives(F, feasible_mask=feasible))
    formulation = payload.get("formulation") or {}
    mode = str(formulation.get("mode", "grouped")).lower()
    objective_labels = _objective_labels(payload)

    if selected_index is None:
        meta_path = output_dir / "moo_meta.json"
        if meta_path.is_file():
            with open(meta_path, encoding="utf-8") as fh:
                selected_index = int(json.load(fh)["selection"]["selected_index"])
        else:
            selected_index = select_index(
                F,
                feasible_mask=feasible,
                formulation=formulation,
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    if F.shape[1] >= 3 and mode == "grouped":
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(F[:, 0], F[:, 1], F[:, 2], c=feasible.astype(float), cmap="coolwarm", alpha=0.7)
        ax.scatter(
            F[selected_index, 0],
            F[selected_index, 1],
            F[selected_index, 2],
            c="gold",
            s=120,
            marker="*",
            label="selected",
        )
        ax.set_xlabel(objective_labels[0] if len(objective_labels) > 0 else "f1")
        ax.set_ylabel(objective_labels[1] if len(objective_labels) > 1 else "f2")
        ax.set_zlabel(objective_labels[2] if len(objective_labels) > 2 else "f3")
        ax.legend()
        fig.savefig(output_dir / "pareto_3d.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    n_obj = F.shape[1]
    max_pairs = 12
    pair_indices: list[tuple[int, int]] = []
    if mode == "grouped" and n_obj >= 3:
        pair_indices = [(0, 1), (0, 2), (1, 2)]
    else:
        for i in range(n_obj):
            for j in range(i + 1, n_obj):
                pair_indices.append((i, j))
                if len(pair_indices) >= max_pairs:
                    break
            if len(pair_indices) >= max_pairs:
                break

    for i, j in pair_indices:
        if F.shape[1] <= max(i, j):
            continue
        label_i = objective_labels[i] if i < len(objective_labels) else f"f{i + 1}"
        label_j = objective_labels[j] if j < len(objective_labels) else f"f{j + 1}"
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(F[feasible, i], F[feasible, j], alpha=0.7, label="feasible")
        infeas = ~feasible
        if np.any(infeas):
            ax.scatter(F[infeas, i], F[infeas, j], alpha=0.4, marker="x", label="infeasible")
        ax.scatter(
            F[selected_index, i],
            F[selected_index, j],
            c="gold",
            s=120,
            marker="*",
            label="selected",
        )
        ax.set_xlabel(label_i)
        ax.set_ylabel(label_j)
        ax.legend()
        safe_name = f"pareto_{label_i}_vs_{label_j}".replace("/", "_")
        fig.savefig(output_dir / f"{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    if len(pair_indices) > 3:
        n_cols = min(4, len(pair_indices))
        n_rows = int(np.ceil(len(pair_indices) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax_idx, (i, j) in enumerate(pair_indices):
            ax = axes_flat[ax_idx]
            ax.scatter(F[feasible, i], F[feasible, j], alpha=0.6, s=18)
            ax.scatter(
                F[selected_index, i],
                F[selected_index, j],
                c="gold",
                s=80,
                marker="*",
            )
            label_i = objective_labels[i] if i < len(objective_labels) else f"f{i + 1}"
            label_j = objective_labels[j] if j < len(objective_labels) else f"f{j + 1}"
            ax.set_xlabel(label_i, fontsize=8)
            ax.set_ylabel(label_j, fontsize=8)
        for ax_idx in range(len(pair_indices), len(axes_flat)):
            axes_flat[ax_idx].axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / "pareto_pairwise.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(10, F_norm.shape[1] * 0.8), 5))
    for idx in range(F_norm.shape[0]):
        style = "-" if feasible[idx] else ":"
        alpha = 1.0 if idx == selected_index else 0.35
        lw = 2.5 if idx == selected_index else 1.0
        ax.plot(range(F_norm.shape[1]), F_norm[idx], style, alpha=alpha, linewidth=lw)
    ax.set_xticks(range(F_norm.shape[1]))
    ax.set_xticklabels(objective_labels, rotation=45, ha="right")
    ax.set_ylabel("normalized objective")
    ax.set_title("Parallel coordinates (normalized)")
    fig.savefig(output_dir / "pareto_parallel_coords.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Explore MOO Pareto front artifacts.")
    p.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing pareto_front.json",
    )
    p.add_argument("--select-index", type=int, default=None)
    p.add_argument("--select-method", default="knee")
    p.add_argument(
        "--export-selected",
        action="store_true",
        help="Write optimization_results_selected.json for analyze.py",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pareto_path = args.results_dir / "pareto_front.json"
    if not pareto_path.is_file():
        raise SystemExit(f"Missing {pareto_path}")

    payload = _load_pareto(pareto_path)
    F = np.asarray(payload["F_raw"], dtype=np.float64)
    feasible = np.asarray(payload.get("feasible_mask") or [is_feasible(g) for g in payload["G"]])
    formulation = payload.get("formulation") or {}

    selected = (
        args.select_index
        if args.select_index is not None
        else select_index(
            F,
            method=args.select_method,
            feasible_mask=feasible,
            formulation=formulation,
        )
    )

    export_solutions_table(payload, args.results_dir / "pareto_solutions_table.csv")
    plot_pareto(payload, args.results_dir, selected)

    if args.export_selected or args.select_index is not None:
        export_knee_optimization_results(
            pareto_payload=payload,
            selected_index=int(selected),
            output_path=args.results_dir / "optimization_results_selected.json",
        )
        print(f"Exported selection index {selected} -> optimization_results_selected.json")

    print(f"Pareto plots and CSV written under {args.results_dir}")


if __name__ == "__main__":
    main()
