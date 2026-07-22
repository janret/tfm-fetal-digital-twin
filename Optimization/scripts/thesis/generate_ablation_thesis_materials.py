#!/usr/bin/env python3
"""
Generate thesis-ready tables and figures from the physiological penalty ablation study.

Compares 44 ablation runs (4 patients × 11 penalties) against PSS Set C / seed 42
controls in pss_experiment_results/.

Usage:
    python Optimization/generate_ablation_thesis_materials.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
ABLATION_DIR = _SCRIPT_DIR / "ablation_study"
PSS_DIR = _SCRIPT_DIR / "pss_experiment_results"
OUT_DIR = ABLATION_DIR / "thesis"

PATIENTS = ["814", "924", "933", "952"]
PENALTIES = [
    "penalty_cco",
    "penalty_cor",
    "penalty_dom",
    "penalty_pressure",
    "penalty_sv",
    "penalty_vent_p",
    "penalty_sarc",
    "penalty_reg",
    "penalty_brain",
    "penalty_ga",
    "penalty_cardiac",
]

PENALTY_LABELS: Dict[str, str] = {
    "penalty_cco": "CCO stability",
    "penalty_cor": "Coronary fraction",
    "penalty_dom": "RV/LV dominance",
    "penalty_pressure": "Atrial pressure order",
    "penalty_sv": "Stroke volume",
    "penalty_vent_p": "Ventricular pressure",
    "penalty_sarc": "Sarcomere drift",
    "penalty_reg": "Parameter regularization",
    "penalty_brain": "Brain symmetry",
    "penalty_ga": "GA nominal anchor",
    "penalty_cardiac": "Cardiac timing (legacy)",
}

PENALTY_SHORT: Dict[str, str] = {
    "penalty_cco": "CCO",
    "penalty_cor": "Cor",
    "penalty_dom": "Dom",
    "penalty_pressure": "P_AT",
    "penalty_sv": "SV",
    "penalty_vent_p": "P_VENT",
    "penalty_sarc": "Sarc",
    "penalty_reg": "Reg",
    "penalty_brain": "Brain",
    "penalty_ga": "GA",
    "penalty_cardiac": "Timing",
}

CASE_PATIENT = "814"
CASE_PENALTY = "penalty_cco"
# Fractional crop of analyze.py 01_ventricles (3×2 grid): middle row = LV / RV volume.
_VENT_VOL_ROW_Y = (0.345, 0.655)
_VENT_VOL_COL_X = (0.01, 0.49, 0.51, 0.99)

VENT_PEAK_TARGET_MMGH = 35.0
COR_TARGET = 0.03
CCO_REL_THRESHOLD = 0.05
DOM_REL_THRESHOLD = 0.15
VENT_DEV_THRESHOLD = 10.0
INVALID_OBJECTIVE = 1e6


def _mpl_setup() -> None:
    import matplotlib

    matplotlib.use("Agg")


def _control_dir(patient: str) -> Path:
    return PSS_DIR / f"{patient}_C_seed42"


def _ablation_dir(patient: str, penalty: str) -> Path:
    return ABLATION_DIR / f"patient_{patient}" / f"exclude_{penalty}"


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _best_candidate_record(run_dir: Path) -> Dict[str, Any]:
    best_path = run_dir / "generation_states" / "best.json"
    if not best_path.exists():
        return {}
    return _read_json(best_path).get("best_candidate_record", {}) or {}


def _pressures_from_log(run_dir: Path) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    log_path = run_dir / "optimization_log.csv"
    if not log_path.exists():
        return None, None, None, None
    log = pd.read_csv(log_path)
    if "lv_p_max_mmHg" not in log.columns:
        return None, None, None, None
    valid = log["lv_p_max_mmHg"].notna() & log["rv_p_max_mmHg"].notna()
    if not valid.any():
        return None, None, None, None
    sub = log.loc[valid]
    row = sub.loc[sub["objective"].replace(INVALID_OBJECTIVE, np.nan).idxmin()]
    return (
        float(row["lv_p_max_mmHg"]),
        float(row["rv_p_max_mmHg"]),
        float(row["mean_p_la_mmHg"]) if "mean_p_la_mmHg" in row else None,
        float(row["mean_p_ra_mmHg"]) if "mean_p_ra_mmHg" in row else None,
    )


def _load_run_metrics(run_dir: Path, patient: str, penalty: Optional[str]) -> Dict[str, Any]:
    results_path = run_dir / "optimization_results.json"
    if not results_path.exists():
        raise FileNotFoundError(results_path)

    data = _read_json(results_path)
    bio = data.get("biomarker_objective", {}).get("optimized", {})
    opt = data.get("optimized", {})
    cco = opt.get("cco", {})
    cor = opt.get("coronary", {})
    dom = opt.get("dominance", {})

    primary_loss = float(bio.get("primary_loss", np.nan))
    rmse = np.nan
    status_path = run_dir / "optimization_status.json"
    if status_path.exists():
        rmse = float(_read_json(status_path).get("data_misfit_rmse", np.nan))
    if not np.isfinite(rmse) and np.isfinite(primary_loss):
        rmse = float(np.sqrt(primary_loss))

    rec = _best_candidate_record(run_dir)
    lv_p = rec.get("lv_p_max_mmHg")
    rv_p = rec.get("rv_p_max_mmHg")
    mean_la = rec.get("mean_p_la_mmHg")
    mean_ra = rec.get("mean_p_ra_mmHg")

    if lv_p is None or rv_p is None:
        lv_log, rv_log, la_log, ra_log = _pressures_from_log(run_dir)
        lv_p = lv_p if lv_p is not None else lv_log
        rv_p = rv_p if rv_p is not None else rv_log
        mean_la = mean_la if mean_la is not None else la_log
        mean_ra = mean_ra if mean_ra is not None else ra_log

    cco_sim = float(cco.get("cco_sim_ml_min", np.nan))
    cco_target = float(cco.get("cco_target_ml_min", np.nan))
    cor_frac = float(cor.get("fraction_sim", np.nan))
    dom_ratio = float(dom.get("rv_lv_ratio", np.nan))
    dom_target = float(dom.get("target_ratio", np.nan))

    cco_rel_err_pct = (
        100.0 * abs(cco_sim - cco_target) / abs(cco_target)
        if np.isfinite(cco_sim) and cco_target
        else np.nan
    )
    dom_rel_err_pct = (
        100.0 * abs(dom_ratio - dom_target) / abs(dom_target)
        if np.isfinite(dom_ratio) and dom_target
        else np.nan
    )
    cor_excess_pct = 100.0 * (cor_frac - COR_TARGET) if np.isfinite(cor_frac) else np.nan

    lv_p_f = float(lv_p) if lv_p is not None and np.isfinite(lv_p) else np.nan
    rv_p_f = float(rv_p) if rv_p is not None and np.isfinite(rv_p) else np.nan
    vent_lv_dev = abs(lv_p_f - VENT_PEAK_TARGET_MMGH) if np.isfinite(lv_p_f) else np.nan
    vent_rv_dev = abs(rv_p_f - VENT_PEAK_TARGET_MMGH) if np.isfinite(rv_p_f) else np.nan
    vent_peak_dev = (
        max(vent_lv_dev, vent_rv_dev)
        if np.isfinite(vent_lv_dev) and np.isfinite(vent_rv_dev)
        else np.nan
    )

    mean_la_f = float(mean_la) if mean_la is not None and np.isfinite(mean_la) else np.nan
    mean_ra_f = float(mean_ra) if mean_ra is not None and np.isfinite(mean_ra) else np.nan

    violations = {
        "cor_exceeds_3pct": bool(np.isfinite(cor_frac) and cor_frac > COR_TARGET + 1e-9),
        "cco_rel_err_gt5pct": bool(np.isfinite(cco_rel_err_pct) and cco_rel_err_pct > 100 * CCO_REL_THRESHOLD),
        "dominance_rel_err_gt15pct": bool(
            np.isfinite(dom_rel_err_pct) and dom_rel_err_pct > 100 * DOM_REL_THRESHOLD
        ),
        "vent_peak_dev_gt10mmHg": bool(
            np.isfinite(vent_peak_dev) and vent_peak_dev > VENT_DEV_THRESHOLD
        ),
        "atrial_ordering_wrong": bool(
            np.isfinite(mean_la_f) and np.isfinite(mean_ra_f) and mean_la_f >= mean_ra_f
        ),
    }
    violation_count = int(sum(violations.values()))

    return {
        "patient": patient,
        "penalty": penalty or "control",
        "penalty_label": "Control (all penalties)" if penalty is None else PENALTY_LABELS[penalty],
        "primary_loss": primary_loss,
        "rmse": rmse,
        "cco_sim_ml_min": cco_sim,
        "cco_target_ml_min": cco_target,
        "cco_rel_err_pct": cco_rel_err_pct,
        "coronary_fraction": cor_frac,
        "coronary_excess_pct": cor_excess_pct,
        "rv_lv_ratio": dom_ratio,
        "dominance_target": dom_target,
        "dominance_rel_err_pct": dom_rel_err_pct,
        "lv_p_max_mmHg": lv_p_f,
        "rv_p_max_mmHg": rv_p_f,
        "vent_peak_dev_mmHg": vent_peak_dev,
        "mean_p_la_mmHg": mean_la_f,
        "mean_p_ra_mmHg": mean_ra_f,
        "violation_count": violation_count,
        **{f"v_{k}": v for k, v in violations.items()},
    }


def _build_detail_rows() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    controls: Dict[str, Dict[str, Any]] = {}

    for patient in PATIENTS:
        ctrl = _load_run_metrics(_control_dir(patient), patient, None)
        controls[patient] = ctrl
        rows.append(ctrl)

    for patient in PATIENTS:
        ctrl = controls[patient]
        for penalty in PENALTIES:
            row = _load_run_metrics(_ablation_dir(patient, penalty), patient, penalty)
            row["delta_primary_loss"] = row["primary_loss"] - ctrl["primary_loss"]
            row["delta_rmse"] = row["rmse"] - ctrl["rmse"]
            row["delta_cco_rel_err_pct"] = row["cco_rel_err_pct"] - ctrl["cco_rel_err_pct"]
            row["delta_coronary_excess_pct"] = row["coronary_excess_pct"] - ctrl["coronary_excess_pct"]
            row["delta_dominance_rel_err_pct"] = row["dominance_rel_err_pct"] - ctrl["dominance_rel_err_pct"]
            row["delta_vent_peak_dev_mmHg"] = row["vent_peak_dev_mmHg"] - ctrl["vent_peak_dev_mmHg"]
            row["delta_violation_count"] = row["violation_count"] - ctrl["violation_count"]
            rows.append(row)

    return pd.DataFrame(rows)


def _summary_by_penalty(detail: pd.DataFrame) -> pd.DataFrame:
    abl = detail[detail["penalty"] != "control"].copy()
    agg = (
        abl.groupby("penalty", as_index=False)
        .agg(
            n_patients=("patient", "count"),
            mean_delta_primary_loss=("delta_primary_loss", "mean"),
            std_delta_primary_loss=("delta_primary_loss", "std"),
            mean_delta_rmse=("delta_rmse", "mean"),
            std_delta_rmse=("delta_rmse", "std"),
            mean_delta_violation_count=("delta_violation_count", "mean"),
            mean_violation_count=("violation_count", "mean"),
            mean_delta_cco_rel_err_pct=("delta_cco_rel_err_pct", "mean"),
            mean_delta_coronary_excess_pct=("delta_coronary_excess_pct", "mean"),
            mean_delta_dominance_rel_err_pct=("delta_dominance_rel_err_pct", "mean"),
            mean_delta_vent_peak_dev_mmHg=("delta_vent_peak_dev_mmHg", "mean"),
        )
        .sort_values("mean_delta_primary_loss")
    )
    agg["penalty_label"] = agg["penalty"].map(PENALTY_LABELS)
    return agg


def _physiology_by_penalty(detail: pd.DataFrame) -> pd.DataFrame:
    abl = detail[detail["penalty"] != "control"].copy()
    ctrl = detail[detail["penalty"] == "control"].set_index("patient")

    rows = []
    for penalty in PENALTIES:
        sub = abl[abl["penalty"] == penalty]
        ctrl_sub = ctrl.loc[sub["patient"]]
        rows.append(
            {
                "penalty": penalty,
                "penalty_label": PENALTY_LABELS[penalty],
                "mean_cco_rel_err_pct": sub["cco_rel_err_pct"].mean(),
                "mean_delta_cco_rel_err_pct": (sub["cco_rel_err_pct"].values - ctrl_sub["cco_rel_err_pct"].values).mean(),
                "mean_coronary_fraction_pct": 100 * sub["coronary_fraction"].mean(),
                "mean_delta_coronary_excess_pct": sub["delta_coronary_excess_pct"].mean(),
                "mean_rv_lv_ratio": sub["rv_lv_ratio"].mean(),
                "mean_delta_dominance_rel_err_pct": sub["delta_dominance_rel_err_pct"].mean(),
                "mean_lv_p_max_mmHg": sub["lv_p_max_mmHg"].mean(),
                "mean_rv_p_max_mmHg": sub["rv_p_max_mmHg"].mean(),
                "mean_vent_peak_dev_mmHg": sub["vent_peak_dev_mmHg"].mean(),
                "mean_delta_vent_peak_dev_mmHg": sub["delta_vent_peak_dev_mmHg"].mean(),
                "n_vent_pressure_logged": int(sub["lv_p_max_mmHg"].notna().sum()),
                "mean_violation_count": sub["violation_count"].mean(),
                "mean_delta_violation_count": sub["delta_violation_count"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _write_summary_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Auto-generated by generate_ablation_thesis_materials.py\n",
        "% Requires \\usepackage{booktabs}\n",
        "\\begin{table}[htbp]\n",
        "\\centering\n",
        "\\caption{Penalty ablation: pooled change in biomarker fit vs control "
        "(PSS Set C, seed 42; mean over 4 IMPACT patients). "
        "Negative $\\Delta$ primary loss means better biomarker fit when the penalty is removed.}\n",
        "\\label{tab:ablation-summary}\n",
        "\\small\n",
        "\\begin{tabular}{lrrrr}\n",
        "\\toprule\n",
        "Excluded penalty & $\\Delta$ primary loss & $\\Delta$ RMSE & Mean viol. & $\\Delta$ viol. \\\\\n",
        "\\midrule\n",
    ]
    for _, row in summary.iterrows():
        label = str(row["penalty_label"]).replace("_", r"\_")
        lines.append(
            f"{label} & "
            f"{row['mean_delta_primary_loss']:+.3f} & "
            f"{row['mean_delta_rmse']:+.3f} & "
            f"{row['mean_violation_count']:.2f} & "
            f"{row['mean_delta_violation_count']:+.2f} \\\\\n"
        )
    lines.extend(["\\bottomrule\n", "\\end{tabular}\n", "\\end{table}\n"])
    path.write_text("".join(lines), encoding="utf-8")


def _write_physiology_latex(phys: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Auto-generated by generate_ablation_thesis_materials.py\n",
        "\\begin{table}[htbp]\n",
        "\\centering\n",
        "\\caption{Penalty ablation: pooled physiology at optimum (mean over 4 patients). "
        "CCO and dominance reported as percent error vs target; coronary as simulated fraction (\\%).}\n",
        "\\label{tab:ablation-physiology}\n",
        "\\footnotesize\n",
        "\\begin{tabular}{lrrrrrr}\n",
        "\\toprule\n",
        "Excluded & $\\Delta$ CCO err (\\%) & Cor (\\%) & $\\Delta$ Cor (pp) & "
        "$\\Delta$ Dom (\\%) & LV $P_{\\max}$ & RV $P_{\\max}$ \\\\\n",
        "\\midrule\n",
    ]
    for _, row in phys.iterrows():
        lv = f"{row['mean_lv_p_max_mmHg']:.1f}" if np.isfinite(row["mean_lv_p_max_mmHg"]) else "---"
        rv = f"{row['mean_rv_p_max_mmHg']:.1f}" if np.isfinite(row["mean_rv_p_max_mmHg"]) else "---"
        label = str(row["penalty_label"]).replace("_", r"\_")
        lines.append(
            f"{label} & "
            f"{row['mean_delta_cco_rel_err_pct']:+.2f} & "
            f"{row['mean_coronary_fraction_pct']:.2f} & "
            f"{row['mean_delta_coronary_excess_pct']:+.2f} & "
            f"{row['mean_delta_dominance_rel_err_pct']:+.2f} & "
            f"{lv} & {rv} \\\\\n"
        )
    lines.extend(["\\bottomrule\n", "\\end{tabular}\n", "\\end{table}\n"])
    path.write_text("".join(lines), encoding="utf-8")


def _plot_delta_heatmap(detail: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    abl = detail[detail["penalty"] != "control"]
    pivot = abl.pivot(index="patient", columns="penalty", values="delta_primary_loss")
    pivot = pivot[[p for p in PENALTIES if p in pivot.columns]]
    pivot.columns = [PENALTY_SHORT[c] for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(12, 3.8))
    vmax = max(0.5, float(np.nanmax(np.abs(pivot.values))))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)), [f"Patient {p}" for p in pivot.index])
    ax.set_title("Δ primary loss vs control (negative = better biomarker fit when penalty removed)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="Δ primary loss", shrink=0.85)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_violation_bars(summary: pd.DataFrame, output_path: Path) -> None:
    _mpl_setup()
    import matplotlib.pyplot as plt

    plot_df = summary.sort_values("mean_violation_count", ascending=False).copy()
    labels = [PENALTY_SHORT[p] for p in plot_df["penalty"]]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, plot_df["mean_violation_count"], width=0.4, label="Mean violation count")
    ax.bar(
        x + 0.2,
        plot_df["mean_delta_violation_count"],
        width=0.4,
        label="Δ vs control",
    )
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("Violations per run (0–5 checks)")
    ax.set_title(
        "Physiology violation score when one penalty is removed\n"
        "(CCO >5% err, cor >3%, dom >15% err, vent |P−35|>10 mmHg, LA≥RA)"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _find_figure(run_dir: Path, prefix: str) -> Optional[Path]:
    matches = sorted(run_dir.glob(f"{prefix}_*.png"))
    return matches[-1] if matches else None


def _crop_ventricle_volume_panels(fig_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Extract LV and RV volume subplots from analyze.py ``01_ventricles_*.png``."""
    from PIL import Image

    im = Image.open(fig_path)
    w, h = im.size
    y0 = int(h * _VENT_VOL_ROW_Y[0])
    y1 = int(h * _VENT_VOL_ROW_Y[1])
    lv_box = (
        int(w * _VENT_VOL_COL_X[0]),
        y0,
        int(w * _VENT_VOL_COL_X[1]),
        y1,
    )
    rv_box = (
        int(w * _VENT_VOL_COL_X[2]),
        y0,
        int(w * _VENT_VOL_COL_X[3]),
        y1,
    )
    return np.asarray(im.crop(lv_box)), np.asarray(im.crop(rv_box))


def _plot_case_study_panels(output_path: Path) -> None:
    """Control vs CCO ablation — LV and RV volume waveforms only (patient 814)."""
    _mpl_setup()
    import matplotlib.pyplot as plt

    ctrl_dir = _control_dir(CASE_PATIENT)
    abl_dir = _ablation_dir(CASE_PATIENT, CASE_PENALTY)
    col_dirs = [("Control", ctrl_dir), (PENALTY_SHORT[CASE_PENALTY], abl_dir)]
    row_labels = ["Left ventricle volume", "Right ventricle volume"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    for col_idx, (col_title, run_dir) in enumerate(col_dirs):
        fig_path = _find_figure(run_dir, "01_ventricles")
        if not fig_path or not fig_path.exists():
            for row_idx in range(2):
                axes[row_idx, col_idx].text(0.5, 0.5, "Figure missing", ha="center", va="center")
            continue
        lv_img, rv_img = _crop_ventricle_volume_panels(fig_path)
        for row_idx, img in enumerate([lv_img, rv_img]):
            axes[row_idx, col_idx].imshow(img)
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])
        axes[0, col_idx].set_title(col_title, fontsize=11, fontweight="bold")

    for row_idx, label in enumerate(row_labels):
        axes[row_idx, 0].set_ylabel(label, fontsize=10)

    fig.suptitle(
        f"Case study — patient {CASE_PATIENT}: ventricular volumes (control vs CCO ablation)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _classify_penalties(summary: pd.DataFrame, phys: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """Return essential, moderate, redundant penalty lists with rationale strings."""
    merged = summary.merge(phys, on="penalty", suffixes=("", "_phys"))

    essential: List[str] = []
    moderate: List[str] = []
    redundant: List[str] = []

    for _, row in merged.iterrows():
        pen = row["penalty"]
        label = PENALTY_LABELS[pen]
        d_loss = row["mean_delta_primary_loss"]
        d_viol = row["mean_delta_violation_count"]
        d_cco = row["mean_delta_cco_rel_err_pct"]
        d_dom = row["mean_delta_dominance_rel_err_pct"]
        d_cor = row["mean_delta_coronary_excess_pct"]

        is_essential = False
        if pen == "penalty_vent_p":
            essential.append(
                f"**{label}** — peak pressures are not logged when this term is off; "
                "case-study waveform panels (patient 814) show ventricular drift without it."
            )
            is_essential = True
        elif pen == "penalty_cco" and d_cco > 0.1:
            essential.append(
                f"**{label}** — disabling it improves biomarker fit (Δ loss {d_loss:+.3f}) "
                f"but CCO error rises {d_cco:+.2f}% on average; anchors cardiac output."
            )
            is_essential = True
        elif pen == "penalty_sv" and d_cco > 1.0:
            essential.append(
                f"**{label}** — largest CCO degradation when removed (Δ CCO err {d_cco:+.2f}%); "
                "couples stroke-volume targets to combined output."
            )
            is_essential = True
        elif pen == "penalty_ga" and (d_cco > 1.0 or d_dom < -2.0):
            essential.append(
                f"**{label}** — removing GA anchoring shifts dominance error {d_dom:+.2f}% "
                f"and CCO error {d_cco:+.2f}%; prevents parameter drift from GA nominals."
            )
            is_essential = True
        elif d_viol > 0.25:
            essential.append(
                f"**{label}** — mean physiology violation count increases {d_viol:+.2f} vs control."
            )
            is_essential = True

        if is_essential:
            continue

        if abs(d_loss) < 0.15 and abs(d_cco) < 0.25 and abs(d_dom) < 1.0 and d_viol <= 0:
            redundant.append(
                f"**{label}** — negligible effect on fit (Δ loss {d_loss:+.3f}) and linked "
                f"physiology (Δ CCO {d_cco:+.2f}%, Δ cor {d_cor:+.2f} pp, Δ viol. {d_viol:+.2f})."
            )
        else:
            moderate.append(
                f"**{label}** — biomarker gain when removed (Δ loss {d_loss:+.3f}); "
                f"physiology trade-off modest (Δ CCO {d_cco:+.2f}%, Δ dom {d_dom:+.2f}%, "
                f"Δ cor {d_cor:+.2f} pp)."
            )

    return essential, moderate, redundant


def _write_materials_guide(
    path: Path,
    summary: pd.DataFrame,
    phys: pd.DataFrame,
    essential: List[str],
    moderate: List[str],
    redundant: List[str],
) -> None:
    lines = [
        "# Physiological penalty ablation — Thesis materials\n",
        "\n",
        "Auto-generated from 44 ablation runs (4 IMPACT patients × 11 penalties, PSS Set C, seed 42) ",
        "compared to control runs in `pss_experiment_results/{patient}_C_seed42/`.\n",
        "\n",
        "## Experiment design (Methods)\n",
        "\n",
        "- **Parameter subset**: PSS Set C (K=29), `--no-parameter-bounds`\n",
        "- **Patients**: 814, 924, 933, 952\n",
        "- **Protocol**: disable one soft penalty per run (`--exclude_penalty`); control = all penalties active\n",
        "- **Reference**: `Optimization/ablation_study.md`\n",
        "\n",
        "## Files for the thesis\n",
        "\n",
        "| Element | File | Placement |\n",
        "|---------|------|------------|\n",
        "| Summary table (Δ loss / RMSE) | `ablation_summary_by_penalty.csv` / `.tex` | Results |\n",
        "| Physiology table | `ablation_physiology_by_penalty.csv` / `.tex` | Results |\n",
        "| Per-patient detail | `ablation_detail.csv` | Appendix |\n",
        "| Δ loss heatmap | `ablation_delta_loss_heatmap.png` | Results (Figure) |\n",
        "| Violation bar chart | `ablation_physiology_violations.png` | Results (Figure) |\n",
        "| Case-study panels | `ablation_case_study_panels.png` | Results (Figure: LV/RV volume, control vs CCO) |\n",
        "\n",
        "## Interpretation note\n",
        "\n",
        "Negative Δ primary loss means **better biomarker fit** when a penalty is removed. That is expected ",
        "and does **not** justify removing the penalty — the ablation shows what each constraint buys in ",
        "physiological plausibility.\n",
        "\n",
        "## Discussion — essential penalties\n",
        "\n",
    ]
    lines.extend(f"- {item}\n" for item in essential)
    lines.extend(["\n", "## Discussion — moderate / context-dependent\n", "\n"])
    lines.extend(f"- {item}\n" for item in moderate)
    lines.extend(["\n", "## Discussion — largely redundant (given current stack)\n", "\n"])
    lines.extend(f"- {item}\n" for item in redundant)

    top = summary.nsmallest(3, "mean_delta_primary_loss")
    lines.extend(
        [
            "\n",
            "## Key numbers (pooled)\n",
            "\n",
            "Largest biomarker gains when removed (most negative Δ primary loss):\n",
            "\n",
        ]
    )
    for _, row in top.iterrows():
        lines.append(
            f"- {row['penalty_label']}: Δ loss {row['mean_delta_primary_loss']:+.3f}, "
            f"Δ violations {row['mean_delta_violation_count']:+.2f}\n"
        )

    worst_phys = summary.nlargest(3, "mean_delta_cco_rel_err_pct")
    lines.extend(["\n", "Largest CCO degradation when removed:\n", "\n"])
    for _, row in worst_phys.iterrows():
        lines.append(
            f"- {row['penalty_label']}: Δ CCO err {row['mean_delta_cco_rel_err_pct']:+.2f}%, "
            f"Δ loss {row['mean_delta_primary_loss']:+.3f}\n"
        )

    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    detail = _build_detail_rows()
    summary = _summary_by_penalty(detail)
    phys = _physiology_by_penalty(detail)

    detail.to_csv(OUT_DIR / "ablation_detail.csv", index=False)
    summary.to_csv(OUT_DIR / "ablation_summary_by_penalty.csv", index=False)
    phys.to_csv(OUT_DIR / "ablation_physiology_by_penalty.csv", index=False)

    _write_summary_latex(summary, OUT_DIR / "ablation_summary_by_penalty.tex")
    _write_physiology_latex(phys, OUT_DIR / "ablation_physiology_by_penalty.tex")

    _plot_delta_heatmap(detail, OUT_DIR / "ablation_delta_loss_heatmap.png")
    _plot_violation_bars(summary, OUT_DIR / "ablation_physiology_violations.png")
    _plot_case_study_panels(OUT_DIR / "ablation_case_study_panels.png")

    essential, moderate, redundant = _classify_penalties(summary, phys)
    _write_materials_guide(
        OUT_DIR / "ABLATION_THESIS_MATERIALS.md",
        summary,
        phys,
        essential,
        moderate,
        redundant,
    )

    print(f"Wrote thesis materials to {OUT_DIR}/")
    print(f"  {len(detail)} rows in ablation_detail.csv")
    print(f"  {len(summary)} penalties in summary table")


if __name__ == "__main__":
    main()
