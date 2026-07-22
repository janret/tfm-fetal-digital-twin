#!/usr/bin/env python3
"""
Finalize an interrupted MOO run from pareto_states/generation_XXXX.json.

Builds pareto_front.json and moo_meta.json from the snapshot, optionally
re-evaluates Pareto members (default: knee only) for optimization_results.json.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from moo_constraints import is_feasible
from pareto_utils import (
    build_moo_meta,
    export_knee_optimization_results,
    save_pareto_front,
    select_index,
)

logger = logging.getLogger("export_moo_snapshot")


def _parse_patient_id_from_dir(results_dir: Path) -> int:
    name = results_dir.name.split("_")[0]
    return int(name)


def _resolve_formulation(
    results_dir: Path,
    F: np.ndarray,
    *,
    opt_module: Any,
) -> Dict[str, Any]:
    """Build formulation dict from moo_meta, terminal log, or objective dimension."""
    meta_path = results_dir / "moo_meta.json"
    if meta_path.is_file():
        with open(meta_path, encoding="utf-8") as fh:
            formulation = dict(json.load(fh).get("formulation") or {})
        if formulation.get("objective_names"):
            return formulation

    parsed = _parse_formulation_from_terminal_log(results_dir)
    if parsed:
        logger.info(
            "Formulation from terminal_output.log: mode=%s n_obj=%d",
            parsed.get("mode"),
            parsed.get("n_obj"),
        )
        return parsed

    n_obj = int(F.shape[1]) if F.ndim == 2 else int(F.shape[0])
    include_velocity = n_obj > 10 if n_obj != 3 else True

    if n_obj == 3:
        return {
            "mode": opt_module.MOO_OBJECTIVE_FORMULATION_GROUPED,
            "n_obj": 3,
            "objective_names": list(opt_module.MOO_GROUPED_OBJECTIVE_NAMES),
            "include_velocity_objectives": include_velocity,
            "objective_groups": list(opt_module.MOO_GROUPED_OBJECTIVE_NAMES),
            "lambda_dimensionless": 2.0,
            "lambda_velocity": 1.0,
            "lambda_timing": 1.0,
        }

    active_targets = dict(opt_module.TARGETS)
    timing_targets = dict(opt_module.CARDIAC_TIMING_TARGETS)
    if not include_velocity:
        active_targets = {
            k: v
            for k, v in active_targets.items()
            if k not in opt_module.VELOCITY_TARGET_METRICS
        }
        timing_targets = {}
    moo_plan = opt_module.resolve_moo_objective_plan(
        active_targets,
        timing_targets,
        use_cardiac_timing_constraint=bool(timing_targets),
        formulation=opt_module.MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
    )
    return {
        "mode": moo_plan.formulation,
        "n_obj": moo_plan.n_obj,
        "objective_names": list(moo_plan.objective_names),
        "include_velocity_objectives": include_velocity,
        "objective_groups": list(moo_plan.objective_names),
        "lambda_dimensionless": 2.0,
        "lambda_velocity": 1.0,
        "lambda_timing": 1.0,
    }


def has_exportable_snapshot(results_dir: Path) -> bool:
    pareto_dir = Path(results_dir) / "pareto_states"
    return pareto_dir.is_dir() and bool(list(pareto_dir.glob("generation_*.json")))


def try_export_if_missing(
    results_dir: Path,
    *,
    patient_id: Optional[int] = None,
    clinical_xlsx: Optional[Path] = None,
    re_eval: str = "knee",
    selection_method: str = "knee",
    t_final: float = 20.0,
    termination_reason: str = "exported_from_snapshot",
) -> Optional[Dict[str, Any]]:
    """
    Export optimization_results.json from the latest pareto snapshot if missing.

    Returns export summary dict on success, None if already exported or no snapshots.
    """
    results_dir = Path(results_dir).resolve()
    if (results_dir / "optimization_results.json").is_file():
        return None
    if not has_exportable_snapshot(results_dir):
        return None
    pid = int(patient_id) if patient_id is not None else _parse_patient_id_from_dir(results_dir)
    xlsx = clinical_xlsx or (
        Path(__file__).resolve().parent / "excels" / "IMPACT_optimisation_patients.xlsx"
    )
    logger.info("Exporting MOO results from snapshot: %s (patient %s)", results_dir, pid)
    return export_from_snapshot(
        results_dir,
        patient_id=pid,
        clinical_xlsx=xlsx,
        re_eval=re_eval,
        selection_method=selection_method,
        t_final=t_final,
        termination_reason=termination_reason,
    )


def _latest_snapshot_path(pareto_dir: Path) -> Path:
    candidates = sorted(pareto_dir.glob("generation_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No generation snapshots in {pareto_dir}")
    return candidates[-1]


def _load_snapshot(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _parse_formulation_from_terminal_log(results_dir: Path) -> Optional[Dict[str, Any]]:
    """Read the last MOO formulation block from terminal_output.log (handles reused dirs)."""
    log_path = results_dir / "terminal_output.log"
    if not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    mode_matches = list(
        re.finditer(
            r"MOO formulation: mode=(\w+) n_obj=(\d+) include_velocity_objectives=(True|False)",
            text,
        )
    )
    name_matches = list(re.finditer(r"MOO objective names: (\[.*?\])", text))
    if not mode_matches or not name_matches:
        return None
    mode_m = mode_matches[-1]
    names_m = name_matches[-1]
    objective_names = ast.literal_eval(names_m.group(1))
    include_velocity = mode_m.group(3) == "True"
    mode = mode_m.group(1)
    n_obj = int(mode_m.group(2))
    import optimise as opt

    timing_in_obj = any(n in opt.CARDIAC_TIMING_ACTIVE_KEYS for n in objective_names)
    return {
        "mode": mode,
        "n_obj": n_obj,
        "objective_names": list(objective_names),
        "include_velocity_objectives": include_velocity,
        "objective_groups": list(objective_names),
        "lambda_dimensionless": 2.0,
        "lambda_velocity": 1.0,
        "lambda_timing": 1.0,
        "use_cardiac_timing_constraint": timing_in_obj,
    }


def _build_worker_cfg(
    opt,
    *,
    t_final: float,
    n_workers: int,
    moo_objective_formulation: str = "grouped",
    include_velocity_objectives: bool = True,
    use_cardiac_timing_constraint: bool = True,
    moo_objective_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Mirror moo_run worker_cfg for batch re-evaluation."""
    active_targets = dict(opt.TARGETS)
    if not include_velocity_objectives:
        active_targets = {
            k: v for k, v in active_targets.items() if k not in opt.VELOCITY_TARGET_METRICS
        }
    active_weights = {k: v for k, v in opt.OBJECTIVE_WEIGHTS.items() if k in active_targets}
    timing_targets = (
        dict(opt.CARDIAC_TIMING_TARGETS)
        if use_cardiac_timing_constraint
        else {}
    )
    moo_plan = opt.resolve_moo_objective_plan(
        active_targets,
        timing_targets,
        use_cardiac_timing_constraint=use_cardiac_timing_constraint,
        formulation=moo_objective_formulation,
    )
    if moo_objective_names:
        moo_plan = opt.MooObjectivePlan(
            formulation=moo_plan.formulation,
            objective_names=list(moo_objective_names),
            n_obj=len(moo_objective_names),
        )

    timing_in_primary = bool(timing_targets)
    active_biomarkers = opt._active_optimization_metrics(
        active_targets,
        timing_targets if use_cardiac_timing_constraint else {},
    )
    n_penalties_or_constraints = opt.count_active_penalties_and_constraints(
        use_cco_constraint=True,
        use_coronary_constraint=True,
        use_dominance_constraint=True,
        use_pressure_constraint=True,
        use_sv_constraint=True,
        use_ventricular_pressure_constraint=True,
        use_sarc_reg=False,
        use_param_reg=True,
        use_brain_symmetry=True,
        use_ga_param_reg=True,
        lambda_cardiac_timing=0.0,
        timing_in_primary=timing_in_primary,
        for_moo=True,
    )
    opt_param_names, _param_selection_meta = opt._select_patient_opt_parameters(
        active_biomarkers,
        n_penalties_or_constraints=n_penalties_or_constraints,
        for_moo=True,
    )
    opt_param_names, opt_param_bounds_mult = opt.get_optimization_parameter_setup(opt_param_names)

    interface = opt._CellMLModel(
        opt._MODEL_PATH,
        opt._INCLUDE_DIR,
        opt._LIB_DIR,
        suppress_solver_stderr=True,
    )
    interface.load_model()
    interface.model.resetStatesAndConstants()
    if not interface.run_simulation(t_final=t_final, timeout_s=40):
        raise RuntimeError("Baseline simulation failed during export setup.")

    from metrics import extract_model_outputs

    baseline_outputs_raw = extract_model_outputs(interface.model)
    nominal_values = interface.get_nominal_values(opt_param_names)
    t_baseline = np.asarray(interface.model.t)
    T_baseline = float(interface.model.getConstant("Parameters", "T"))
    sa_constraint_bundle = opt._build_sa_constraint_bundle(
        interface, nominal_values, opt_param_names
    )
    Lscini_nominal = float(interface.model.getConstant("Parameters", "Lscini"))

    cco_bl, _, _ = opt.extract_cco_from_model(interface.model, t_baseline, T_baseline)
    sv_baseline = opt.extract_stroke_volumes_from_model(
        interface.model, t_baseline, T_baseline
    )
    ventricular_pressure_baseline = opt.extract_ventricular_pressure_baseline(
        interface.model, t_baseline, T_baseline
    )

    x0 = opt._absolute_to_normalized(
        np.asarray([nominal_values[p] for p in opt_param_names], dtype=np.float64),
        opt_param_names,
        nominal_values,
        opt_param_bounds_mult,
    )
    ga_weight = opt.compute_ga_scaling_weight(opt.PATIENT_GA, ga_ref=36.0, sigma_ga=5.0)
    sobol_metrics = list(active_targets.keys())
    if "MPI_LV" not in sobol_metrics:
        sobol_metrics.append("MPI_LV")
    sobol_max_st = opt._build_sobol_max_st(sobol_metrics, opt_param_names)

    assessment_config = opt._default_moo_assessment_config(
        use_cco_constraint=True,
        use_coronary_constraint=True,
        use_dominance_constraint=True,
        use_pressure_constraint=True,
        use_sv_constraint=True,
        use_ventricular_pressure_constraint=True,
        ventricular_peak_target_mmhg=35.0,
    )

    return {
        "interface": interface,
        "baseline_outputs_raw": baseline_outputs_raw,
        "nominal_values": nominal_values,
        "opt_param_names": opt_param_names,
        "opt_param_bounds_mult": opt_param_bounds_mult,
        "x0": x0,
        "worker_cfg": {
            "suppress_solver_stderr": True,
            "param_names": opt_param_names,
            "nominal_values": nominal_values,
            "bounds_mult": opt_param_bounds_mult,
            "targets": active_targets,
            "weights": active_weights,
            "lambda_dimensionless": 2.0,
            "lambda_velocity": 1.0,
            "lambda_timing": 1.0,
            "t_final": t_final,
            "sim_timeout_s": 40,
            "x_center_norm": x0.tolist(),
            "lambda_cco": 1.0,
            "use_cco_constraint": True,
            "cco_target": float(cco_bl),
            "lambda_cor": 1.0,
            "use_coronary_constraint": True,
            "coronary_target_fraction": 0.03,
            "lambda_dom": 1.0,
            "use_dominance_constraint": True,
            "dominance_target": float(opt.DOMINANCE_RV_LV_TARGET),
            "lambda_pressure": 10.0,
            "use_pressure_constraint": True,
            "lambda_sv": 10.0,
            "use_sv_constraint": True,
            "sv_lv_target": float(sv_baseline.get("sv_lv", float("nan"))),
            "sv_rv_target": float(sv_baseline.get("sv_rv", float("nan"))),
            "hr_target": float(sv_baseline.get("hr_bpm", 60.0 / T_baseline)),
            "lambda_ventricular_pressure": 5.0,
            "use_ventricular_pressure_constraint": True,
            "ventricular_peak_target_mmhg": 35.0,
            "baseline_ventricular_pressure": {
                "lv_pi": ventricular_pressure_baseline["lv_pi"].tolist(),
                "rv_pi": ventricular_pressure_baseline["rv_pi"].tolist(),
                "t_cycle": ventricular_pressure_baseline["t_cycle"].tolist(),
            },
            "baseline_lsc_stats": {},
            "Lscini_nominal": Lscini_nominal,
            "lambda_sarc": 0.5,
            "lambda_reg": 0.1,
            "lambda_brain": 0.2,
            "sarc_band_factor": 2.0,
            "use_sarc_reg": False,
            "use_param_reg": True,
            "use_brain_symmetry": True,
            "lambda_ga": 0.5,
            "ga_weight": ga_weight,
            "use_ga_param_reg": True,
            "sa_constraint_bundle": sa_constraint_bundle,
            "param_groups": opt.PARAMETER_GROUPS,
            "sobol_max_st": sobol_max_st,
            "psv_bpm_by_metric": opt.PSV_BPM_BY_METRIC,
            "lambda_cardiac_timing": 0.0,
            "use_cardiac_timing_constraint": use_cardiac_timing_constraint,
            "cardiac_timing_targets": timing_targets,
            "cardiac_timing_weights": dict(opt.CARDIAC_TIMING_ACTIVE_WEIGHTS),
            "moo_assessment_config": {
                k: getattr(assessment_config, k)
                for k in assessment_config.__dataclass_fields__
            },
            "moo_objective_formulation": moo_plan.formulation,
            "moo_objective_names": list(moo_plan.objective_names),
            "n_obj": moo_plan.n_obj,
            "include_velocity_objectives": include_velocity_objectives,
        },
        "n_workers": n_workers,
        "assessment_config": assessment_config,
        "moo_plan": moo_plan,
    }


def _evaluate_batch(X: np.ndarray, setup: Dict[str, Any]) -> List[Dict[str, Any]]:
    import optimise as opt

    wc = setup["worker_cfg"]
    interface = setup["interface"]
    assessment_config = setup["assessment_config"]
    records: List[Dict[str, Any]] = []
    for i in range(X.shape[0]):
        logger.info("Re-evaluating Pareto member %d/%d", i + 1, X.shape[0])
        ev = opt.evaluate_candidate(
            np.asarray(X[i], dtype=np.float64),
            interface,
            wc["param_names"],
            wc["nominal_values"],
            wc["bounds_mult"],
            wc["targets"],
            wc["weights"],
            wc["lambda_dimensionless"],
            wc["lambda_velocity"],
            wc["lambda_timing"],
            wc["t_final"],
            wc["sim_timeout_s"],
            np.asarray(wc["x_center_norm"], dtype=np.float64),
            wc["lambda_cco"],
            wc["use_cco_constraint"],
            wc["cco_target"],
            wc["lambda_cor"],
            wc["use_coronary_constraint"],
            wc["coronary_target_fraction"],
            wc["lambda_dom"],
            wc["use_dominance_constraint"],
            wc["dominance_target"],
            wc["lambda_pressure"],
            wc["use_pressure_constraint"],
            wc["lambda_sv"],
            wc["use_sv_constraint"],
            wc["sv_lv_target"],
            wc["sv_rv_target"],
            wc["hr_target"],
            wc["lambda_ventricular_pressure"],
            wc["use_ventricular_pressure_constraint"],
            wc["ventricular_peak_target_mmhg"],
            wc["baseline_ventricular_pressure"],
            wc["baseline_lsc_stats"],
            wc["Lscini_nominal"],
            wc["lambda_sarc"],
            wc["lambda_reg"],
            wc["lambda_brain"],
            wc["sarc_band_factor"],
            wc["use_sarc_reg"],
            wc["use_param_reg"],
            wc["use_brain_symmetry"],
            wc["lambda_ga"],
            wc["ga_weight"],
            wc["use_ga_param_reg"],
            wc["sa_constraint_bundle"],
            wc["param_groups"],
            wc["sobol_max_st"],
            wc["psv_bpm_by_metric"],
            [],
            wc["lambda_cardiac_timing"],
            wc["use_cardiac_timing_constraint"],
            wc["cardiac_timing_targets"],
            wc["cardiac_timing_weights"],
            assessment_config=assessment_config,
            moo_objective_formulation=wc.get(
                "moo_objective_formulation", opt.MOO_OBJECTIVE_FORMULATION_GROUPED
            ),
            moo_objective_names=wc.get("moo_objective_names"),
            n_obj=wc.get("n_obj"),
        )
        records.append(ev.record)
    return records


def export_from_snapshot(
    results_dir: Path,
    *,
    snapshot_path: Optional[Path] = None,
    patient_id: int,
    clinical_xlsx: Path,
    re_eval: str = "knee",
    selection_method: str = "knee",
    t_final: float = 20.0,
    termination_reason: str = "exported_from_snapshot",
) -> Dict[str, Any]:
    import optimise as opt

    opt.configure_patient_from_clinical_data(patient_id, clinical_xlsx.resolve())
    results_dir = results_dir.resolve()
    pareto_dir = results_dir / "pareto_states"
    snap_path = snapshot_path or _latest_snapshot_path(pareto_dir)
    snap = _load_snapshot(snap_path)

    X = np.asarray(snap["X_nd"], dtype=np.float64)
    F = np.asarray(snap["F_nd"], dtype=np.float64)
    G = np.asarray(snap["G_nd"], dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    if G.ndim == 1:
        G = G.reshape(1, -1)

    logger.info(
        "Snapshot %s: generation=%s n_pareto=%d F_dim=%d X_dim=%d",
        snap_path.name,
        snap.get("generation"),
        X.shape[0],
        F.shape[1] if F.ndim > 1 else 1,
        X.shape[1] if X.ndim > 1 else X.size,
    )

    feasible_mask = np.array([is_feasible(g) for g in G], dtype=bool)

    formulation = _resolve_formulation(results_dir, F, opt_module=opt)
    formulation.setdefault("constraint_names", [])
    formulation["exported_from_snapshot"] = str(snap_path.name)
    formulation["snapshot_generation"] = int(snap.get("generation", -1))

    selected_idx = select_index(
        F,
        method=selection_method,
        feasible_mask=feasible_mask,
        formulation=formulation,
    )

    records: List[Dict[str, Any]] = [{} for _ in range(X.shape[0])]
    setup = None
    if re_eval in ("knee", "all"):
        setup = _build_worker_cfg(
            opt,
            t_final=t_final,
            n_workers=1,
            moo_objective_formulation=str(
                formulation.get("mode", opt.MOO_OBJECTIVE_FORMULATION_GROUPED)
            ),
            include_velocity_objectives=bool(
                formulation.get("include_velocity_objectives", True)
            ),
            use_cardiac_timing_constraint=bool(
                formulation.get("use_cardiac_timing_constraint", True)
            ),
            moo_objective_names=list(formulation.get("objective_names") or []),
        )
        if X.shape[1] != len(setup["opt_param_names"]):
            raise ValueError(
                f"Parameter dimension mismatch: snapshot X has {X.shape[1]} dims but "
                f"export setup has K={len(setup['opt_param_names'])}. "
                "Check formulation / include_velocity_objectives match the original run."
            )
        opt_param_names = setup["opt_param_names"]
        nominal_values = setup["nominal_values"]
        baseline_outputs_raw = setup["baseline_outputs_raw"]

        if re_eval == "knee":
            indices = [int(selected_idx)]
        else:
            indices = list(range(X.shape[0]))

        for idx in indices:
            recs = _evaluate_batch(X[idx : idx + 1], setup)
            records[idx] = recs[0]

        with open(results_dir / "nominal_parameter_values.json", "w", encoding="utf-8") as fh:
            json.dump({k: float(v) for k, v in nominal_values.items()}, fh, indent=2)

        def _safe(v):
            if isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v)):
                return None
            return float(v) if isinstance(v, (float, np.floating, np.integer)) else v

        base_template = {
            "patient_metrics": opt.PATIENT_METRICS,
            "patient": {
                "study_id": opt.PATIENT_ID,
                "GA_weeks": _safe(opt.PATIENT_GA),
                "CPR": _safe(opt.PATIENT_CPR),
                "is_iugr": opt.PATIENT_IS_IUGR,
                "EFW_ecoIMPACT": _safe(opt.PATIENT_EFW),
                "psv_bpm_by_metric": dict(opt.PSV_BPM_BY_METRIC),
            },
            "targets": dict(opt.TARGETS),
            "report_only_targets": dict(opt.REPORT_ONLY_TARGETS),
            "cardiac_timing": {
                "active_targets": dict(opt.CARDIAC_TIMING_TARGETS),
                "report_only": dict(opt.CARDIAC_TIMING_REPORT),
            },
            "baseline": {
                "parameters": {p: float(nominal_values[p]) for p in opt_param_names},
                "outputs_raw": {k: _safe(v) for k, v in baseline_outputs_raw.items()},
                "outputs_with_velocity": {k: _safe(v) for k, v in baseline_outputs_raw.items()},
            },
        }
        export_knee_optimization_results(
            pareto_payload={
                "X": X,
                "records": records,
                "parameter_names": opt_param_names,
                "patient_metrics": opt.PATIENT_METRICS,
            },
            selected_index=int(selected_idx),
            output_path=results_dir / "optimization_results.json",
            base_results_template=base_template,
        )

    save_pareto_front(
        results_dir / "pareto_front.json",
        X=X,
        F=F,
        G=G,
        records=records,
        parameter_names=setup["opt_param_names"] if setup else [],
        formulation=formulation,
        patient_metrics=opt.PATIENT_METRICS,
    )

    moo_meta = build_moo_meta(
        formulation=formulation,
        algorithm={
            "name": "NSGA2",
            "exported_from_snapshot": snap_path.name,
            "snapshot_generation": int(snap.get("generation", -1)),
            "n_feasible_snapshot": int(snap.get("n_feasible", 0)),
            "re_eval": re_eval,
            "termination_reason": termination_reason,
        },
        F=F,
        G=G,
        records=records,
        selected_index=int(selected_idx),
        selection_method=selection_method,
    )
    from pareto_utils import _json_ready

    with open(results_dir / "moo_meta.json", "w", encoding="utf-8") as fh:
        json.dump(_json_ready(moo_meta), fh, indent=2)

    return {
        "snapshot": str(snap_path),
        "generation": int(snap.get("generation", -1)),
        "n_pareto": int(X.shape[0]),
        "n_feasible": int(np.sum(feasible_mask)),
        "selected_index": int(selected_idx),
        "F_selected": F[selected_idx].tolist(),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export MOO artifacts from pareto snapshot.")
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--patient-id", type=int, default=952)
    p.add_argument(
        "--clinical-data-xlsx",
        type=Path,
        default=Path(__file__).resolve().parent / "excels" / "IMPACT_optimisation_patients.xlsx",
    )
    p.add_argument("--snapshot", type=Path, default=None, help="generation_XXXX.json path")
    p.add_argument(
        "--re-eval",
        choices=("none", "knee", "all"),
        default="knee",
        help="Re-simulate Pareto members for optimization_results.json",
    )
    p.add_argument("--select-method", default="knee")
    p.add_argument("--t-final", type=float, default=20.0)
    p.add_argument("--run-analyze", action="store_true", help="Run analyze_pareto.py + analyze.py")
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    summary = export_from_snapshot(
        args.results_dir,
        snapshot_path=args.snapshot,
        patient_id=args.patient_id,
        clinical_xlsx=args.clinical_data_xlsx,
        re_eval=args.re_eval,
        selection_method=args.select_method,
        t_final=args.t_final,
    )
    print(json.dumps(summary, indent=2))

    if args.run_analyze:
        import subprocess

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / "analyze_pareto.py"),
                "--results-dir",
                str(args.results_dir),
            ],
            check=True,
        )
        log_path = args.results_dir / f"analysis_{args.patient_id}.log"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / "analyze.py"),
                "--results-dir",
                str(args.results_dir),
                "--log-file",
                str(log_path),
                "--patient-id",
                str(args.patient_id),
            ],
            check=True,
        )
        print(f"Analysis log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
