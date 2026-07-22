"""
NSGA-II multi-objective optimization driver (parallel to CMA-ES in optimise.py).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.termination.robust import RobustTermination
from pymoo.termination.ftol import MultiObjectiveSpaceTermination

from adaptive_stage_utils import AssessmentConfig, load_warm_start_from_json
from moo_constraints import MOO_CONSTRAINT_NAMES, CONSTRAINT_VIOLATION_LARGE, is_feasible
from moo_problem import FetalHemodynamicsMOOProblem
from pareto_utils import (
    build_moo_meta,
    export_knee_optimization_results,
    save_pareto_front,
    select_index,
)

logger = logging.getLogger("optimise.moo")


class _ParetoGenerationCallback(Callback):
    def __init__(
        self,
        output_dir: Path,
        parameter_names: List[str],
        formulation: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.parameter_names = parameter_names
        self.formulation = formulation
        self.generation_snaps: List[Dict[str, Any]] = []
        self.last_pop_X: Optional[np.ndarray] = None
        self.last_pop_F: Optional[np.ndarray] = None
        self.last_pop_G: Optional[np.ndarray] = None

    def notify(self, algorithm) -> None:
        gen = int(algorithm.n_gen)
        pop = algorithm.pop
        if pop is None:
            return
        X = np.asarray(pop.get("X"), dtype=np.float64)
        F = np.asarray(pop.get("F"), dtype=np.float64)
        G = np.asarray(pop.get("G"), dtype=np.float64)
        self.last_pop_X = X
        self.last_pop_F = F
        self.last_pop_G = G
        feasible = np.array([is_feasible(g) for g in G], dtype=bool)
        nds = NonDominatedSorting()
        if np.any(feasible):
            feas_idx = np.where(feasible)[0]
            nd_sub = nds.do(F[feas_idx])[0]
            nd_idx = feas_idx[nd_sub]
        else:
            nd_idx = nds.do(F)[0]
        snap = {
            "generation": gen,
            "n_population": int(X.shape[0]),
            "n_feasible": int(np.sum(feasible)),
            "nondominated_indices": [int(i) for i in nd_idx],
            "X_nd": X[nd_idx].tolist() if len(nd_idx) else [],
            "F_nd": F[nd_idx].tolist() if len(nd_idx) else [],
            "G_nd": G[nd_idx].tolist() if len(nd_idx) else [],
        }
        self.generation_snaps.append(snap)
        pareto_dir = self.output_dir / "pareto_states"
        pareto_dir.mkdir(parents=True, exist_ok=True)
        with open(pareto_dir / f"generation_{gen:04d}.json", "w", encoding="utf-8") as fh:
            json.dump(snap, fh, indent=2)


def run_moo_optimization(
    *,
    t_final: float = 20.0,
    sim_timeout_s: int = 40,
    seed: int = 42,
    output_dir: Optional[str] = None,
    hard_eval_timeout_s: Optional[int] = None,
    suppress_solver_stderr: bool = True,
    n_workers: Optional[int] = None,
    pop_size: int = 100,
    early_stop_patience: int = 10,
    early_stop_tol: float = 0.001,
    lambda_cco: float = 1.0,
    use_cco_constraint: bool = True,
    lambda_cor: float = 5.0,
    use_coronary_constraint: bool = True,
    coronary_target_fraction: float = 0.03,
    lambda_dom: float = 5.0,
    use_dominance_constraint: bool = True,
    dominance_target: float = 1.0,
    lambda_pressure: float = 20.0,
    use_pressure_constraint: bool = True,
    lambda_sv: float = 10.0,
    use_sv_constraint: bool = True,
    sv_lv_target: Optional[float] = None,
    sv_rv_target: Optional[float] = None,
    hr_target: Optional[float] = None,
    lambda_ventricular_pressure: float = 5.0,
    use_ventricular_pressure_constraint: bool = True,
    ventricular_peak_target_mmhg: float = 35.0,
    peak_tolerance_mmhg: float = 5.0,
    lambda_sarc: float = 0.5,
    lambda_reg: float = 0.1,
    lambda_brain: float = 0.2,
    sarc_band_factor: float = 2.0,
    use_sarc_reg: bool = False,
    use_param_reg: bool = True,
    use_brain_symmetry: bool = True,
    lambda_ga: float = 0.5,
    sigma_ga: float = 5.0,
    use_ga_param_reg: bool = True,
    exclude_targets: Optional[List[str]] = None,
    lambda_dimensionless: float = 2.0,
    lambda_velocity: float = 1.0,
    lambda_timing: float = 1.0,
    lambda_cardiac_timing: float = 0.0,
    use_cardiac_timing_constraint: bool = True,
    moo_objective_formulation: str = "grouped",
    include_velocity_objectives: bool = True,
    warm_start_json: Optional[str] = None,
    initial_x_norm: Optional[np.ndarray] = None,
    selection_method: str = "knee",
) -> Dict[str, Any]:
    import optimise as opt

    if output_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = str(Path(__file__).resolve().parent / "results" / f"moo_{ts}")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if hard_eval_timeout_s is None:
        hard_eval_timeout_s = max(int(sim_timeout_s * 2), int(sim_timeout_s + 30))

    n_constr = len(MOO_CONSTRAINT_NAMES)

    excluded_targets = list(dict.fromkeys(exclude_targets or []))
    if not include_velocity_objectives:
        excluded_targets.extend(
            sorted(k for k in opt.VELOCITY_TARGET_METRICS if k not in excluded_targets)
        )
    active_targets = {k: v for k, v in opt.TARGETS.items() if k not in set(excluded_targets)}
    active_weights = {k: v for k, v in opt.OBJECTIVE_WEIGHTS.items() if k in active_targets}
    has_timing_targets = bool(
        use_cardiac_timing_constraint and opt.CARDIAC_TIMING_TARGETS
    )
    if not active_targets and not has_timing_targets:
        raise ValueError("No active biomarker targets remain after exclusions.")

    moo_plan = opt.resolve_moo_objective_plan(
        active_targets,
        opt.CARDIAC_TIMING_TARGETS,
        use_cardiac_timing_constraint=use_cardiac_timing_constraint,
        formulation=moo_objective_formulation,
    )
    n_obj = moo_plan.n_obj
    objective_names = moo_plan.objective_names

    logger.info(
        "MOO formulation: mode=%s n_obj=%d include_velocity_objectives=%s",
        moo_plan.formulation,
        n_obj,
        include_velocity_objectives,
    )
    logger.info("MOO objective names: %s", objective_names)

    timing_in_primary = bool(
        use_cardiac_timing_constraint and opt.CARDIAC_TIMING_TARGETS and lambda_timing > 0.0
    )
    active_biomarkers = opt._active_optimization_metrics(
        active_targets,
        opt.CARDIAC_TIMING_TARGETS if use_cardiac_timing_constraint else {},
    )
    n_penalties_or_constraints = opt.count_active_penalties_and_constraints(
        use_cco_constraint=use_cco_constraint,
        use_coronary_constraint=use_coronary_constraint,
        use_dominance_constraint=use_dominance_constraint,
        use_pressure_constraint=use_pressure_constraint,
        use_sv_constraint=use_sv_constraint,
        use_ventricular_pressure_constraint=use_ventricular_pressure_constraint,
        use_sarc_reg=use_sarc_reg,
        use_param_reg=use_param_reg,
        use_brain_symmetry=use_brain_symmetry,
        use_ga_param_reg=use_ga_param_reg,
        lambda_cardiac_timing=lambda_cardiac_timing,
        timing_in_primary=timing_in_primary,
        for_moo=True,
    )
    opt_param_names, param_selection_meta = opt._select_patient_opt_parameters(
        active_biomarkers,
        n_penalties_or_constraints=n_penalties_or_constraints,
        for_moo=True,
    )
    logger.info(
        "PSS parameter selection: K=%d (= %d biomarkers + %d penalties/constraints)",
        len(opt_param_names),
        len(active_biomarkers),
        n_penalties_or_constraints,
    )

    ga_weight = opt.compute_ga_scaling_weight(opt.PATIENT_GA, ga_ref=36.0, sigma_ga=sigma_ga)
    opt_param_names, opt_param_bounds_mult = opt.get_optimization_parameter_setup(opt_param_names)
    sobol_metrics = list(active_targets.keys())
    if "MPI_LV" not in sobol_metrics:
        sobol_metrics.append("MPI_LV")
    sobol_max_st = opt._build_sobol_max_st(sobol_metrics, opt_param_names)

    interface = opt._CellMLModel(
        opt._MODEL_PATH,
        opt._INCLUDE_DIR,
        opt._LIB_DIR,
        suppress_solver_stderr=suppress_solver_stderr,
    )
    logger.info("Loading CellML model for MOO...")
    interface.load_model()
    interface.model.resetStatesAndConstants()
    if not interface.run_simulation(t_final=t_final, timeout_s=sim_timeout_s):
        raise RuntimeError("Baseline simulation failed.")

    from metrics import extract_model_outputs
    baseline_outputs_raw = extract_model_outputs(interface.model)

    nominal_values = interface.get_nominal_values(opt_param_names)
    t_baseline = np.asarray(interface.model.t)
    T_baseline = float(interface.model.getConstant("Parameters", "T"))
    sa_constraint_bundle = opt._build_sa_constraint_bundle(interface, nominal_values, opt_param_names)
    Lscini_nominal = float(interface.model.getConstant("Parameters", "Lscini"))
    baseline_lsc_stats: Dict = {}
    if use_sarc_reg:
        baseline_lsc_stats = opt.compute_lsc_baseline_stats(interface, t_baseline, T_baseline)

    cco_bl, _, _ = opt.extract_cco_from_model(interface.model, t_baseline, T_baseline)
    cco_target = float(cco_bl)
    sv_baseline = (
        opt.extract_stroke_volumes_from_model(interface.model, t_baseline, T_baseline)
        if use_sv_constraint
        else {}
    )
    sv_lv_target_eff = (
        float(sv_lv_target)
        if sv_lv_target is not None
        else float(sv_baseline.get("sv_lv", float("nan")))
    )
    sv_rv_target_eff = (
        float(sv_rv_target)
        if sv_rv_target is not None
        else float(sv_baseline.get("sv_rv", float("nan")))
    )
    hr_target_eff = (
        float(hr_target)
        if hr_target is not None
        else float(sv_baseline.get("hr_bpm", 60.0 / T_baseline))
    )
    ventricular_pressure_baseline = (
        opt.extract_ventricular_pressure_baseline(interface.model, t_baseline, T_baseline)
        if use_ventricular_pressure_constraint
        else {"lv_pi": np.array([]), "rv_pi": np.array([]), "t_cycle": np.array([])}
    )
    baseline_ventricular_pressure_worker = {
        "lv_pi": ventricular_pressure_baseline["lv_pi"].tolist(),
        "rv_pi": ventricular_pressure_baseline["rv_pi"].tolist(),
        "t_cycle": ventricular_pressure_baseline["t_cycle"].tolist(),
    }

    x0 = opt._absolute_to_normalized(
        np.asarray([nominal_values[p] for p in opt_param_names], dtype=np.float64),
        opt_param_names,
        nominal_values,
        opt_param_bounds_mult,
    )
    if warm_start_json:
        x0 = load_warm_start_from_json(
            warm_start_json, expected_n_params=len(opt_param_names)
        )
    if initial_x_norm is not None:
        x0 = np.asarray(initial_x_norm, dtype=np.float64)

    assessment_config = opt._default_moo_assessment_config(
        use_cco_constraint=use_cco_constraint,
        use_coronary_constraint=use_coronary_constraint,
        use_dominance_constraint=use_dominance_constraint,
        use_pressure_constraint=use_pressure_constraint,
        use_sv_constraint=use_sv_constraint,
        use_ventricular_pressure_constraint=use_ventricular_pressure_constraint,
        ventricular_peak_target_mmhg=ventricular_peak_target_mmhg,
        peak_tolerance_mmhg=peak_tolerance_mmhg,
    )

    worker_cfg = {
        "suppress_solver_stderr": suppress_solver_stderr,
        "param_names": opt_param_names,
        "nominal_values": nominal_values,
        "bounds_mult": opt_param_bounds_mult,
        "targets": active_targets,
        "weights": active_weights,
        "lambda_dimensionless": lambda_dimensionless,
        "lambda_velocity": lambda_velocity,
        "lambda_timing": lambda_timing,
        "t_final": t_final,
        "sim_timeout_s": sim_timeout_s,
        "x_center_norm": x0.tolist(),
        "lambda_cco": lambda_cco,
        "use_cco_constraint": use_cco_constraint,
        "cco_target": cco_target,
        "lambda_cor": lambda_cor,
        "use_coronary_constraint": use_coronary_constraint,
        "coronary_target_fraction": coronary_target_fraction,
        "lambda_dom": lambda_dom,
        "use_dominance_constraint": use_dominance_constraint,
        "dominance_target": dominance_target,
        "lambda_pressure": lambda_pressure,
        "use_pressure_constraint": use_pressure_constraint,
        "lambda_sv": lambda_sv,
        "use_sv_constraint": use_sv_constraint,
        "sv_lv_target": sv_lv_target_eff,
        "sv_rv_target": sv_rv_target_eff,
        "hr_target": hr_target_eff,
        "lambda_ventricular_pressure": lambda_ventricular_pressure,
        "use_ventricular_pressure_constraint": use_ventricular_pressure_constraint,
        "ventricular_peak_target_mmhg": ventricular_peak_target_mmhg,
        "baseline_ventricular_pressure": baseline_ventricular_pressure_worker,
        "baseline_lsc_stats": baseline_lsc_stats,
        "Lscini_nominal": Lscini_nominal,
        "lambda_sarc": lambda_sarc,
        "lambda_reg": lambda_reg,
        "lambda_brain": lambda_brain,
        "sarc_band_factor": sarc_band_factor,
        "use_sarc_reg": use_sarc_reg,
        "use_param_reg": use_param_reg,
        "use_brain_symmetry": use_brain_symmetry,
        "lambda_ga": lambda_ga,
        "ga_weight": ga_weight,
        "use_ga_param_reg": use_ga_param_reg,
        "sa_constraint_bundle": sa_constraint_bundle,
        "param_groups": opt.PARAMETER_GROUPS,
        "sobol_max_st": sobol_max_st,
        "psv_bpm_by_metric": opt.PSV_BPM_BY_METRIC,
        "lambda_cardiac_timing": lambda_cardiac_timing,
        "use_cardiac_timing_constraint": use_cardiac_timing_constraint,
        "cardiac_timing_targets": dict(opt.CARDIAC_TIMING_TARGETS),
        "cardiac_timing_weights": dict(opt.CARDIAC_TIMING_ACTIVE_WEIGHTS),
        "moo_assessment_config": {
            k: getattr(assessment_config, k)
            for k in assessment_config.__dataclass_fields__
        },
        "moo_objective_formulation": moo_plan.formulation,
        "moo_objective_names": list(objective_names),
        "n_obj": n_obj,
        "include_velocity_objectives": include_velocity_objectives,
    }

    n_workers = opt._resolve_n_workers(n_workers)
    opt._configure_blas_thread_limits()
    eval_log: List[Dict] = []
    pool_procs = None
    task_q = None
    result_q = None
    generation_counter = {"n": 0}

    def _make_moo_failed_record(sol_arr, extra: Dict) -> Dict:
        abs_by_name, _ = opt._apply_parameter_groups(
            np.asarray(sol_arr, dtype=np.float64),
            opt_param_names,
            nominal_values,
            opt_param_bounds_mult,
            opt.PARAMETER_GROUPS,
        )
        rec = {p: float(abs_by_name[p]) for p in opt_param_names}
        rec.update(extra)
        failed = opt._failed_candidate_evaluation(rec, assessment_config, n_obj=n_obj)
        return failed.record

    def batch_eval_fn(X: np.ndarray):
        nonlocal pool_procs, task_q, result_q
        generation_counter["n"] += 1
        F, G, records, pool_procs_new, task_q_new, result_q_new = opt._evaluate_generation_batch(
            X,
            generation_counter["n"],
            worker_cfg,
            n_workers,
            hard_eval_timeout_s,
            _make_moo_failed_record,
            eval_log,
            pool_procs,
            task_q,
            result_q,
            n_obj=n_obj,
            n_constr=n_constr,
        )
        pool_procs, task_q, result_q = pool_procs_new, task_q_new, result_q_new
        return F, G, records

    formulation = {
        "mode": moo_plan.formulation,
        "n_obj": n_obj,
        "objective_names": list(objective_names),
        "include_velocity_objectives": include_velocity_objectives,
        "objective_groups": list(objective_names),
        "lambda_dimensionless": float(lambda_dimensionless),
        "lambda_velocity": float(lambda_velocity),
        "lambda_timing": float(lambda_timing),
        "constraint_names": list(MOO_CONSTRAINT_NAMES),
    }

    problem = FetalHemodynamicsMOOProblem(
        n_var=len(opt_param_names),
        n_obj=n_obj,
        n_ieq_constr=n_constr,
        batch_eval_fn=batch_eval_fn,
    )

    if early_stop_patience <= 0:
        raise ValueError(
            "MOO requires early_stop_patience > 0 (max-generation cap is disabled)."
        )

    algorithm = NSGA2(pop_size=pop_size)
    termination = RobustTermination(
        MultiObjectiveSpaceTermination(tol=early_stop_tol, only_feas=True),
        period=early_stop_patience,
    )
    callback = _ParetoGenerationCallback(out_path, opt_param_names, formulation)

    logger.info(
        "Starting NSGA-II: pop_size=%s early_stop_patience=%s early_stop_tol=%s "
        "n_obj=%s n_constr=%s workers=%s (patience-only termination)",
        pop_size,
        early_stop_patience,
        early_stop_tol,
        n_obj,
        n_constr,
        n_workers,
    )
    t0 = time.time()
    res = None
    interrupt_reason: Optional[str] = None
    clinical_xlsx = Path(
        os.environ.get(
            "CLINICAL_DATA_XLSX",
            str(Path(__file__).resolve().parent / "excels" / "IMPACT_optimisation_patients.xlsx"),
        )
    )

    def _attempt_snapshot_export(reason: str) -> Optional[Dict[str, Any]]:
        from export_moo_from_pareto_snapshot import try_export_if_missing

        summary = try_export_if_missing(
            out_path,
            patient_id=int(opt.PATIENT_ID),
            clinical_xlsx=clinical_xlsx,
            termination_reason=reason,
        )
        if summary is None:
            return None
        return {
            "pareto_front_path": str(out_path / "pareto_front.json"),
            "moo_meta_path": str(out_path / "moo_meta.json"),
            "optimization_results_path": str(out_path / "optimization_results.json"),
            "selected_index": int(summary["selected_index"]),
            "elapsed_seconds": float(time.time() - t0),
            "exported_from_snapshot": True,
            "snapshot_generation": summary.get("generation"),
        }

    try:
        def _signal_export_handler(signum, _frame):
            logger.warning("Received signal %s — attempting pareto snapshot export", signum)
            _attempt_snapshot_export(f"signal_{signum}")
            raise SystemExit(128 + int(signum))

        signal.signal(signal.SIGTERM, _signal_export_handler)
        signal.signal(signal.SIGINT, _signal_export_handler)

        res = minimize(
            problem,
            algorithm,
            termination,
            seed=seed,
            save_history=False,
            verbose=True,
            callback=callback,
        )
    except KeyboardInterrupt:
        interrupt_reason = "keyboard_interrupt"
        logger.warning("MOO interrupted by user")
    finally:
        opt._stop_worker_pool(pool_procs, task_q, n_workers)

    if interrupt_reason or res is None:
        snapshot_result = _attempt_snapshot_export(
            interrupt_reason or "optimize_returned_none"
        )
        if snapshot_result is not None:
            logger.info(
                "Recovered MOO results from pareto snapshot after %s",
                interrupt_reason or "failed minimize",
            )
            return snapshot_result
        if interrupt_reason:
            raise RuntimeError(
                f"MOO interrupted ({interrupt_reason}) and no pareto_states snapshot is available"
            )
        raise RuntimeError("NSGA-II minimize returned no result and no snapshot is available")

    termination_reason = "converged_early"
    logger.info("MOO optimization finished. Reason: %s", termination_reason)

    elapsed = time.time() - t0
    n_var = len(opt_param_names)

    def _as_population_matrix(arr, width: int) -> np.ndarray:
        if arr is None:
            return np.zeros((0, width), dtype=np.float64)
        mat = np.asarray(arr, dtype=np.float64)
        if mat.ndim == 0 or mat.size == 0:
            return np.zeros((0, width), dtype=np.float64)
        if mat.ndim == 1:
            if mat.shape[0] == width:
                return mat.reshape(1, width)
            return mat.reshape(-1, width)
        return mat

    def _extract_pareto_from_result():
        if res is not None and res.X is not None:
            return res.X, res.F, res.G
        if res is not None and getattr(res, "opt", None) is not None and len(res.opt) > 0:
            return (
                np.array([ind.X for ind in res.opt]),
                np.array([ind.F for ind in res.opt]),
                np.array([ind.G for ind in res.opt]),
            )
        if callback.last_pop_X is not None:
            return callback.last_pop_X, callback.last_pop_F, callback.last_pop_G
        pop_inds = None
        if res is not None and getattr(res, "pop", None) is not None:
            pop_inds = res.pop
        elif getattr(algorithm, "pop", None) is not None:
            pop_inds = algorithm.pop
        if pop_inds is not None and len(pop_inds) > 0:
            return (
                np.array([ind.X for ind in pop_inds]),
                np.array([ind.F for ind in pop_inds]),
                np.array([ind.G for ind in pop_inds]),
            )
        return None, None, None

    raw_X, raw_F, raw_G = _extract_pareto_from_result()
    X_final = _as_population_matrix(raw_X, n_var)
    F_final = _as_population_matrix(raw_F, n_obj)
    G_final = _as_population_matrix(raw_G, n_constr)
    if X_final.ndim < 2 or X_final.shape[0] == 0:
        raise RuntimeError("NSGA-II finished without a usable Pareto set.")

    pool_procs, task_q, result_q = opt._start_worker_pool(worker_cfg, n_workers)
    try:
        _, _, records_final, _, _, _ = opt._evaluate_generation_batch(
            X_final,
            generation_counter["n"] + 1,
            worker_cfg,
            n_workers,
            hard_eval_timeout_s,
            _make_moo_failed_record,
            eval_log,
            pool_procs,
            task_q,
            result_q,
            n_obj=n_obj,
            n_constr=n_constr,
        )
    finally:
        opt._stop_worker_pool(pool_procs, task_q, n_workers)

    feasible_mask = np.array([is_feasible(g) for g in G_final], dtype=bool)
    selected_idx = select_index(
        F_final,
        method=selection_method,
        feasible_mask=feasible_mask,
        formulation=formulation,
    )

    save_pareto_front(
        out_path / "pareto_front.json",
        X=X_final,
        F=F_final,
        G=G_final,
        records=records_final,
        parameter_names=opt_param_names,
        formulation=formulation,
        patient_metrics=opt.PATIENT_METRICS,
    )

    moo_meta = build_moo_meta(
        formulation=formulation,
        algorithm={
            "name": "NSGA2",
            "pop_size": pop_size,
            "actual_gen": int(res.algorithm.n_gen) if res is not None and getattr(res, "algorithm", None) is not None else None,
            "termination": "patience_only",
            "seed": seed,
            "elapsed_seconds": elapsed,
            "n_workers": n_workers,
            "termination_reason": termination_reason,
            "early_stop_patience": early_stop_patience,
            "early_stop_tol": early_stop_tol,
        },
        F=F_final,
        G=G_final,
        records=records_final,
        selected_index=selected_idx,
        selection_method=selection_method,
    )
    from pareto_utils import _json_ready

    with open(out_path / "moo_meta.json", "w", encoding="utf-8") as fh:
        json.dump(_json_ready(moo_meta), fh, indent=2)

    # -- helpers for JSON-safe floats ----------------------------------------
    def _safe(v):
        if isinstance(v, (np.floating, np.integer)):
            v = float(v)
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return v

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
        "targets": dict(active_targets),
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
            "X": X_final,
            "records": records_final,
            "parameter_names": opt_param_names,
            "patient_metrics": opt.PATIENT_METRICS,
        },
        selected_index=selected_idx,
        output_path=out_path / "optimization_results.json",
        base_results_template=base_template,
    )

    if eval_log:
        import csv

        log_path = out_path / "optimization_log.csv"
        fieldnames: List[str] = []
        seen = set()
        for rec in eval_log:
            for key in rec:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
        with open(log_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(eval_log)

    logger.info("MOO finished in %.1f s. Knee index=%s", elapsed, selected_idx)
    return {
        "pareto_front_path": str(out_path / "pareto_front.json"),
        "moo_meta_path": str(out_path / "moo_meta.json"),
        "optimization_results_path": str(out_path / "optimization_results.json"),
        "selected_index": int(selected_idx),
        "elapsed_seconds": float(elapsed),
    }
