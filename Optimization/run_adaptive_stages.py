#!/usr/bin/env python3
"""
Inter-stage adaptive constraint scaling orchestrator (Option 2B).

Runs multiple sequential optimisation stages with static penalty weights per stage,
assesses physiological violations from generation_states/best.json, escalates lambdas,
and warm-starts subsequent stages from the prior best normalized parameters.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from adaptive_stage_utils import (
    ESCALATABLE_LAMBDAS,
    AssessmentConfig,
    BestSnapshotError,
    assess_stage_violations,
    escalate_lambdas,
    load_best_snapshot,
    write_final_stage_pointer,
    write_manifest,
)
from constraints import CORONARY_FRACTION_TARGET, VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG

_SCRIPT_DIR = Path(__file__).resolve().parent

logger = logging.getLogger("run_adaptive_stages")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Multi-stage adaptive constraint scaling: sequential optimise.py runs "
            "with inter-stage lambda escalation and CMA warm-start."
        )
    )
    p.add_argument("--patient-id", type=int, required=True)
    p.add_argument(
        "--clinical-data-xlsx",
        default=str(_SCRIPT_DIR / "excels" / "IMPACT_optimisation_patients.xlsx"),
    )
    p.add_argument("--output", default=None, help="Root output directory for all stages")
    p.add_argument("--max-stages", type=int, default=5)
    p.add_argument(
        "--max-stages-hard-cap",
        type=int,
        default=6,
        help="Absolute upper bound; may extend by 1 when the violated-constraint set changes",
    )
    p.add_argument("--lambda-scale-factor", type=float, default=5.0)
    p.add_argument("--peak-target-mmhg", type=float, default=VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG)
    p.add_argument("--peak-tolerance-mmhg", type=float, default=5.0)
    p.add_argument("--cco-relative-tol", type=float, default=0.05)
    p.add_argument("--coronary-absolute-tol", type=float, default=0.01)
    p.add_argument("--dominance-relative-tol", type=float, default=0.10)
    p.add_argument("--sv-relative-tol", type=float, default=0.10)
    p.add_argument("--sigma-decay", type=float, default=0.7)
    p.add_argument("--sigma-min", type=float, default=0.05)
    p.add_argument(
        "--sigma-decay-mode",
        choices=("always", "never", "reset-on-escalation"),
        default="reset-on-escalation",
        help=(
            "How sigma0 changes between stages: always decay; never decay; "
            "or reset to sigma0*0.5 when any lambda escalates (default)"
        ),
    )
    p.add_argument(
        "--inprocess-stages",
        action="store_true",
        help="Run stages in-process (default: subprocess per stage for memory isolation)",
    )
    p.add_argument("--skip-analyze", action="store_true")
    p.add_argument("--strict-exit", action="store_true", help="Exit 1 if max stages reached with remaining violations")

    # Forwarded optimise.py settings
    p.add_argument("--t_final", type=float, default=20.0)
    p.add_argument("--sim_timeout", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sigma0", type=float, default=0.3)
    p.add_argument("--popsize", type=int, default=None)
    p.add_argument("--hard_eval_timeout", type=int, default=None)
    p.add_argument("--n_workers", type=int, default=None)
    p.add_argument("--show_solver_stderr", action="store_true")
    p.add_argument("--lambda_dimensionless", type=float, default=2.0)
    p.add_argument("--lambda_velocity", type=float, default=1.0)
    p.add_argument("--lambda_timing", type=float, default=1.0)
    p.add_argument("--lambda_cardiac_timing", type=float, default=0.0)
    p.add_argument("--no_cardiac_timing_constraint", action="store_true")
    p.add_argument("--lambda_cco", type=float, default=1.0)
    p.add_argument("--no_cco_constraint", action="store_true")
    p.add_argument("--lambda_cor", type=float, default=1.0)
    p.add_argument("--no_coronary_constraint", action="store_true")
    p.add_argument("--coronary_target", type=float, default=CORONARY_FRACTION_TARGET)
    p.add_argument("--lambda_dom", type=float, default=1.0)
    p.add_argument("--no_dominance_constraint", action="store_true")
    p.add_argument("--dominance_target", type=float, default=None)
    p.add_argument("--lambda_pressure", type=float, default=10.0)
    p.add_argument("--no_pressure_constraint", action="store_true")
    p.add_argument("--lambda_sv", type=float, default=10.0)
    p.add_argument("--no_sv_constraint", action="store_true")
    p.add_argument("--sv_lv_target", type=float, default=None)
    p.add_argument("--sv_rv_target", type=float, default=None)
    p.add_argument("--hr_target", type=float, default=None)
    p.add_argument("--lambda_ventricular_pressure", type=float, default=5.0)
    p.add_argument("--no_ventricular_pressure_constraint", action="store_true")
    p.add_argument("--ventricular_peak_target", type=float, default=VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG)
    p.add_argument("--lambda_sarc", type=float, default=0.5)
    p.add_argument("--lambda_reg", type=float, default=0.1)
    p.add_argument("--lambda_brain", type=float, default=0.2)
    p.add_argument("--sarc_band", type=float, default=2.0)
    p.add_argument("--no_sarc_reg", action="store_true", default=True)
    p.add_argument("--sarc_reg", action="store_true")
    p.add_argument("--no_param_reg", action="store_true")
    p.add_argument("--no_brain_symmetry", action="store_true")
    p.add_argument("--lambda_ga", type=float, default=0.5)
    p.add_argument("--sigma_ga", type=float, default=5.0)
    p.add_argument("--no_ga_param_reg", action="store_true")
    p.add_argument("--exclude_target", action="append", default=[])
    p.add_argument(
        "--angle-independent-only",
        action="store_true",
        help=(
            "Optimize only angle-independent biomarkers (CPR, PI, RI): exclude velocity "
            "targets and LV timing from the objective and PSS parameter selection"
        ),
    )
    p.add_argument("--early_stop_patience", type=int, default=24)
    return p.parse_args()


def _initial_lambdas(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "lambda_cco": float(args.lambda_cco),
        "lambda_cor": float(args.lambda_cor),
        "lambda_dom": float(args.lambda_dom),
        "lambda_pressure": float(args.lambda_pressure),
        "lambda_sv": float(args.lambda_sv),
        "lambda_ventricular_pressure": float(args.lambda_ventricular_pressure),
    }


def _adaptive_parameter_selection_meta(args: argparse.Namespace) -> Dict[str, Any]:
    import optimise as opt

    excluded = opt.resolve_optimization_exclusions(
        args.exclude_target,
        angle_independent_only=args.angle_independent_only,
    )
    active_targets = {
        k: v for k, v in opt.TARGETS.items() if k not in set(excluded)
    }
    active_timing_targets = (
        {}
        if args.angle_independent_only
        else (
            dict(opt.CARDIAC_TIMING_TARGETS)
            if not args.no_cardiac_timing_constraint
            else {}
        )
    )
    pss_metrics = opt._pss_active_metrics(
        active_targets,
        active_timing_targets,
        angle_independent_only=args.angle_independent_only,
    )
    timing_in_primary = bool(active_timing_targets and args.lambda_timing > 0.0)
    n_penalties = opt.count_active_penalties_and_constraints(
        use_cco_constraint=not args.no_cco_constraint,
        use_coronary_constraint=not args.no_coronary_constraint,
        use_dominance_constraint=not args.no_dominance_constraint,
        use_pressure_constraint=not args.no_pressure_constraint,
        use_sv_constraint=not args.no_sv_constraint,
        use_ventricular_pressure_constraint=not args.no_ventricular_pressure_constraint,
        use_sarc_reg=args.sarc_reg,
        use_param_reg=not args.no_param_reg,
        use_brain_symmetry=not args.no_brain_symmetry,
        use_ga_param_reg=not args.no_ga_param_reg,
        lambda_cardiac_timing=args.lambda_cardiac_timing,
        timing_in_primary=timing_in_primary,
        for_moo=False,
    )
    _, meta = opt._select_patient_opt_parameters(
        pss_metrics,
        n_penalties_or_constraints=n_penalties,
    )
    return dict(meta)


def _assessment_config(args: argparse.Namespace) -> AssessmentConfig:
    return AssessmentConfig(
        peak_target_mmhg=float(args.peak_target_mmhg),
        peak_tolerance_mmhg=float(args.peak_tolerance_mmhg),
        cco_relative_tol=float(args.cco_relative_tol),
        coronary_absolute_tol=float(args.coronary_absolute_tol),
        dominance_relative_tol=float(args.dominance_relative_tol),
        sv_relative_tol=float(args.sv_relative_tol),
        lambda_scale_factor=float(args.lambda_scale_factor),
        use_cco_constraint=not args.no_cco_constraint,
        use_coronary_constraint=not args.no_coronary_constraint,
        use_dominance_constraint=not args.no_dominance_constraint,
        use_pressure_constraint=not args.no_pressure_constraint,
        use_sv_constraint=not args.no_sv_constraint,
        use_ventricular_pressure_constraint=not args.no_ventricular_pressure_constraint,
    )


def _run_optimization_kwargs(
    args: argparse.Namespace,
    output_dir: str,
    lambdas: Mapping[str, float],
    sigma0: float,
    warm_start_json: Optional[str] = None,
) -> Dict[str, Any]:
    import optimise

    return {
        "t_final": args.t_final,
        "sim_timeout_s": args.sim_timeout,
        "seed": args.seed,
        "output_dir": output_dir,
        "sigma0": sigma0,
        "popsize": args.popsize,
        "hard_eval_timeout_s": args.hard_eval_timeout,
        "suppress_solver_stderr": not args.show_solver_stderr,
        "n_workers": args.n_workers,
        "lambda_cco": lambdas["lambda_cco"],
        "use_cco_constraint": not args.no_cco_constraint,
        "lambda_cor": lambdas["lambda_cor"],
        "use_coronary_constraint": not args.no_coronary_constraint,
        "coronary_target_fraction": args.coronary_target,
        "lambda_dom": lambdas["lambda_dom"],
        "use_dominance_constraint": not args.no_dominance_constraint,
        "dominance_target": args.dominance_target if args.dominance_target is not None else optimise.DOMINANCE_RV_LV_TARGET,
        "lambda_pressure": lambdas["lambda_pressure"],
        "use_pressure_constraint": not args.no_pressure_constraint,
        "lambda_sv": lambdas["lambda_sv"],
        "use_sv_constraint": not args.no_sv_constraint,
        "sv_lv_target": args.sv_lv_target,
        "sv_rv_target": args.sv_rv_target,
        "hr_target": args.hr_target,
        "lambda_ventricular_pressure": lambdas["lambda_ventricular_pressure"],
        "use_ventricular_pressure_constraint": not args.no_ventricular_pressure_constraint,
        "ventricular_peak_target_mmhg": args.ventricular_peak_target,
        "lambda_sarc": args.lambda_sarc,
        "lambda_reg": args.lambda_reg,
        "lambda_brain": args.lambda_brain,
        "sarc_band_factor": args.sarc_band,
        "use_sarc_reg": args.sarc_reg,
        "use_param_reg": not args.no_param_reg,
        "use_brain_symmetry": not args.no_brain_symmetry,
        "lambda_ga": args.lambda_ga,
        "sigma_ga": args.sigma_ga,
        "use_ga_param_reg": not args.no_ga_param_reg,
        "exclude_targets": args.exclude_target,
        "early_stop_patience": args.early_stop_patience,
        "lambda_dimensionless": args.lambda_dimensionless,
        "lambda_velocity": args.lambda_velocity,
        "lambda_timing": args.lambda_timing,
        "lambda_cardiac_timing": args.lambda_cardiac_timing,
        "use_cardiac_timing_constraint": not args.no_cardiac_timing_constraint,
        "warm_start_json": warm_start_json,
        "angle_independent_only": args.angle_independent_only,
    }


def _stage_wrapper_cmd(
    args: argparse.Namespace,
    stage_dir: Path,
    lambdas: Mapping[str, float],
    sigma0: float,
    init_best_json: Optional[Path],
) -> List[str]:
    cmd = [
        sys.executable,
        str(_SCRIPT_DIR / "run_stage_wrapper.py"),
        "--patient-id",
        str(args.patient_id),
        "--clinical-data-xlsx",
        str(args.clinical_data_xlsx),
        "--output",
        str(stage_dir),
        "--t_final",
        str(args.t_final),
        "--sim_timeout",
        str(args.sim_timeout),
        "--seed",
        str(args.seed),
        "--sigma0",
        str(sigma0),
        "--lambda_dimensionless",
        str(args.lambda_dimensionless),
        "--lambda_velocity",
        str(args.lambda_velocity),
        "--lambda_timing",
        str(args.lambda_timing),
        "--lambda_cardiac_timing",
        str(args.lambda_cardiac_timing),
        "--lambda_cco",
        str(lambdas["lambda_cco"]),
        "--lambda_cor",
        str(lambdas["lambda_cor"]),
        "--coronary_target",
        str(args.coronary_target),
        "--lambda_dom",
        str(lambdas["lambda_dom"]),
        "--lambda_pressure",
        str(lambdas["lambda_pressure"]),
        "--lambda_sv",
        str(lambdas["lambda_sv"]),
        "--lambda_ventricular_pressure",
        str(lambdas["lambda_ventricular_pressure"]),
        "--ventricular_peak_target",
        str(args.ventricular_peak_target),
        "--lambda_sarc",
        str(args.lambda_sarc),
        "--lambda_reg",
        str(args.lambda_reg),
        "--lambda_brain",
        str(args.lambda_brain),
        "--sarc_band",
        str(args.sarc_band),
        "--lambda_ga",
        str(args.lambda_ga),
        "--sigma_ga",
        str(args.sigma_ga),
        "--early_stop_patience",
        str(args.early_stop_patience),
    ]
    if args.popsize is not None:
        cmd.extend(["--popsize", str(args.popsize)])
    if args.hard_eval_timeout is not None:
        cmd.extend(["--hard_eval_timeout", str(args.hard_eval_timeout)])
    if args.n_workers is not None:
        cmd.extend(["--n_workers", str(args.n_workers)])
    if args.dominance_target is not None:
        cmd.extend(["--dominance_target", str(args.dominance_target)])
    if args.sv_lv_target is not None:
        cmd.extend(["--sv_lv_target", str(args.sv_lv_target)])
    if args.sv_rv_target is not None:
        cmd.extend(["--sv_rv_target", str(args.sv_rv_target)])
    if args.hr_target is not None:
        cmd.extend(["--hr_target", str(args.hr_target)])
    if args.no_cco_constraint:
        cmd.append("--no_cco_constraint")
    if args.no_coronary_constraint:
        cmd.append("--no_coronary_constraint")
    if args.no_dominance_constraint:
        cmd.append("--no_dominance_constraint")
    if args.no_pressure_constraint:
        cmd.append("--no_pressure_constraint")
    if args.no_sv_constraint:
        cmd.append("--no_sv_constraint")
    if args.no_cardiac_timing_constraint:
        cmd.append("--no_cardiac_timing_constraint")
    if args.no_ventricular_pressure_constraint:
        cmd.append("--no_ventricular_pressure_constraint")
    if args.sarc_reg:
        cmd.append("--sarc_reg")
    if args.no_param_reg:
        cmd.append("--no_param_reg")
    if args.no_brain_symmetry:
        cmd.append("--no_brain_symmetry")
    if args.no_ga_param_reg:
        cmd.append("--no_ga_param_reg")
    if args.show_solver_stderr:
        cmd.append("--show_solver_stderr")
    for target in args.exclude_target:
        cmd.extend(["--exclude_target", target])
    if args.angle_independent_only:
        cmd.append("--angle-independent-only")
    if init_best_json is not None:
        cmd.extend(["--warm-start-json", str(init_best_json)])
    return cmd


def _next_sigma(
    args: argparse.Namespace,
    sigma: float,
    lambdas_before: Mapping[str, float],
    lambdas_after: Mapping[str, float],
) -> float:
    mode = args.sigma_decay_mode
    if mode == "never":
        return sigma
    escalated = any(
        lambdas_after[k] > lambdas_before[k] + 1e-12 for k in ESCALATABLE_LAMBDAS if k in lambdas_after
    )
    if mode == "reset-on-escalation" and escalated:
        return max(float(args.sigma0) * 0.5, float(args.sigma_min))
    return max(sigma * float(args.sigma_decay), float(args.sigma_min))


def _run_stage_inprocess(
    args: argparse.Namespace,
    stage_dir: Path,
    lambdas: Mapping[str, float],
    sigma0: float,
    warm_start_json: Optional[str],
) -> None:
    from optimise import run_optimization

    kwargs = _run_optimization_kwargs(
        args, str(stage_dir), lambdas, sigma0, warm_start_json=warm_start_json
    )
    run_optimization(**kwargs)


def _run_stage_subprocess(
    args: argparse.Namespace,
    stage_dir: Path,
    lambdas: Mapping[str, float],
    sigma0: float,
    init_best_json: Optional[Path],
) -> None:
    cmd = _stage_wrapper_cmd(args, stage_dir, lambdas, sigma0, init_best_json)
    logger.info("Subprocess stage command: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _violation_to_dict(violation) -> Dict[str, Any]:
    return {
        "constraint": violation.constraint,
        "message": violation.message,
        "details": violation.details,
    }


def _run_analyze(final_stage_dir: Path, patient_id: int) -> None:
    analyze_script = _SCRIPT_DIR / "analyze.py"
    if not analyze_script.is_file():
        logger.warning("analyze.py not found; skipping post-run analysis.")
        return
    log_file = final_stage_dir / f"analysis_{patient_id}.log"
    cmd = [
        sys.executable,
        str(analyze_script),
        "--results-dir",
        str(final_stage_dir),
        "--log-file",
        str(log_file),
    ]
    logger.info("Running analysis on %s", final_stage_dir)
    subprocess.run(cmd, check=True)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    ts = time.strftime("%Y%m%d_%H%M%S")
    output_root = Path(
        args.output or (_SCRIPT_DIR / "results" / f"{args.patient_id}_{ts}_adaptive")
    ).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    from optimise import configure_patient_from_clinical_data

    configure_patient_from_clinical_data(
        patient_id=args.patient_id,
        xlsx_path=Path(args.clinical_data_xlsx).resolve(),
    )

    from optimise import (
        PATIENT_OPTIMIZATION_SUMMARY_LOG,
        PATIENT_PARAM_SELECTION_META,
    )

    if args.angle_independent_only:
        run_param_meta = _adaptive_parameter_selection_meta(args)
        optimization_summary_log = str(run_param_meta.get("log_line", ""))
        active_targets_manifest = list(run_param_meta.get("active_biomarkers", []))
        k_parameters_manifest = run_param_meta.get("k")
        parameter_selection_manifest = run_param_meta
    else:
        optimization_summary_log = PATIENT_OPTIMIZATION_SUMMARY_LOG
        active_targets_manifest = list(
            PATIENT_PARAM_SELECTION_META.get("active_biomarkers", [])
        )
        k_parameters_manifest = PATIENT_PARAM_SELECTION_META.get("k")
        parameter_selection_manifest = dict(PATIENT_PARAM_SELECTION_META)

    assessment_cfg = _assessment_config(args)
    lambdas = _initial_lambdas(args)
    sigma = float(args.sigma0)
    warm_start_json: Optional[str] = None
    use_subprocess = not args.inprocess_stages
    max_allowed = int(args.max_stages)
    hard_cap = max(int(args.max_stages_hard_cap), max_allowed)
    prev_violations: frozenset = frozenset()

    manifest: Dict[str, Any] = {
        "patient_id": args.patient_id,
        "output_root": str(output_root),
        "max_stages": args.max_stages,
        "max_stages_hard_cap": hard_cap,
        "angle_independent_only": bool(args.angle_independent_only),
        "active_targets": active_targets_manifest,
        "k_parameters": k_parameters_manifest,
        "optimization_summary_log": optimization_summary_log,
        "parameter_selection": parameter_selection_manifest,
        "sigma_decay_mode": args.sigma_decay_mode,
        "assessment_config": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(assessment_cfg).items()
        },
        "subprocess_stages": use_subprocess,
        "stages": [],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    final_stage_name: Optional[str] = None
    completed_with_violations = False
    stage_idx = 0

    while stage_idx < hard_cap:
        stage_idx += 1
        if stage_idx > max_allowed:
            completed_with_violations = True
            logger.warning(
                "Stage limit (%d) reached; remaining violations from prior stage.",
                max_allowed,
            )
            break

        stage_name = f"stage_{stage_idx:02d}"
        stage_dir = output_root / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        stage_record: Dict[str, Any] = {
            "stage": stage_idx,
            "stage_dir": stage_name,
            "stage_path": str(stage_dir),
            "lambdas_in": dict(lambdas),
            "sigma0": sigma,
            "init_source": "nominal" if warm_start_json is None else warm_start_json,
            "active_targets": active_targets_manifest,
            "k_parameters": k_parameters_manifest,
            "optimization_summary_log": optimization_summary_log,
            "status": "running",
        }
        manifest["stages"].append(stage_record)
        write_manifest(output_root / "adaptive_stage_manifest.json", manifest)

        logger.info("=" * 65)
        logger.info(
            "ADAPTIVE STAGE %d / %d (hard cap %d)  |  sigma0=%.4f  |  subprocess=%s",
            stage_idx,
            max_allowed,
            hard_cap,
            sigma,
            use_subprocess,
        )
        logger.info("Lambdas: %s", ", ".join(f"{k}={lambdas[k]:.4g}" for k in ESCALATABLE_LAMBDAS))
        logger.info("Output: %s", stage_dir)
        logger.info("=" * 65)

        try:
            if use_subprocess:
                init_path = Path(warm_start_json) if warm_start_json else None
                _run_stage_subprocess(args, stage_dir, lambdas, sigma, init_path)
            else:
                _run_stage_inprocess(args, stage_dir, lambdas, sigma, warm_start_json)
        except Exception as exc:
            stage_record["status"] = "failed"
            stage_record["error"] = str(exc)
            write_manifest(output_root / "adaptive_stage_manifest.json", manifest)
            logger.error("Stage %d failed: %s", stage_idx, exc)
            return 1

        try:
            snapshot = load_best_snapshot(stage_dir)
        except BestSnapshotError as exc:
            stage_record["status"] = "failed"
            stage_record["error"] = str(exc)
            write_manifest(output_root / "adaptive_stage_manifest.json", manifest)
            logger.error("Stage %d produced no usable best.json: %s", stage_idx, exc)
            return 1

        record = snapshot["best_candidate_record"]
        assessment = assess_stage_violations(record, assessment_cfg)
        final_stage_name = stage_name
        viol_set = frozenset(assessment.violated_constraints)

        stage_record.update(
            {
                "status": "completed",
                "global_best_objective": snapshot.get("global_best_objective"),
                "metrics": assessment.metrics,
                "violations": [_violation_to_dict(v) for v in assessment.violations],
                "all_constraints_satisfied": assessment.all_satisfied,
            }
        )
        write_manifest(output_root / "adaptive_stage_manifest.json", manifest)

        if assessment.all_satisfied:
            logger.info("Stage %d: all assessed constraints satisfied.", stage_idx)
            break

        if (
            stage_idx >= args.max_stages
            and viol_set != prev_violations
            and max_allowed < hard_cap
        ):
            max_allowed += 1
            manifest["max_stages_effective"] = max_allowed
            logger.info(
                "Violation set changed (%s -> %s); extending stage limit to %d.",
                sorted(prev_violations),
                sorted(viol_set),
                max_allowed,
            )
            write_manifest(output_root / "adaptive_stage_manifest.json", manifest)

        if stage_idx >= max_allowed:
            completed_with_violations = True
            logger.warning(
                "Stage limit (%d) reached with remaining violations: %s",
                max_allowed,
                ", ".join(assessment.violated_constraints),
            )
            break

        lambdas_before = dict(lambdas)
        next_lambdas = escalate_lambdas(lambdas, assessment.violations, assessment_cfg)
        logger.warning(
            "Stage %d violations (%s). Escalating lambdas for stage %d.",
            stage_idx,
            ", ".join(assessment.violated_constraints),
            stage_idx + 1,
        )
        for key in ESCALATABLE_LAMBDAS:
            if lambdas_before[key] != next_lambdas[key]:
                logger.info("  %s: %.4g -> %.4g", key, lambdas_before[key], next_lambdas[key])

        lambdas = next_lambdas
        warm_start_json = str(stage_dir / "generation_states" / "best.json")
        sigma = _next_sigma(args, sigma, lambdas_before, next_lambdas)
        prev_violations = viol_set

    if final_stage_name is None:
        logger.error("No stage completed successfully.")
        return 1

    write_final_stage_pointer(output_root, final_stage_name)
    manifest["final_stage_dir"] = final_stage_name
    manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["completed_with_violations"] = completed_with_violations
    write_manifest(output_root / "adaptive_stage_manifest.json", manifest)

    final_stage_dir = output_root / final_stage_name
    logger.info("Adaptive run complete. Final stage: %s", final_stage_dir)

    if not args.skip_analyze:
        try:
            _run_analyze(final_stage_dir, args.patient_id)
        except subprocess.CalledProcessError as exc:
            logger.error("Analysis failed with exit code %s", exc.returncode)
            return exc.returncode or 1

    if completed_with_violations and args.strict_exit:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
