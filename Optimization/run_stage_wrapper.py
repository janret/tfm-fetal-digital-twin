#!/usr/bin/env python3
"""
Single-stage optimization runner for subprocess-isolated adaptive stages.

Delegates warm-start to optimise.run_optimization(warm_start_json=...).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from adaptive_stage_utils import BestSnapshotError
from constraints import CORONARY_FRACTION_TARGET, VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG
import optimise
from optimise import (
    DEFAULT_CLINICAL_DATA_PATH,
    DEFAULT_LAMBDA_CARDIAC_TIMING,
    DEFAULT_LAMBDA_TIMING,
    DEFAULT_LAMBDA_SV,
    configure_patient_from_clinical_data,
    run_optimization,
)

logger = logging.getLogger("run_stage_wrapper")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single optimisation stage with optional warm-start.")
    p.add_argument("--patient-id", type=int, required=True)
    p.add_argument("--clinical-data-xlsx", default=str(DEFAULT_CLINICAL_DATA_PATH))
    p.add_argument("--output", required=True)
    p.add_argument(
        "--warm-start-json",
        "--init-from-best-json",
        dest="warm_start_json",
        default=None,
        help="Path to generation_states/best.json for CMA-ES warm-start",
    )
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
    p.add_argument("--lambda_timing", type=float, default=DEFAULT_LAMBDA_TIMING)
    p.add_argument("--lambda_cardiac_timing", type=float, default=DEFAULT_LAMBDA_CARDIAC_TIMING)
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
    p.add_argument("--lambda_sv", type=float, default=DEFAULT_LAMBDA_SV)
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


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()

    configure_patient_from_clinical_data(
        patient_id=args.patient_id,
        xlsx_path=Path(args.clinical_data_xlsx).resolve(),
    )

    run_optimization(
        t_final=args.t_final,
        sim_timeout_s=args.sim_timeout,
        seed=args.seed,
        output_dir=args.output,
        sigma0=args.sigma0,
        popsize=args.popsize,
        hard_eval_timeout_s=args.hard_eval_timeout,
        suppress_solver_stderr=not args.show_solver_stderr,
        n_workers=args.n_workers,
        lambda_cco=args.lambda_cco,
        use_cco_constraint=not args.no_cco_constraint,
        lambda_cor=args.lambda_cor,
        use_coronary_constraint=not args.no_coronary_constraint,
        coronary_target_fraction=args.coronary_target,
        lambda_dom=args.lambda_dom,
        use_dominance_constraint=not args.no_dominance_constraint,
        dominance_target=args.dominance_target if args.dominance_target is not None else optimise.DOMINANCE_RV_LV_TARGET,
        lambda_pressure=args.lambda_pressure,
        use_pressure_constraint=not args.no_pressure_constraint,
        lambda_sv=args.lambda_sv,
        use_sv_constraint=not args.no_sv_constraint,
        sv_lv_target=args.sv_lv_target,
        sv_rv_target=args.sv_rv_target,
        hr_target=args.hr_target,
        lambda_ventricular_pressure=args.lambda_ventricular_pressure,
        use_ventricular_pressure_constraint=not args.no_ventricular_pressure_constraint,
        ventricular_peak_target_mmhg=args.ventricular_peak_target,
        lambda_sarc=args.lambda_sarc,
        lambda_reg=args.lambda_reg,
        lambda_brain=args.lambda_brain,
        sarc_band_factor=args.sarc_band,
        use_sarc_reg=args.sarc_reg,
        use_param_reg=not args.no_param_reg,
        use_brain_symmetry=not args.no_brain_symmetry,
        lambda_ga=args.lambda_ga,
        sigma_ga=args.sigma_ga,
        use_ga_param_reg=not args.no_ga_param_reg,
        exclude_targets=args.exclude_target,
        early_stop_patience=args.early_stop_patience,
        lambda_dimensionless=args.lambda_dimensionless,
        lambda_velocity=args.lambda_velocity,
        lambda_timing=args.lambda_timing,
        lambda_cardiac_timing=args.lambda_cardiac_timing,
        use_cardiac_timing_constraint=not args.no_cardiac_timing_constraint,
        warm_start_json=args.warm_start_json,
        angle_independent_only=args.angle_independent_only,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BestSnapshotError as exc:
        logger.error("Warm-start failed: %s", exc)
        raise SystemExit(1) from exc
