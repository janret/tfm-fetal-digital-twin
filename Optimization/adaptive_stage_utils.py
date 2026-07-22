"""
Utilities for inter-stage adaptive constraint scaling (Option 2B).

Assesses physiological violations from optimise.py generation snapshots and
escalates penalty lambdas between sequential optimization stages.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

GENERATION_STATES_SUBDIR = "generation_states"
BEST_SNAPSHOT_NAME = "best.json"

# Lambdas that may be escalated between stages (physiological constraints only).
ESCALATABLE_LAMBDAS = (
    "lambda_cco",
    "lambda_cor",
    "lambda_dom",
    "lambda_pressure",
    "lambda_sv",
    "lambda_ventricular_pressure",
)

VIOLATION_TO_LAMBDA = {
    "ventricular_pressure": "lambda_ventricular_pressure",
    "cco": "lambda_cco",
    "coronary": "lambda_cor",
    "dominance": "lambda_dom",
    "atrial_pressure_ordering": "lambda_pressure",
    "stroke_volume": "lambda_sv",
}

DEFAULT_LAMBDA_CEILINGS: Dict[str, float] = {
    "lambda_cco": 100.0,
    "lambda_cor": 250.0,
    "lambda_dom": 250.0,
    "lambda_pressure": 500.0,
    "lambda_sv": 500.0,
    "lambda_ventricular_pressure": 500.0,
}


@dataclass(frozen=True)
class AssessmentConfig:
    peak_target_mmhg: float = 35.0
    peak_tolerance_mmhg: float = 5.0
    cco_relative_tol: float = 0.05
    coronary_absolute_tol: float = 0.015
    dominance_relative_tol: float = 0.10
    sv_relative_tol: float = 0.10
    penalty_eps: float = 1e-6
    lambda_scale_factor: float = 5.0
    lambda_ceilings: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_LAMBDA_CEILINGS))
    use_cco_constraint: bool = True
    use_coronary_constraint: bool = True
    use_dominance_constraint: bool = True
    use_pressure_constraint: bool = True
    use_sv_constraint: bool = True
    use_ventricular_pressure_constraint: bool = True


@dataclass
class Violation:
    constraint: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AssessmentResult:
    violations: List[Violation] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_satisfied(self) -> bool:
        return len(self.violations) == 0

    @property
    def violated_constraints(self) -> List[str]:
        return [v.constraint for v in self.violations]


class BestSnapshotError(RuntimeError):
    """Raised when a stage did not produce a usable generation_states/best.json."""


def best_snapshot_path(stage_dir: Path) -> Path:
    return stage_dir / GENERATION_STATES_SUBDIR / BEST_SNAPSHOT_NAME


def load_best_snapshot(stage_dir: Path) -> Dict[str, Any]:
    path = best_snapshot_path(stage_dir)
    if not path.is_file():
        raise BestSnapshotError(f"Missing best snapshot: {path}")
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    validate_best_snapshot(payload, source=str(path))
    return payload


def validate_best_snapshot(
    snapshot: Mapping[str, Any],
    *,
    source: str = "snapshot",
    expected_n_params: Optional[int] = None,
) -> None:
    """
    Structural validator for generation_states/best.json before warm-start ingest.

    Rejects missing sections, non-finite normalized parameters, and invalid objectives.
    """
    if "best_candidate_record" not in snapshot:
        raise BestSnapshotError(f"Malformed best snapshot (no best_candidate_record): {source}")
    if "parameters" not in snapshot:
        raise BestSnapshotError(f"Malformed best snapshot (no parameters): {source}")

    record = snapshot["best_candidate_record"]
    if not isinstance(record, Mapping):
        raise BestSnapshotError(f"best_candidate_record is not an object: {source}")

    objective = record.get("objective")
    if objective is not None:
        obj_val = _finite(objective)
        if obj_val is None:
            raise BestSnapshotError(f"Non-finite objective in best_candidate_record: {source}")

    global_best = snapshot.get("global_best_objective")
    if global_best is not None:
        gb_val = _finite(global_best)
        if gb_val is None:
            raise BestSnapshotError(f"Non-finite global_best_objective: {source}")

    params = snapshot["parameters"]
    if not isinstance(params, Mapping):
        raise BestSnapshotError(f"parameters is not an object: {source}")

    names = params.get("optimized_names") or []
    normalized = params.get("normalized") or {}
    if not names:
        raise BestSnapshotError(f"Snapshot parameters.optimized_names is empty: {source}")
    if expected_n_params is not None and len(names) != expected_n_params:
        raise BestSnapshotError(
            f"Parameter count mismatch in {source}: expected {expected_n_params}, got {len(names)}"
        )

    missing = [name for name in names if name not in normalized]
    if missing:
        raise BestSnapshotError(
            f"Snapshot missing normalized values for {len(missing)} parameter(s) in {source}: "
            f"{missing[:3]}{'...' if len(missing) > 3 else ''}"
        )

    bad_values: List[str] = []
    for name in names:
        val = _finite(normalized[name])
        if val is None:
            bad_values.append(name)
    if bad_values:
        raise BestSnapshotError(
            f"Non-finite normalized parameter(s) in {source}: "
            f"{bad_values[:3]}{'...' if len(bad_values) > 3 else ''}"
        )


def load_init_x_norm(snapshot: Mapping[str, Any]) -> np.ndarray:
    """
    Build the CMA-ES warm-start vector in ``parameters.optimized_names`` order.

    Parameter order is deterministic in optimise.py (``DEFAULT_OPT_PARAM_NAMES``);
    the snapshot stores the same order used during that stage's CMA run.
    """
    validate_best_snapshot(snapshot)
    params = snapshot["parameters"]
    names: Sequence[str] = params.get("optimized_names") or []
    normalized: Mapping[str, float] = params.get("normalized") or {}
    x = np.asarray([float(normalized[name]) for name in names], dtype=np.float64)
    if x.ndim != 1 or x.size != len(names):
        raise BestSnapshotError(f"Invalid warm-start vector shape: {x.shape}")
    if not np.all(np.isfinite(x)):
        raise BestSnapshotError("Warm-start vector contains non-finite values")
    return x


def load_warm_start_from_json(
    json_path: Path,
    *,
    expected_n_params: Optional[int] = None,
) -> np.ndarray:
    """Load and validate a warm-start vector from generation_states/best.json."""
    path = Path(json_path)
    if not path.is_file():
        raise BestSnapshotError(f"Warm-start file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        snapshot = json.load(fh)
    validate_best_snapshot(snapshot, source=str(path), expected_n_params=expected_n_params)
    return load_init_x_norm(snapshot)


def _finite(value: Any) -> Optional[float]:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def _relative_error(sim: Optional[float], target: Optional[float]) -> Optional[float]:
    if sim is None or target is None or abs(target) <= 1e-12:
        return None
    return abs(sim - target) / abs(target)


def assess_stage_violations(
    record: Mapping[str, Any],
    config: AssessmentConfig,
) -> AssessmentResult:
    violations: List[Violation] = []
    metrics: Dict[str, Any] = {}

    if config.use_ventricular_pressure_constraint:
        lv = _finite(record.get("lv_p_max_mmHg"))
        rv = _finite(record.get("rv_p_max_mmHg"))
        peak_target = _finite(record.get("ventricular_peak_target_mmHg")) or config.peak_target_mmhg
        gate = peak_target + config.peak_tolerance_mmhg
        peak_max = max(v for v in (lv, rv) if v is not None) if (lv is not None or rv is not None) else None
        metrics.update(
            {
                "lv_p_max_mmHg": lv,
                "rv_p_max_mmHg": rv,
                "ventricular_peak_gate_mmHg": gate,
                "ventricular_peak_max_mmHg": peak_max,
            }
        )
        if peak_max is not None and peak_max > gate:
            violations.append(
                Violation(
                    constraint="ventricular_pressure",
                    message=(
                        f"Peak ventricular pressure {peak_max:.2f} mmHg exceeds gate "
                        f"{gate:.2f} mmHg (target {peak_target:.1f} + tol {config.peak_tolerance_mmhg:.1f})"
                    ),
                    details={"lv_p_max_mmHg": lv, "rv_p_max_mmHg": rv, "gate_mmHg": gate},
                )
            )

    if config.use_cco_constraint:
        cco_sim = _finite(record.get("cco_sim"))
        cco_target = _finite(record.get("cco_target"))
        cco_penalty = _finite(record.get("cco_penalty")) or 0.0
        rel_err = _relative_error(cco_sim, cco_target)
        metrics.update({"cco_sim": cco_sim, "cco_target": cco_target, "cco_relative_error": rel_err})
        cco_violated = rel_err is not None and rel_err > config.cco_relative_tol
        if not cco_violated and rel_err is None and cco_penalty > config.penalty_eps:
            cco_violated = True
        if cco_violated:
            violations.append(
                Violation(
                    constraint="cco",
                    message=(
                        f"CCO drift: sim={cco_sim}, target={cco_target}, "
                        f"rel_err={rel_err}, penalty={cco_penalty:.6g}"
                    ),
                    details={"cco_sim": cco_sim, "cco_target": cco_target, "cco_penalty": cco_penalty},
                )
            )

    if config.use_coronary_constraint:
        frac_sim = _finite(record.get("coronary_fraction_sim"))
        frac_target = _finite(record.get("coronary_target"))
        cor_penalty = _finite(record.get("cor_penalty")) or 0.0
        frac_err = abs(frac_sim - frac_target) if frac_sim is not None and frac_target is not None else None
        metrics.update(
            {
                "coronary_fraction_sim": frac_sim,
                "coronary_target": frac_target,
                "coronary_absolute_error": frac_err,
            }
        )
        cor_violated = frac_err is not None and frac_err > config.coronary_absolute_tol
        if not cor_violated and frac_err is None and cor_penalty > config.penalty_eps:
            cor_violated = True
        if cor_violated:
            violations.append(
                Violation(
                    constraint="coronary",
                    message=(
                        f"Coronary fraction drift: sim={frac_sim}, target={frac_target}, "
                        f"abs_err={frac_err}, penalty={cor_penalty:.6g}"
                    ),
                    details={
                        "coronary_fraction_sim": frac_sim,
                        "coronary_target": frac_target,
                        "cor_penalty": cor_penalty,
                    },
                )
            )

    if config.use_dominance_constraint:
        ratio_sim = _finite(record.get("co_rv_lv_ratio"))
        ratio_target = _finite(record.get("dominance_target"))
        dom_penalty = _finite(record.get("dominance_penalty")) or 0.0
        rel_err = _relative_error(ratio_sim, ratio_target)
        metrics.update(
            {
                "co_rv_lv_ratio": ratio_sim,
                "dominance_target": ratio_target,
                "dominance_relative_error": rel_err,
            }
        )
        dom_violated = rel_err is not None and rel_err > config.dominance_relative_tol
        if not dom_violated and rel_err is None and dom_penalty > config.penalty_eps:
            dom_violated = True
        if dom_violated:
            violations.append(
                Violation(
                    constraint="dominance",
                    message=(
                        f"RV/LV dominance drift: ratio={ratio_sim}, target={ratio_target}, "
                        f"rel_err={rel_err}, penalty={dom_penalty:.6g}"
                    ),
                    details={
                        "co_rv_lv_ratio": ratio_sim,
                        "dominance_target": ratio_target,
                        "dominance_penalty": dom_penalty,
                    },
                )
            )

    if config.use_pressure_constraint:
        pressure_penalty = _finite(record.get("pressure_penalty")) or 0.0
        mean_la = _finite(record.get("mean_p_la_mmHg"))
        mean_ra = _finite(record.get("mean_p_ra_mmHg"))
        metrics.update(
            {
                "pressure_penalty": pressure_penalty,
                "mean_p_la_mmHg": mean_la,
                "mean_p_ra_mmHg": mean_ra,
            }
        )
        if pressure_penalty > config.penalty_eps:
            violations.append(
                Violation(
                    constraint="atrial_pressure_ordering",
                    message=(
                        f"Atrial pressure ordering violated (mean LA >= mean RA): "
                        f"LA={mean_la}, RA={mean_ra}, penalty={pressure_penalty:.6g}"
                    ),
                    details={
                        "mean_p_la_mmHg": mean_la,
                        "mean_p_ra_mmHg": mean_ra,
                        "pressure_penalty": pressure_penalty,
                    },
                )
            )

    if config.use_sv_constraint:
        sv_penalty = _finite(record.get("sv_penalty")) or 0.0
        sv_lv_sim = _finite(record.get("sv_lv_sim_ml"))
        sv_rv_sim = _finite(record.get("sv_rv_sim_ml"))
        sv_lv_target = _finite(record.get("sv_lv_target_ml"))
        sv_rv_target = _finite(record.get("sv_rv_target_ml"))
        lv_rel = _relative_error(sv_lv_sim, sv_lv_target)
        rv_rel = _relative_error(sv_rv_sim, sv_rv_target)
        metrics.update(
            {
                "sv_penalty": sv_penalty,
                "sv_lv_sim_ml": sv_lv_sim,
                "sv_rv_sim_ml": sv_rv_sim,
                "sv_lv_relative_error": lv_rel,
                "sv_rv_relative_error": rv_rel,
            }
        )
        sv_metric_violation = (
            (lv_rel is not None and lv_rel > config.sv_relative_tol)
            or (rv_rel is not None and rv_rel > config.sv_relative_tol)
        )
        sv_violated = sv_metric_violation
        if not sv_violated and lv_rel is None and rv_rel is None and sv_penalty > config.penalty_eps:
            sv_violated = True
        if sv_violated:
            violations.append(
                Violation(
                    constraint="stroke_volume",
                    message=(
                        f"Stroke volume drift: LV {sv_lv_sim}/{sv_lv_target}, "
                        f"RV {sv_rv_sim}/{sv_rv_target}, penalty={sv_penalty:.6g}"
                    ),
                    details={
                        "sv_lv_sim_ml": sv_lv_sim,
                        "sv_rv_sim_ml": sv_rv_sim,
                        "sv_lv_target_ml": sv_lv_target,
                        "sv_rv_target_ml": sv_rv_target,
                        "sv_penalty": sv_penalty,
                    },
                )
            )

    return AssessmentResult(violations=violations, metrics=metrics)


def escalate_lambdas(
    current: Mapping[str, float],
    violations: Sequence[Violation],
    config: AssessmentConfig,
) -> Dict[str, float]:
    updated = {key: float(current[key]) for key in ESCALATABLE_LAMBDAS if key in current}
    for violation in violations:
        lambda_key = VIOLATION_TO_LAMBDA.get(violation.constraint)
        if lambda_key is None or lambda_key not in updated:
            continue
        ceiling = float(config.lambda_ceilings.get(lambda_key, float("inf")))
        scaled = updated[lambda_key] * config.lambda_scale_factor
        updated[lambda_key] = min(scaled, ceiling)
    return updated


def write_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def write_final_stage_pointer(output_root: Path, final_stage_name: str) -> None:
    pointer = {
        "final_stage_dir": final_stage_name,
        "final_stage_path": str(output_root / final_stage_name),
    }
    write_manifest(output_root / "final_stage.json", pointer)


@contextmanager
def cma_x0_override(warm_start_x: np.ndarray) -> Iterator[None]:
    """
    Deprecated fallback: prefer ``run_optimization(warm_start_json=...)`` in optimise.py.

    Temporarily replace the x0 passed to ``cma.CMAEvolutionStrategy.__init__``.
    """
    import cma

    original_init = cma.CMAEvolutionStrategy.__init__
    x_override = np.asarray(warm_start_x, dtype=np.float64).copy()

    def patched_init(self, x0, sigma0, *args, **kwargs):  # noqa: ARG001
        original_init(self, x_override, sigma0, *args, **kwargs)

    cma.CMAEvolutionStrategy.__init__ = patched_init
    try:
        logger.info(
            "CMA warm-start override active (dim=%d, ||x||=%.4f)",
            x_override.size,
            float(np.linalg.norm(x_override)),
        )
        yield
    finally:
        cma.CMAEvolutionStrategy.__init__ = original_init
