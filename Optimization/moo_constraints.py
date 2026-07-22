"""
Hard inequality constraints for pymoo NSGA-II (G <= 0 feasible).

Positive G_i means constraint i is violated. Reuses AssessmentConfig
thresholds from adaptive_stage_utils.assess_stage_violations.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from adaptive_stage_utils import AssessmentConfig, _finite, _relative_error
from constraints import CARDIAC_TIMING_PENALTY_INVALID, SV_PENALTY_INVALID

MOO_CONSTRAINT_NAMES: Sequence[str] = (
    "g_sim",
    "g_timing",
    "g_sv_invalid",
    "g_cco",
    "g_cor",
    "g_dom",
    "g_pressure",
    "g_sv_tol",
    "g_vent_pressure",
)

CONSTRAINT_VIOLATION_LARGE = 1.0


def failed_constraint_vector() -> np.ndarray:
    """All constraints violated (simulation / evaluation failure)."""
    return np.full(len(MOO_CONSTRAINT_NAMES), CONSTRAINT_VIOLATION_LARGE, dtype=np.float64)


def build_constraint_violations(
    record: Mapping[str, Any],
    config: AssessmentConfig,
    *,
    sim_ok: bool = True,
) -> np.ndarray:
    """
    Build pymoo inequality constraint vector (positive = violated, feasible when <= 0).

    Parameters
    ----------
    record
        Evaluation record from evaluate_candidate (same schema as CMA-ES eval log).
    config
        Thresholds aligned with adaptive stage assessment.
    sim_ok
        False when simulation failed before a full record was built.
    """
    g = np.zeros(len(MOO_CONSTRAINT_NAMES), dtype=np.float64)

    if not sim_ok:
        return failed_constraint_vector()

    g[0] = 0.0  # g_sim satisfied when sim_ok

    timing_penalty = _finite(record.get("cardiac_timing_penalty"))
    if timing_penalty is not None and timing_penalty >= CARDIAC_TIMING_PENALTY_INVALID - 1e-6:
        g[1] = CONSTRAINT_VIOLATION_LARGE
    else:
        g[1] = 0.0

    sv_penalty = _finite(record.get("sv_penalty"))
    if sv_penalty is not None and sv_penalty >= SV_PENALTY_INVALID - 1e-6:
        g[2] = CONSTRAINT_VIOLATION_LARGE
    else:
        g[2] = 0.0

    if config.use_cco_constraint:
        cco_sim = _finite(record.get("cco_sim"))
        cco_target = _finite(record.get("cco_target"))
        rel_err = _relative_error(cco_sim, cco_target)
        cco_penalty = _finite(record.get("cco_penalty")) or 0.0
        if rel_err is not None:
            g[3] = max(0.0, rel_err - config.cco_relative_tol)
        elif cco_penalty > config.penalty_eps:
            g[3] = CONSTRAINT_VIOLATION_LARGE
        else:
            g[3] = 0.0
    else:
        g[3] = 0.0

    if config.use_coronary_constraint:
        frac_sim = _finite(record.get("coronary_fraction_sim"))
        frac_target = _finite(record.get("coronary_target"))
        cor_penalty = _finite(record.get("cor_penalty")) or 0.0
        if frac_sim is not None and frac_target is not None:
            g[4] = max(0.0, abs(frac_sim - frac_target) - config.coronary_absolute_tol)
        elif cor_penalty > config.penalty_eps:
            g[4] = CONSTRAINT_VIOLATION_LARGE
        else:
            g[4] = 0.0
    else:
        g[4] = 0.0

    if config.use_dominance_constraint:
        ratio_sim = _finite(record.get("co_rv_lv_ratio"))
        ratio_target = _finite(record.get("dominance_target"))
        dom_penalty = _finite(record.get("dominance_penalty")) or 0.0
        rel_err = _relative_error(ratio_sim, ratio_target)
        if rel_err is not None:
            g[5] = max(0.0, rel_err - config.dominance_relative_tol)
        elif dom_penalty > config.penalty_eps:
            g[5] = CONSTRAINT_VIOLATION_LARGE
        else:
            g[5] = 0.0
    else:
        g[5] = 0.0

    if config.use_pressure_constraint:
        pressure_penalty = _finite(record.get("pressure_penalty")) or 0.0
        g[6] = CONSTRAINT_VIOLATION_LARGE if pressure_penalty > config.penalty_eps else 0.0
    else:
        g[6] = 0.0

    if config.use_sv_constraint:
        sv_lv_sim = _finite(record.get("sv_lv_sim_ml"))
        sv_rv_sim = _finite(record.get("sv_rv_sim_ml"))
        sv_lv_target = _finite(record.get("sv_lv_target_ml"))
        sv_rv_target = _finite(record.get("sv_rv_target_ml"))
        lv_rel = _relative_error(sv_lv_sim, sv_lv_target)
        rv_rel = _relative_error(sv_rv_sim, sv_rv_target)
        sv_penalty_val = _finite(record.get("sv_penalty")) or 0.0
        violations = []
        if lv_rel is not None:
            violations.append(max(0.0, lv_rel - config.sv_relative_tol))
        if rv_rel is not None:
            violations.append(max(0.0, rv_rel - config.sv_relative_tol))
        if violations:
            g[7] = max(violations)
        elif lv_rel is None and rv_rel is None and sv_penalty_val > config.penalty_eps:
            g[7] = CONSTRAINT_VIOLATION_LARGE
        else:
            g[7] = 0.0
    else:
        g[7] = 0.0

    if config.use_ventricular_pressure_constraint:
        lv = _finite(record.get("lv_p_max_mmHg"))
        rv = _finite(record.get("rv_p_max_mmHg"))
        peak_target = _finite(record.get("ventricular_peak_target_mmHg")) or config.peak_target_mmhg
        gate = peak_target + config.peak_tolerance_mmhg
        peak_max = max(v for v in (lv, rv) if v is not None) if (lv is not None or rv is not None) else None
        if peak_max is not None and peak_max > gate:
            g[8] = peak_max - gate
        else:
            g[8] = 0.0
    else:
        g[8] = 0.0

    return g


def is_feasible(G: np.ndarray, tol: float = 1e-9) -> bool:
    return bool(np.all(np.asarray(G, dtype=np.float64) <= tol))
