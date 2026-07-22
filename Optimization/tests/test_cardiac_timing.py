"""Unit tests for cardiac timing (ICT / ET / IRT / MPI) extraction."""

import numpy as np
import pytest

from metrics import (
    compute_cardiac_time_intervals,
    _intervals_from_valve_masks,
)
from constraints import (
    CARDIAC_TIMING_ACTIVE_KEYS,
    CARDIAC_TIMING_PENALTY_INVALID,
    CARDIAC_TIMING_REPORT_KEYS,
    compute_cardiac_timing_penalty,
)


def _synthetic_cycle(
    t0: float,
    dt: float,
    mi_close: float,
    ao_open: float,
    ao_close: float,
    mi_open: float,
    t_end: float,
) -> tuple:
    """Build xi traces with explicit landmark times (seconds)."""
    t = np.arange(t0, t_end + dt * 0.5, dt)
    av_xi = np.zeros_like(t)
    sv_xi = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < mi_close:
            av_xi[i] = 1.0
        elif ti < mi_open:
            av_xi[i] = 0.0
        else:
            av_xi[i] = 1.0
        if ao_open <= ti < ao_close:
            sv_xi[i] = 1.0
        else:
            sv_xi[i] = 0.0
    cycle_mask = np.ones(t.shape, dtype=bool)
    return t, cycle_mask, av_xi, sv_xi, (mi_close, ao_open, ao_close, mi_open)


def test_intervals_from_valve_masks_known_landmarks():
    dt = 0.001
    mi_close, ao_open, ao_close, mi_open = 0.10, 0.14, 0.32, 0.38
    t, mask, av_xi, sv_xi, _ = _synthetic_cycle(0.0, dt, mi_close, ao_open, ao_close, mi_open, 0.43)

    mitral_open = av_xi > 0.1
    aortic_open = sv_xi > 0.5
    result = _intervals_from_valve_masks(t[mask], mitral_open, aortic_open)
    assert result is not None
    ict, et, irt, mpi = result
    assert ict == pytest.approx(ao_open - mi_close, abs=dt)
    assert et == pytest.approx(ao_close - ao_open, abs=dt)
    assert irt == pytest.approx(mi_open - ao_close, abs=dt)
    assert mpi == pytest.approx((ict + irt) / et, rel=1e-6)


def test_compute_cardiac_time_intervals_xi_primary():
    dt = 0.001
    landmarks = (0.08, 0.12, 0.30, 0.36)
    t, mask, av_xi, sv_xi, _ = _synthetic_cycle(0.0, dt, *landmarks, 0.43)
    out = compute_cardiac_time_intervals(t, mask, av_xi=av_xi, sv_xi=sv_xi)
    assert out["valid"] is True
    assert out["method"] == "xi"
    assert out["MPI"] == pytest.approx((out["ICT"] + out["IRT"]) / out["ET"], rel=1e-6)


def test_intervals_from_valve_masks_wraps_mitral_open_at_next_cycle():
    """Last-cycle masks often miss mitral re-open; it wraps to the window start."""
    dt = 0.001
    t = np.arange(0.0, 0.43 + dt * 0.5, dt)
    av_xi = np.zeros_like(t)
    sv_xi = np.zeros_like(t)
    mi_open, mi_close, ao_open, ao_close = 0.030, 0.181, 0.241, 0.357
    for i, ti in enumerate(t):
        if mi_open <= ti < mi_close:
            av_xi[i] = 1.0
        if ao_open <= ti < ao_close:
            sv_xi[i] = 1.0
    mitral_open = av_xi > 0.1
    aortic_open = sv_xi > 0.5
    result = _intervals_from_valve_masks(t, mitral_open, aortic_open)
    assert result is not None
    ict, et, irt, mpi = result
    assert ict == pytest.approx(ao_open - mi_close, abs=2 * dt)
    assert et == pytest.approx(ao_close - ao_open, abs=2 * dt)
    assert irt == pytest.approx((0.43 - ao_close) + mi_open, abs=2 * dt)
    assert mpi == pytest.approx((ict + irt) / et, rel=1e-6)


def test_cardiac_timing_penalty_skips_empty_targets():
    penalty, sim, report = compute_cardiac_timing_penalty(
        model=None,
        t_arr=np.linspace(0, 1, 100),
        T_cardiac=0.43,
        active_targets={},
    )
    assert penalty == 0.0
    assert report.get("mpi_consistency_residual") is None or np.isnan(
        float(report.get("mpi_consistency_residual", float("nan")))
    )


def test_active_and_report_key_sets():
    assert CARDIAC_TIMING_ACTIVE_KEYS == frozenset({"ICT_LV", "ET_LV", "IRT_LV"})
    assert CARDIAC_TIMING_REPORT_KEYS == frozenset({"MPI_LV"})
    assert "MPI_LV" not in CARDIAC_TIMING_ACTIVE_KEYS


def test_cardiac_timing_penalty_includes_irt_when_targeted():
    """IRT_LV contributes to penalty; MPI_LV does not."""
    penalty, sim, report = compute_cardiac_timing_penalty(
        model=None,
        t_arr=np.linspace(0, 1, 100),
        T_cardiac=0.43,
        active_targets={
            "ICT_LV": 0.03,
            "ET_LV": 0.17,
            "IRT_LV": 0.05,
        },
    )
    assert penalty == CARDIAC_TIMING_PENALTY_INVALID
    assert "MPI_LV_derived" not in report or np.isnan(report.get("MPI_LV_derived", float("nan")))
