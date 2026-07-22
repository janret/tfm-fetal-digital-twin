"""
test_metrics_extraction.py
==========================
Unit tests for cardiac / Doppler metric extraction utilities defined in
SA/model_interface.py.

Each test uses a synthetic, analytically tractable signal so that expected
values can be computed by hand and used as ground-truth assertions.

Run with::

    python3 -m pytest SA/tests/test_metrics_extraction.py -v

Author: Biomedical Engineering Team
Date: 2026-02-20
"""

import sys
import os
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Make SA/ importable regardless of where pytest is invoked from
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(__file__)
_SA_DIR = os.path.abspath(os.path.join(_HERE, ".."))
if _SA_DIR not in sys.path:
    sys.path.insert(0, _SA_DIR)

from model_interface import (
    get_last_complete_cycle,
    find_peaks_simple,
    compute_SV,
    compute_CO,
    compute_EA,
    compute_DV_metrics,
    compute_AoI_integrals,
    compute_MPI,
    compute_PSV_EDV_RI,
    CANONICAL_OUTPUT_KEYS,
    ModelInterface,
)

# ---------------------------------------------------------------------------
# Helpers for building synthetic signals
# ---------------------------------------------------------------------------

def _time(t_end: float = 1.0, dt: float = 0.001) -> np.ndarray:
    """Uniformly sampled time array."""
    return np.arange(0.0, t_end, dt)


def _all_cycle_mask(t: np.ndarray) -> np.ndarray:
    """Mask that selects the entire time array."""
    return np.ones(t.size, dtype=bool)


# ===========================================================================
# get_last_complete_cycle
# ===========================================================================

class TestGetLastCompleteCycle:
    def test_basic(self):
        T = 0.5
        t = np.arange(0.0, 2.0, 0.001)  # 2 s of data
        mask = get_last_complete_cycle(t, T)
        assert mask.sum() > 0
        # The masked window should span approximately T seconds
        t_masked = t[mask]
        duration = t_masked[-1] - t_masked[0]
        assert abs(duration - T) < 0.01

    def test_insufficient_data(self):
        """If t is shorter than one cycle, mask should be all False."""
        T = 1.0
        t = np.arange(0.0, 0.5, 0.001)  # only 0.5 s
        mask = get_last_complete_cycle(t, t[-1] + 0.1)
        assert mask.sum() == 0

    def test_zero_period(self):
        t = np.arange(0.0, 1.0, 0.001)
        mask = get_last_complete_cycle(t, 0.0)
        assert mask.sum() == 0


# ===========================================================================
# find_peaks_simple
# ===========================================================================

class TestFindPeaksSimple:
    def test_single_peak(self):
        t = _time(1.0)
        sig = np.sin(2 * np.pi * t)  # 1 Hz sine, one cycle
        peaks = find_peaks_simple(sig, min_distance=50)
        # Expect exactly one peak near sample index 250 (quarter-period of 1 Hz)
        assert len(peaks) == 1
        assert abs(peaks[0] - 250) < 10

    def test_multiple_peaks(self):
        t = _time(5.0)
        sig = np.sin(2 * np.pi * t)  # 5 complete cycles
        peaks = find_peaks_simple(sig, min_distance=int(0.8 / 0.001))
        # Expect 5 peaks
        assert len(peaks) == 5

    def test_empty_signal(self):
        peaks = find_peaks_simple(np.array([1.0, 2.0]))  # too short
        assert len(peaks) == 0

    def test_flat_signal_no_peaks(self):
        sig = np.ones(200)
        peaks = find_peaks_simple(sig)
        assert len(peaks) == 0

    # ------------------------------------------------------------------
    # Fallback-specific tests: exercise the pure-NumPy path by mocking
    # scipy away so the ImportError branch is taken.
    # ------------------------------------------------------------------

    @staticmethod
    def _run_fallback(signal, min_prominence=None, min_distance=None):
        """Force the pure-NumPy fallback by hiding scipy.signal."""
        import sys
        import unittest.mock as mock
        with mock.patch.dict(sys.modules, {'scipy.signal': None}):
            # Re-import to pick up the mocked modules map
            import importlib
            import model_interface as _mi
            importlib.reload(_mi)
            result = _mi.find_peaks_simple(
                signal,
                min_prominence=min_prominence,
                min_distance=min_distance,
            )
        # Reload again without mock to restore normal state
        importlib.reload(_mi)
        return result

    def test_fallback_single_peak(self):
        """Fallback must find exactly one peak in a single-cycle sine."""
        t = _time(1.0)
        sig = np.sin(2 * np.pi * t)
        peaks = self._run_fallback(sig, min_distance=50)
        assert len(peaks) == 1
        assert abs(peaks[0] - 250) < 10

    def test_fallback_multiple_peaks(self):
        """Fallback must find 5 peaks in a 5-cycle sine."""
        t = _time(5.0)
        sig = np.sin(2 * np.pi * t)
        peaks = self._run_fallback(sig, min_distance=int(0.8 / 0.001))
        assert len(peaks) == 5

    def test_fallback_more_prominent_peak_wins_distance_filter(self):
        """When two peaks are within min_distance, the MORE PROMINENT one
        must be kept — not the first one encountered.  This is the critical
        difference from the original implementation."""
        # Peak A at 100 (height 0.5), peak B at 115 (height 0.8).
        # min_distance=50 → only one can survive; B is more prominent.
        sig = np.zeros(300)
        sig[99], sig[100], sig[101] = 0.3, 0.5, 0.3
        sig[114], sig[115], sig[116] = 0.4, 0.8, 0.4
        peaks = self._run_fallback(sig, min_distance=50, min_prominence=0.1)
        assert len(peaks) == 1, f"Expected 1 peak, got {peaks}"
        assert peaks[0] == 115, (
            f"Expected more-prominent peak at index 115, got {peaks[0]}"
        )

    def test_fallback_prominence_filters_noise(self):
        """Small ripple below the prominence threshold must be suppressed."""
        sig = np.zeros(1000)
        # Main peak (prominence ≈ 1.0, well above 5% threshold)
        sig[499], sig[500], sig[501] = 0.6, 1.0, 0.6
        # Noise peak (height 0.04; prominence 0.04 < 5% of ptp=1.0 = 0.05)
        sig[249], sig[250], sig[251] = 0.02, 0.04, 0.02
        peaks = self._run_fallback(sig)  # default: 5% prominence threshold
        assert len(peaks) == 1, f"Expected 1 peak after noise suppression, got {peaks}"
        assert peaks[0] == 500

    def test_fallback_ea_signal_two_peaks(self):
        """Fallback must correctly find both E and A peaks in a diastolic
        filling signal (the core use-case inside compute_EA)."""
        t = np.linspace(0.0, 1.0, 1000)
        sig = (
            80.0 * np.exp(-((t - 0.20) ** 2) / (2 * 0.03 ** 2))
            + 50.0 * np.exp(-((t - 0.75) ** 2) / (2 * 0.03 ** 2))
        )
        min_dist = max(1, int(sig.size * 0.15))  # = 150, matches compute_EA
        peaks = self._run_fallback(sig, min_distance=min_dist)
        assert len(peaks) == 2, f"Expected 2 peaks (E and A), got {peaks}"
        # E peak should be earlier and taller
        assert peaks[0] < peaks[1]
        assert sig[peaks[0]] > sig[peaks[1]]

    def test_fallback_flat_signal_no_peaks(self):
        """Fallback must return no peaks for a flat signal."""
        sig = np.ones(200)
        peaks = self._run_fallback(sig)
        assert len(peaks) == 0


# ===========================================================================
# compute_SV
# ===========================================================================

class TestComputeSV:
    def test_rectangular_pulse(self):
        """Rectangular positive pulse: SV = amplitude * duration."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        mask = _all_cycle_mask(t)

        # 50 mL/s for 0.3 s → SV = 15 mL
        qo = np.where((t >= 0.1) & (t < 0.4), 50.0, 0.0)
        sv = compute_SV(qo, t, mask)
        assert abs(sv - 15.0) < 0.5  # tolerance 0.5 mL

    def test_no_positive_flow_returns_nan(self):
        t = np.arange(0.0, 1.0, 0.001)
        qo = -np.ones_like(t)
        mask = _all_cycle_mask(t)
        assert np.isnan(compute_SV(qo, t, mask))

    def test_insufficient_mask_returns_nan(self):
        t = np.arange(0.0, 1.0, 0.001)
        qo = np.ones_like(t)
        mask = np.zeros(t.size, dtype=bool)
        assert np.isnan(compute_SV(qo, t, mask))

    def test_sinusoidal_flow(self):
        """Half-wave rectified sine: SV should equal the positive integral."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        mask = _all_cycle_mask(t)
        T_flow = 0.5  # ejection period = half-cycle
        qo = np.where(t < T_flow, np.sin(np.pi * t / T_flow) * 100, 0.0)
        _trapz = getattr(np, 'trapezoid', None) or np.trapz
        sv_expected = _trapz(qo[qo > 0], t[qo > 0])
        sv = compute_SV(qo, t, mask)
        assert abs(sv - sv_expected) < 1.0


# ===========================================================================
# compute_CO
# ===========================================================================

class TestComputeCO:
    def test_basic(self):
        sv = 5.0  # mL
        T = 0.5   # 120 bpm
        co = compute_CO(sv, T)
        assert abs(co - 600.0) < 1.0  # 5 mL / 0.5 s * 60 = 600 mL/min

    def test_nan_sv(self):
        assert np.isnan(compute_CO(np.nan, 0.5))

    def test_zero_period(self):
        assert np.isnan(compute_CO(5.0, 0.0))


# ===========================================================================
# compute_EA
# ===========================================================================

class TestComputeEA:
    def _make_two_peak_signal(self, t, E=80.0, A=50.0):
        """Build a synthetic AV-valve signal with clear E and A peaks."""
        # E peak at 20% of cycle, A peak at 75%
        sig = (
            E * np.exp(-((t - 0.20) ** 2) / (2 * 0.03 ** 2))
            + A * np.exp(-((t - 0.75) ** 2) / (2 * 0.03 ** 2))
        )
        return sig

    def test_ea_peaks_and_ratio(self):
        t = np.linspace(0.0, 1.0, 1000)
        mask = _all_cycle_mask(t)
        sig = self._make_two_peak_signal(t, E=80.0, A=50.0)
        e, a, ea = compute_EA(sig, t, mask)
        assert abs(e - 80.0) < 5.0
        assert abs(a - 50.0) < 5.0
        assert abs(ea - 80.0 / 50.0) < 0.2

    def test_cycle_boundary_rotation(self):
        """E-peak split at cycle window edge: rotation fallback must rescue detection."""
        t = np.linspace(0.0, 1.0, 1000)
        mask = _all_cycle_mask(t)
        # E-peak centred exactly at t=0.00 (the window boundary).
        # Because the peak is at the endpoint (not a strict interior maximum),
        # initial find_peaks_simple returns only 1 peak (the A-wave).
        # The rotation fallback rolls the signal to move the minimum to the
        # boundary, making both peaks interior → detection succeeds.
        sig = (
            80.0 * np.exp(-((t - 0.00) ** 2) / (2 * 0.03 ** 2))  # E at boundary
            + 50.0 * np.exp(-((t - 0.60) ** 2) / (2 * 0.03 ** 2))  # A mid-cycle
        )
        # Confirm initial detection really does fail (proves rotation is needed)
        min_dist = max(1, int(sig.size * 0.15))
        initial_peaks = find_peaks_simple(sig, min_distance=min_dist)
        assert len(initial_peaks) < 2, "Pre-condition: initial detection should find < 2 peaks"

        e, a, ea = compute_EA(sig, t, mask)
        assert not np.isnan(ea), "E/A should be computable after rotation fallback"
        assert abs(e - 80.0) < 5.0, f"E-peak should be ~80, got {e:.1f}"
        assert abs(a - 50.0) < 5.0, f"A-peak should be ~50, got {a:.1f}"
        assert abs(ea - 80.0 / 50.0) < 0.3

    def test_single_peak_returns_nan(self):
        """Single-peak signal (fusion): all outputs must be NaN."""
        t = np.linspace(0.0, 1.0, 1000)
        mask = _all_cycle_mask(t)
        sig = 80.0 * np.exp(-((t - 0.5) ** 2) / (2 * 0.05 ** 2))
        e, a, ea = compute_EA(sig, t, mask)
        # Should detect only one peak → NaN
        assert np.isnan(ea)

    def test_insufficient_mask_returns_nan(self):
        t = np.linspace(0.0, 1.0, 1000)
        mask = np.zeros(t.size, dtype=bool)
        assert compute_EA(np.ones_like(t), t, mask) == (np.nan, np.nan, np.nan)

    def test_small_signal_returns_nan(self):
        t = np.linspace(0.0, 1.0, 1000)
        mask = _all_cycle_mask(t)
        sig = np.ones_like(t) * 1e-15
        e, a, ea = compute_EA(sig, t, mask)
        assert all(np.isnan(v) for v in (e, a, ea))


# ===========================================================================
# compute_DV_metrics
# ===========================================================================

class TestComputeDVMetrics:
    def _make_dv_signal(self, t, S=1.0, D=0.7, a_val=0.3):
        """Synthetic DV waveform with S, D, and a-wave features."""
        # S peak at 20% of cycle
        sig = S * np.exp(-((t - 0.20) ** 2) / (2 * 0.05 ** 2))
        # D peak at 55% of cycle
        sig += D * np.exp(-((t - 0.55) ** 2) / (2 * 0.05 ** 2))
        # a trough at 80% of cycle (minimum)
        sig -= (S - a_val) * np.exp(-((t - 0.80) ** 2) / (2 * 0.04 ** 2)) * 0.5
        return sig

    def test_peaks_detected(self):
        t = np.linspace(0.0, 1.0, 2000)
        mask = _all_cycle_mask(t)
        sig = self._make_dv_signal(t, S=1.0, D=0.7, a_val=0.3)
        result = compute_DV_metrics(sig, t, mask)
        assert not np.isnan(result['DV_S_peak'])
        assert not np.isnan(result['DV_D_peak'])
        assert result['DV_S_peak'] >= result['DV_D_peak']

    def test_a_wave_reversal_flag(self):
        """When a-wave dips below zero, reversal flag should be 1.0."""
        t = np.linspace(0.0, 1.0, 2000)
        mask = _all_cycle_mask(t)
        # Make signal with clear S, D peaks but a reversed a-wave
        sig = np.zeros_like(t)
        # S peak
        sig += 1.0 * np.exp(-((t - 0.20) ** 2) / (2 * 0.05 ** 2))
        # D peak
        sig += 0.7 * np.exp(-((t - 0.55) ** 2) / (2 * 0.05 ** 2))
        # Reversed a-wave (negative)
        sig -= 0.5 * np.exp(-((t - 0.85) ** 2) / (2 * 0.04 ** 2))
        result = compute_DV_metrics(sig, t, mask)
        assert result['DV_a_wave_reversed'] == 1.0

    def test_piv_formula(self):
        """PIv = (S - a) / |TAMV|; verify manually for simple signal."""
        t = np.linspace(0.0, 1.0, 4000)
        mask = _all_cycle_mask(t)
        sig = self._make_dv_signal(t, S=1.0, D=0.7, a_val=0.3)
        result = compute_DV_metrics(sig, t, mask)
        tamv = float(np.mean(sig))
        piv_expected = (result['DV_S_peak'] - result['DV_a_wave']) / abs(tamv)
        assert abs(result['DV_PIv'] - piv_expected) < 0.05

    def test_insufficient_mask(self):
        t = np.linspace(0.0, 1.0, 100)
        mask = np.zeros(t.size, dtype=bool)
        result = compute_DV_metrics(np.ones_like(t), t, mask)
        assert all(np.isnan(v) for k, v in result.items() if k != 'DV_a_wave_reversed' or not np.isnan(v))


# ===========================================================================
# compute_AoI_integrals
# ===========================================================================

class TestComputeAoIIntegrals:
    def test_purely_systolic_positive(self):
        """All positive flow entirely within systole: sys=full integral, dias=0, IFI=1."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        sig = 10.0 * np.ones_like(t)
        mask = _all_cycle_mask(t)
        # Systole = entire cycle
        sys_m = np.ones_like(t, dtype=bool)
        sys_i, dias_i, ifi = compute_AoI_integrals(sig, t, mask, sys_m)
        assert abs(sys_i - 10.0) < 0.05
        assert abs(dias_i) < 1e-6
        assert abs(ifi - 1.0) < 0.01

    def test_ifi_below_one_with_retrograde_diastole(self):
        """Retrograde diastolic flow makes IFI < 1 (abnormal pattern)."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        # Systole 0–0.4 s: +10 mL/s → sys_i ≈ 4 mL
        # Diastole 0.4–1.0 s: −5 mL/s → dias_i ≈ −3 mL → total ≈ 1 mL
        # IFI = 1 / 4 = 0.25  (abnormal, 0 < IFI < 1)
        sig = np.where(t < 0.4, 10.0, -5.0)
        sys_m = t < 0.4
        mask = _all_cycle_mask(t)
        sys_i, dias_i, ifi = compute_AoI_integrals(sig, t, mask, sys_m)
        assert abs(sys_i - 4.0) < 0.1
        assert abs(dias_i - (-3.0)) < 0.1
        assert abs(ifi - 1.0 / 4.0) < 0.02

    def test_ifi_greater_than_one_healthy(self):
        """Positive diastolic flow makes IFI > 1 (healthy pattern)."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        # Systole 0–0.4 s: +10 mL/s → sys_i ≈ 4 mL
        # Diastole 0.4–1.0 s: +5 mL/s → dias_i ≈ 3 mL → total ≈ 7 mL
        # IFI = 7 / 4 = 1.75  (healthy, IFI > 1)
        sig = np.where(t < 0.4, 10.0, 5.0)
        sys_m = t < 0.4
        mask = _all_cycle_mask(t)
        sys_i, dias_i, ifi = compute_AoI_integrals(sig, t, mask, sys_m)
        assert abs(sys_i - 4.0) < 0.1
        assert abs(dias_i - 3.0) < 0.1
        assert abs(ifi - 7.0 / 4.0) < 0.02

    def test_ifi_negative_severe(self):
        """Net-negative total → IFI < 0 (severe retrograde pattern)."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        # Systole 0–0.3 s: +5 mL/s → sys_i ≈ 1.5 mL
        # Diastole 0.3–1.0 s: −10 mL/s → dias_i ≈ −7 mL → total ≈ −5.5 mL
        # IFI ≈ −5.5 / 1.5 ≈ −3.7  (severe)
        sig = np.where(t < 0.3, 5.0, -10.0)
        sys_m = t < 0.3
        mask = _all_cycle_mask(t)
        sys_i, dias_i, ifi = compute_AoI_integrals(sig, t, mask, sys_m)
        assert sys_i > 0
        assert dias_i < 0
        assert ifi < 0, f"IFI should be negative for severe retrograde, got {ifi:.3f}"

    def test_fallback_default_systole_first40pct(self):
        """Without a systolic_mask the first 40% is used and function still returns."""
        dt = 0.001
        t = np.arange(0.0, 1.0, dt)
        sig = np.where(t < 0.4, 8.0, 2.0)
        mask = _all_cycle_mask(t)
        sys_i, dias_i, ifi = compute_AoI_integrals(sig, t, mask)  # no systolic_mask
        assert not np.isnan(ifi)
        assert sys_i > 0

    def test_insufficient_mask_returns_nan(self):
        t = np.arange(0.0, 1.0, 0.001)
        mask = np.zeros(t.size, dtype=bool)
        sys_i, dias_i, ifi = compute_AoI_integrals(np.ones_like(t), t, mask)
        assert all(np.isnan(v) for v in (sys_i, dias_i, ifi))


# ===========================================================================
# compute_MPI
# ===========================================================================

class TestComputeMPI:
    def _make_valve_signals(self, t, av_open=(0.0, 0.35), sv_open=(0.05, 0.25)):
        """Build rectangular open/close valve signals over [0,1] s."""
        av = np.where((t >= av_open[0]) & (t < av_open[1]), 1.0, 0.0)
        sv = np.where((t >= sv_open[0]) & (t < sv_open[1]), 1.0, 0.0)
        return av, sv

    def test_basic_mpi(self):
        t = np.linspace(0.0, 1.0, 5000)
        mask = _all_cycle_mask(t)
        # AV open: 0–0.35 s (filling time), SL open: 0.05–0.25 s (ET = 0.20 s)
        av, sv = self._make_valve_signals(t, av_open=(0.0, 0.35), sv_open=(0.05, 0.25))
        mpi = compute_MPI(av, sv, t, mask)
        # ET = 0.20 s, FT = 0.35 s, overlap = 0.20 s (both open 0.05–0.25 s)
        # ICRT = T_cycle - ET - FT + overlap = 1.0 - 0.20 - 0.35 + 0.20 = 0.65 s
        # MPI = ICRT / ET = 0.65 / 0.20 = 3.25
        assert not np.isnan(mpi)
        assert mpi > 0.0

    def test_no_ejection_returns_nan(self):
        """If SL valve never opens, MPI cannot be computed."""
        t = np.linspace(0.0, 1.0, 1000)
        mask = _all_cycle_mask(t)
        av = np.ones_like(t) * 0.5
        sv = np.zeros_like(t)  # never open
        assert np.isnan(compute_MPI(av, sv, t, mask))

    def test_insufficient_mask_returns_nan(self):
        t = np.linspace(0.0, 1.0, 1000)
        mask = np.zeros(t.size, dtype=bool)
        av, sv = np.ones_like(t), np.ones_like(t)
        assert np.isnan(compute_MPI(av, sv, t, mask))


# ===========================================================================
# compute_PSV_EDV_RI
# ===========================================================================

class TestComputePSVEDVRI:
    def test_basic_arterial_signal(self):
        t = np.linspace(0.0, 1.0, 1000)
        mask = _all_cycle_mask(t)
        # PSV = 100, EDV = 30
        sig = 30 + 70 * np.abs(np.sin(2 * np.pi * t))
        psv, edv, ri = compute_PSV_EDV_RI(sig, t, mask)
        assert abs(psv - 100.0) < 1.0
        assert abs(edv - 30.0) < 1.0
        expected_ri = (100.0 - 30.0) / 100.0
        assert abs(ri - expected_ri) < 0.02

    def test_zero_psv_returns_nan_ri(self):
        t = np.linspace(0.0, 1.0, 100)
        mask = _all_cycle_mask(t)
        sig = np.zeros_like(t)
        psv, edv, ri = compute_PSV_EDV_RI(sig, t, mask)
        assert np.isnan(ri)

    def test_insufficient_mask_returns_nan(self):
        t = np.linspace(0.0, 1.0, 100)
        mask = np.zeros(t.size, dtype=bool)
        psv, edv, ri = compute_PSV_EDV_RI(np.ones_like(t), t, mask)
        assert all(np.isnan(v) for v in (psv, edv, ri))


# ===========================================================================
# Smoke test: run all metric functions together on a synthetic cardiac cycle
# ===========================================================================

class TestSmokeAllMetrics:
    """Quick end-to-end check that no function raises on a valid cycle."""

    def _cardiac_cycle(self):
        T = 0.5
        dt = 0.001
        t = np.arange(0.0, T, dt)
        # Forward-flow (semilunar) signal: Gaussian ejection pulse
        sv_sig = 80.0 * np.exp(-((t - 0.15) ** 2) / (2 * 0.04 ** 2))
        # AV-valve signal: two Gaussian diastolic peaks (E, A)
        av_sig = (
            60.0 * np.exp(-((t - 0.30) ** 2) / (2 * 0.03 ** 2))
            + 40.0 * np.exp(-((t - 0.43) ** 2) / (2 * 0.02 ** 2))
        )
        # DV signal: S, D peaks + mild a-trough
        dv_sig = (
            1.0 * np.exp(-((t - 0.10) ** 2) / (2 * 0.04 ** 2))
            + 0.7 * np.exp(-((t - 0.28) ** 2) / (2 * 0.04 ** 2))
            - 0.1 * np.exp(-((t - 0.45) ** 2) / (2 * 0.02 ** 2))
        )
        # AoI signal: predominantly positive with small retrograde notch
        ai_sig = (
            5.0 * np.exp(-((t - 0.15) ** 2) / (2 * 0.05 ** 2))
            - 0.5 * np.exp(-((t - 0.35) ** 2) / (2 * 0.03 ** 2))
        )
        mask = np.ones(t.size, dtype=bool)
        return t, sv_sig, av_sig, dv_sig, ai_sig, mask

    def test_no_exceptions_and_finite_or_nan(self):
        t, sv_sig, av_sig, dv_sig, ai_sig, mask = self._cardiac_cycle()

        results = {}
        results['SV'] = compute_SV(sv_sig, t, mask)
        results['CO'] = compute_CO(results['SV'], 0.5)
        results['EA'] = compute_EA(av_sig, t, mask)
        results['DV'] = compute_DV_metrics(dv_sig, t, mask)
        results['AoI'] = compute_AoI_integrals(ai_sig, t, mask, sv_sig > 0)
        results['MPI'] = compute_MPI(av_sig, sv_sig, t, mask)
        results['PSV_EDV_RI'] = compute_PSV_EDV_RI(sv_sig, t, mask)

        # All scalar results must be finite or NaN (no Inf, no exceptions)
        def _check(val):
            if isinstance(val, (tuple, list)):
                for v in val:
                    _check(v)
            elif isinstance(val, dict):
                for v in val.values():
                    _check(v)
            elif isinstance(val, float) and not np.isnan(val):
                assert np.isfinite(val), f"Non-finite value: {val}"

        _check(results)


# ===========================================================================
# CANONICAL_OUTPUT_KEYS consistency
# ===========================================================================

class TestCanonicalOutputKeys:
    """Verify CANONICAL_OUTPUT_KEYS is in sync with extract_outputs()."""

    def _make_mock_model(self):
        """Minimal mock that lets extract_outputs() run without a real solver."""
        T = 0.43
        dt = 5e-4
        n_c = 35
        t = np.arange(0.0, T * n_c, dt)
        tp = (t % T) / T

        def g(tp, mu, sigma, amp):
            return amp * np.exp(-((tp - mu) ** 2) / (2 * sigma ** 2))

        _sigs = {
            "AoV": np.clip(g(tp, 0.20, 0.07, 55) + g(tp, 0.08, 0.04, 8), 0, None),
            "PV":  np.clip(g(tp, 0.22, 0.08, 48) + g(tp, 0.09, 0.04, 7), 0, None),
            "MV":  np.clip(g(tp, 0.60, 0.04, 55) + g(tp, 0.78, 0.03, 35), 0, None),
            "TV":  np.clip(g(tp, 0.62, 0.04, 48) + g(tp, 0.79, 0.03, 30), 0, None),
            "AI":  g(tp, 0.20, 0.07, 35) - g(tp, 0.45, 0.04, 5),
            "DA":  np.clip(g(tp, 0.22, 0.07, 30), 0, None),
            "UA":  np.clip(10 + 8 * np.sin(2 * np.pi * tp), 0.5, None),
            "DV":  g(tp, 0.22, 0.05, 1.0) + g(tp, 0.60, 0.05, 0.65)
                   - g(tp, 0.85, 0.03, 0.12),
        }
        _ica = np.clip(g(tp, 0.22, 0.06, 22) + 8, 0, None)
        _sigs["ICA_L"] = _ica
        _sigs["ICA_R"] = _ica.copy()

        class _MockModel:
            def __init__(self):
                self.t = t

            def getConstant(self, comp, var):
                if var == "T":
                    return T
                raise KeyError(var)

            def getVariable(self, comp, var):
                _map = {
                    ("Bif_LVin_AA1out_Coronary_2out", "Qo1"): "AoV",
                    ("Bif_PAin_LUNG1out_DA2out", "Qo1"): "PV",
                    ("LA", "Qo"): "MV",
                    ("RA", "Qo"): "TV",
                    ("AI_RCL", "Qo"): "AI",
                    ("Bif_PAin_LUNG1out_DA2out", "Qo2"): "DA",
                    ("UA_RC", "Qo"): "UA",
                    ("Bif_UVin_DV1out_HE2out", "Qo1"): "DV",
                    ("ICaroAL_RCL", "Qo"): "ICA_L",
                    ("ICaroAR_RCL", "Qo"): "ICA_R",
                }
                key = (comp, var)
                name = _map.get(key)
                if name is not None and name in _sigs:
                    return _sigs[name]
                raise KeyError(f"{comp}.{var}")

        return _MockModel()

    def test_canonical_keys_match_extract_outputs(self):
        """CANONICAL_OUTPUT_KEYS must equal the keys returned by extract_outputs()."""
        mi = ModelInterface.__new__(ModelInterface)
        mi.model = self._make_mock_model()
        actual_keys = set(mi.extract_outputs().keys())
        canonical_keys = set(CANONICAL_OUTPUT_KEYS)
        assert actual_keys == canonical_keys, (
            f"Mismatch!\n"
            f"  In extract_outputs but not in CANONICAL: {sorted(actual_keys - canonical_keys)}\n"
            f"  In CANONICAL but not in extract_outputs: {sorted(canonical_keys - actual_keys)}"
        )

    def test_canonical_keys_count(self):
        """There should be exactly 45 canonical output keys."""
        assert len(CANONICAL_OUTPUT_KEYS) == 45, (
            f"Expected 45 canonical keys, got {len(CANONICAL_OUTPUT_KEYS)}"
        )

    def test_no_duplicate_canonical_keys(self):
        """CANONICAL_OUTPUT_KEYS must not contain duplicates."""
        assert len(CANONICAL_OUTPUT_KEYS) == len(set(CANONICAL_OUTPUT_KEYS)), (
            "CANONICAL_OUTPUT_KEYS contains duplicate entries"
        )
