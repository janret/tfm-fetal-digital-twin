#!/usr/bin/env python3
"""
Plateau Detector
================

Implements the plateau-detection algorithm used by the auto-convergence
framework to decide when a sequence of convergence-metric values has
stabilised.

A *plateau* is defined as a sliding window of `window_size` consecutive
(tFinal, metric) pairs in which **all** of the following conditions hold:

1. The coefficient of variation within the window is small:
       std(window) / mean(window)  <  rel_change_threshold

2. The magnitude of the linear-regression slope, normalised by the window
   mean, is small:
       |slope| * x_range / mean  <  slope_threshold

Both criteria must be satisfied simultaneously so that a temporary
near-horizontal segment is not mistaken for a true plateau.
Threshold checks are strict (`<`), not inclusive (`<=`).

Typical usage
-------------
    from plateau_detector import detect_plateau

    result = detect_plateau(convergence_dict)
    if result.is_plateau:
        print(f"Plateau at tFinal = {result.plateau_tFinal}s  "
              f"(metric ≈ {result.plateau_mean:.3e})")
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, List


# ---------------------------------------------------------------------------
# Public result container
# ---------------------------------------------------------------------------

@dataclass
class PlateauResult:
    """Return value of :func:`detect_plateau`."""

    is_plateau: bool
    """True when a plateau has been detected."""

    plateau_tFinal: Optional[float]
    """Smallest tFinal in the detected plateau window, or *None*."""

    plateau_mean: Optional[float]
    """Mean convergence value inside the plateau window, or *None*."""

    window_tFinals: List[float]
    """tFinal values in the analysis window (empty if insufficient data)."""

    window_values: List[float]
    """Convergence values in the analysis window (empty if insufficient data)."""

    rel_change: float
    """Coefficient of variation std/mean for the window (0 if insufficient data)."""

    slope_normalized: float
    """
    Absolute slope of the linear fit through the window, normalised by the
    window mean and the x-range (0 when insufficient valid data).
    """

    n_valid: int
    """Number of finite, positive convergence values available."""


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def detect_plateau(
    convergence_dict: Dict[float, float],
    window_size: int = 4,
    rel_change_threshold: float = 0.35,
    slope_threshold: float = 0.35,
) -> PlateauResult:
    """
    Determine whether the convergence metric has reached a plateau.

    Parameters
    ----------
    convergence_dict:
        Mapping ``{tFinal: convergence_value}``.  Values that are NaN or
        non-positive are treated as invalid and skipped.
    window_size:
        Number of consecutive valid points that must all satisfy the plateau
        criteria.  Must be at least 2; values below 3 may produce unreliable
        results because a single-point slope is undefined.
    rel_change_threshold:
        Maximum allowed coefficient of variation ``std / mean`` within the
        window for a plateau to be declared.
    slope_threshold:
        Maximum allowed normalised slope ``|slope| * x_range / mean``
        within the window for a plateau to be declared.

    Returns
    -------
    PlateauResult
    """
    # Build a sorted list of (tFinal, value) with only valid (finite >0) data.
    if window_size < 2:
        raise ValueError(f"window_size must be at least 2, got {window_size}")

    valid_pairs = [
        (float(t), float(v))
        for t, v in sorted(convergence_dict.items())
        if np.isfinite(v) and v > 0
    ]

    n_valid = len(valid_pairs)

    _empty = PlateauResult(
        is_plateau=False,
        plateau_tFinal=None,
        plateau_mean=None,
        window_tFinals=[],
        window_values=[],
        rel_change=0.0,
        slope_normalized=0.0,
        n_valid=n_valid,
    )

    if n_valid < window_size:
        return _empty

    # Use the most recent `window_size` valid points.
    window = valid_pairs[-window_size:]
    w_t = np.array([p[0] for p in window], dtype=float)
    w_v = np.array([p[1] for p in window], dtype=float)

    mean_v = float(np.mean(w_v))
    if mean_v == 0.0:
        return _empty

    # 1) Window variability via coefficient of variation
    rel_change = float(np.std(w_v) / mean_v)

    # 2) Normalised slope via linear regression
    x_range = float(w_t[-1] - w_t[0])
    if x_range > 0:
        coeffs = np.polyfit(w_t, w_v, 1)   # [slope, intercept]
        slope_normalized = float(abs(coeffs[0]) * x_range / mean_v)
    else:
        slope_normalized = 0.0

    is_plateau = (rel_change < rel_change_threshold) and (slope_normalized < slope_threshold)

    return PlateauResult(
        is_plateau=is_plateau,
        plateau_tFinal=float(w_t[0]) if is_plateau else None,
        plateau_mean=mean_v if is_plateau else None,
        window_tFinals=list(w_t),
        window_values=list(w_v),
        rel_change=rel_change,
        slope_normalized=slope_normalized,
        n_valid=n_valid,
    )


# ---------------------------------------------------------------------------
# Summary / diagnostics helpers
# ---------------------------------------------------------------------------

def plateau_summary(result: PlateauResult) -> str:
    """
    Return a human-readable multi-line summary of a :class:`PlateauResult`.
    """
    lines: List[str] = []
    lines.append(f"  Valid data points  : {result.n_valid}")
    lines.append(f"  Window tFinals     : {result.window_tFinals}")
    lines.append(f"  Window values      : {[f'{v:.4e}' for v in result.window_values]}")
    lines.append(f"  Variability (CV)   : {result.rel_change:.4f}")
    lines.append(f"  Normalised slope   : {result.slope_normalized:.4f}")
    if result.is_plateau:
        lines.append(f"  ✓ PLATEAU DETECTED at tFinal = {result.plateau_tFinal}s "
                     f"(mean ≈ {result.plateau_mean:.4e})")
    else:
        lines.append("  — No plateau detected yet")
    return "\n".join(lines)


def find_best_tFinal(
    convergence_dict: Dict[float, float],
    plateau_result: PlateauResult,
) -> Optional[float]:
    """
    Select the recommended tFinal from simulation results.

    Priority:
    1. If a plateau was detected, return the *first* tFinal in the plateau
       window (earliest point where values stabilise).
    2. Otherwise, return the tFinal with the lowest valid convergence value.

    Parameters
    ----------
    convergence_dict:
        Full ``{tFinal: value}`` mapping.
    plateau_result:
        Output of :func:`detect_plateau`.

    Returns
    -------
    float or None
    """
    if plateau_result.is_plateau and plateau_result.plateau_tFinal is not None:
        return plateau_result.plateau_tFinal

    # Fallback: minimum valid value
    valid = {
        t: v for t, v in convergence_dict.items()
        if np.isfinite(v) and v > 0
    }
    if not valid:
        return None
    return min(valid, key=valid.__getitem__)
