#!/usr/bin/env python3
"""
Auto-Convergence Runner
=======================

Adaptive framework that automatically determines the minimum simulation
horizon (tFinal) required for *model_fetal_36* to reach a periodic
steady state.

Algorithm
---------
1. Start at ``T_START`` seconds and run the model.
2. After every simulation compute ``checkConvergence(T_CYCLE)`` — the
   Euclidean norm of the state difference between the last cardiac cycle
   and the one immediately before it.
3. Once at least ``MIN_RUNS`` simulations have been collected, apply
   :func:`~plateau_detector.detect_plateau` to the accumulated metrics.
4. When a plateau is detected **stop** and report the recommended tFinal.
5. If the range ``[T_START, T_MAX]`` is exhausted without a plateau, report
   the tFinal with the lowest convergence value as the best available
   estimate.

The script reuses :func:`~convergence_checker.plot_convergence` to produce
the same diagnostic figures as the existing ``convergence_checker.py``
while adding a second figure that highlights the detected plateau region.

Configuration
-------------
All tunable parameters are defined as module-level constants near the top of
this file.  Adjust them before running if the default sweep range or plateau
criteria need to be changed.

Usage
-----
    cd /path/to/TFM          # repository root
    python tFinal_convergence/auto_convergence_runner.py

Output
------
* Terminal output + timestamped log under ``tFinal_convergence/logs/``
* Convergence plot       → ``tFinal_convergence/plots/auto_convergence.png``
* Plateau detail plot    → ``tFinal_convergence/plots/plateau_detail.png``
"""

import sys
import os
import datetime as dt
from typing import Dict
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration — edit these constants to customise the sweep
# ---------------------------------------------------------------------------

T_START: float = 5.0        # First tFinal value to test (seconds)
T_STEP: float  = 5.0        # Increment between successive tFinal values
T_MAX: float   = 100.0      # Upper bound; search stops here if no plateau found
T_CYCLE: float = 0.43       # Cardiac-cycle duration (seconds)

# Plateau-detection parameters (passed directly to plateau_detector)
WINDOW_SIZE: int         = 4     # Sliding-window width (number of valid points)
REL_CHANGE_THRESHOLD: float = 0.35   # Max coefficient of variation (std/mean) in window
# SLOPE_THRESHOLD intentionally matches REL_CHANGE_THRESHOLD by default for a
# balanced "bounded oscillation + near-flat trend" criterion; tune independently if needed.
SLOPE_THRESHOLD: float       = 0.35  # Max normalised slope in window

# Minimum number of simulations to run before plateau detection is activated.
# Set equal to WINDOW_SIZE so that the very first plateau check always has
# enough data points to fill the sliding window.
MIN_RUNS: int = WINDOW_SIZE

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.append(WORKSPACE_ROOT)


# ---------------------------------------------------------------------------
# Logging helper (identical pattern to convergence_checker.py)
# ---------------------------------------------------------------------------

class TeeStream:
    """Mirror writes to multiple stream-like objects."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def setup_terminal_logging(script_name: str):
    """Route terminal output to both console and a timestamped log file."""
    log_dir = os.path.join(SCRIPT_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    timestamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'{script_name}_{timestamp}.log')
    log_handle = open(log_path, 'w', encoding='utf-8')

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_handle)
    sys.stderr = TeeStream(original_stderr, log_handle)

    print(f'Logging terminal output to: {log_path}')
    return log_handle, original_stdout, original_stderr


# ---------------------------------------------------------------------------
# Import solver libraries
# ---------------------------------------------------------------------------

try:
    import libcellmlSolver
    from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper
    from libcellmlSolver import model as model_module
except Exception as exc:
    print('Error importing libcellmlSolver:', exc)
    raise

# Reuse plotting utility from convergence_checker.py
from convergence_checker import plot_convergence

# Plateau detection
from plateau_detector import (
    detect_plateau,
    plateau_summary,
    find_best_tFinal,
)


# ---------------------------------------------------------------------------
# Core simulation step
# ---------------------------------------------------------------------------

def _run_one(model_solver, tFinal: float, t_cycle: float) -> float:
    """
    Reset model, run to *tFinal*, and return the convergence metric.

    Returns NaN on any error.
    """
    try:
        model_solver.resetStatesAndConstants()
        print(f'  Running tFinal = {tFinal}s …', end=' ', flush=True)
        model_solver.solve(tFinal=tFinal)
        value = model_solver.checkConvergence(t_cycle)
        print(f'metric = {value:.6e}')
        return float(value)
    except Exception as exc:
        print(f'ERROR — {exc}')
        return float('nan')


# ---------------------------------------------------------------------------
# Adaptive sweep
# ---------------------------------------------------------------------------

def adaptive_sweep(
    model_solver,
    t_cycle: float = T_CYCLE,
    t_start: float = T_START,
    t_step: float  = T_STEP,
    t_max: float   = T_MAX,
    min_runs: int  = MIN_RUNS,
    window_size: int             = WINDOW_SIZE,
    rel_change_threshold: float  = REL_CHANGE_THRESHOLD,
    slope_threshold: float       = SLOPE_THRESHOLD,
):
    """
    Incrementally simulate the model, growing tFinal until a plateau is
    detected in the convergence metric or *t_max* is exhausted.

    Parameters
    ----------
    model_solver:
        A :class:`libcellmlSolver.model.ModelSolver` instance, already
        initialised with the desired CellML model.
    t_cycle:
        Cardiac-cycle period (seconds).
    t_start, t_step, t_max:
        Sweep range parameters.
    min_runs:
        Minimum number of simulations before plateau detection is attempted.
    window_size, rel_change_threshold, slope_threshold:
        Parameters forwarded to :func:`~plateau_detector.detect_plateau`.

    Returns
    -------
    tuple(convergence_dict, PlateauResult, recommended_tFinal)
    """
    convergence_dict: Dict[float, float] = {}
    plateau_result   = None
    tFinal           = t_start
    run_count        = 0

    print()
    print("=" * 70)
    print("Adaptive convergence sweep")
    print(f"  Range      : {t_start}s  →  {t_max}s  (step {t_step}s)")
    print(
        f"  Plateau window : {window_size} points, "
        f"CV < {rel_change_threshold}, slope < {slope_threshold}"
    )
    print("=" * 70)

    while tFinal <= t_max:
        value = _run_one(model_solver, tFinal, t_cycle)
        convergence_dict[tFinal] = value
        run_count += 1

        # Attempt plateau detection once we have enough data points
        if run_count >= min_runs:
            plateau_result = detect_plateau(
                convergence_dict,
                window_size=window_size,
                rel_change_threshold=rel_change_threshold,
                slope_threshold=slope_threshold,
            )
            print(f"\n  [Plateau check after {run_count} runs]")
            print(plateau_summary(plateau_result))
            print()

            if plateau_result.is_plateau:
                print("  ✓ Plateau detected — stopping sweep early.")
                break

        tFinal += t_step

    # If the loop ended without triggering a plateau check (< min_runs total)
    # produce a final check anyway.
    if plateau_result is None or not plateau_result.is_plateau:
        plateau_result = detect_plateau(
            convergence_dict,
            window_size=window_size,
            rel_change_threshold=rel_change_threshold,
            slope_threshold=slope_threshold,
        )

    recommended = find_best_tFinal(convergence_dict, plateau_result)
    return convergence_dict, plateau_result, recommended


# ---------------------------------------------------------------------------
# Enhanced plot with plateau region highlighted
# ---------------------------------------------------------------------------

def plot_plateau_detail(
    convergence_dict: Dict[float, float],
    plateau_result,
    output_path: str,
):
    """
    Generate a detail plot that highlights the plateau window.

    This figure is produced in addition to the standard convergence plot.
    """
    tFinals   = np.array(sorted(convergence_dict.keys()),         dtype=float)
    conv_vals = np.array([convergence_dict[t] for t in tFinals],  dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5))

    finite_mask = np.isfinite(conv_vals)
    if finite_mask.any():
        ax.semilogy(
            tFinals[finite_mask], conv_vals[finite_mask],
            'o-', linewidth=2, markersize=7, color='steelblue',
            label='Convergence metric',
        )

    if (~finite_mask).any():
        # Place invalid-value markers at the minimum finite value (or a
        # neutral fallback of 1.0 when no finite data is available yet).
        invalid_y = np.nanmin(conv_vals[finite_mask]) if finite_mask.any() else 1.0
        ax.plot(
            tFinals[~finite_mask],
            np.full((~finite_mask).sum(), invalid_y),
            'x', color='tab:red', markersize=9, label='Invalid value',
        )

    # Highlight the plateau window
    if plateau_result.is_plateau and plateau_result.window_tFinals:
        w_t = np.array(plateau_result.window_tFinals)
        w_v = np.array(plateau_result.window_values)
        ax.semilogy(
            w_t, w_v,
            's', markersize=12, markerfacecolor='none',
            markeredgecolor='darkorange', markeredgewidth=2.5,
            label='Plateau window',
            zorder=5,
        )
        # Shade the plateau region
        ax.axvspan(
            w_t[0], w_t[-1],
            alpha=0.12, color='darkorange',
            label=f'Plateau region ({w_t[0]:.0f}–{w_t[-1]:.0f}s)',
        )
        # Mark the recommended tFinal
        if plateau_result.plateau_tFinal is not None:
            ax.axvline(
                plateau_result.plateau_tFinal,
                color='green', linestyle='--', linewidth=2,
                label=f'Recommended tFinal = {plateau_result.plateau_tFinal:.0f}s',
            )

    ax.set_xlabel('tFinal (seconds)', fontsize=12)
    ax.set_ylabel('Convergence Metric (log scale)', fontsize=12)
    ax.set_title(
        'Auto-Convergence: Plateau Detection Detail',
        fontsize=14, fontweight='bold',
    )
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f'Plateau detail plot saved to: {output_path}')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    """Main execution function."""
    model_path            = os.path.join(WORKSPACE_ROOT, 'model_fetal_36', 'Main.cellml')
    sundials_include_path = os.path.join(WORKSPACE_ROOT, 'include')
    sundials_lib_path     = os.path.join(WORKSPACE_ROOT, 'lib')

    print("=" * 70)
    print("Auto-Convergence Runner  —  model_fetal_36")
    print("=" * 70)
    print(f"Model        : {model_path}")
    print(f"Cardiac cycle: {T_CYCLE}s")
    print(f"Sweep        : {T_START}s → {T_MAX}s  step {T_STEP}s")
    print(f"Min runs     : {MIN_RUNS}")
    print(
        f"Plateau window: {WINDOW_SIZE} pts | "
        f"CV < {REL_CHANGE_THRESHOLD} | slope < {SLOPE_THRESHOLD}"
    )
    print("=" * 70)

    # Build model solver
    wrapper = LibcellMLWrapper.createFromCellML(
        model_path,
        sundials_include_path=sundials_include_path,
        sundials_lib_path=sundials_lib_path,
    )
    m = model_module.ModelSolver(wrapper=wrapper)

    # Run adaptive sweep
    convergence_dict, plateau_result, recommended = adaptive_sweep(m)

    # Output directory
    output_dir = os.path.join(SCRIPT_DIR, 'plots')
    os.makedirs(output_dir, exist_ok=True)

    # Standard convergence plot (reuses existing function)
    std_plot_path = os.path.join(output_dir, 'auto_convergence.png')
    plot_convergence(convergence_dict, std_plot_path)

    # Plateau detail plot
    detail_plot_path = os.path.join(output_dir, 'plateau_detail.png')
    plot_plateau_detail(convergence_dict, plateau_result, detail_plot_path)

    # Final summary
    print()
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print("\nConvergence values collected:")
    for tF in sorted(convergence_dict.keys()):
        v = convergence_dict[tF]
        tag = ""
        if plateau_result.is_plateau and tF in plateau_result.window_tFinals:
            tag = "  ← plateau window"
        if np.isfinite(v):
            print(f"  tFinal = {tF:5.1f}s  →  {v:.6e}{tag}")
        else:
            print(f"  tFinal = {tF:5.1f}s  →  (invalid){tag}")

    print()
    print("Plateau analysis:")
    print(plateau_summary(plateau_result))

    print()
    if recommended is not None:
        if plateau_result.is_plateau:
            print(f"✓ CONVERGED — recommended tFinal: {recommended}s")
            print(f"  (plateau detected: metric stable around {plateau_result.plateau_mean:.4e})")
        else:
            print(f"⚠ No plateau detected within {T_MAX}s")
            print(f"  Best available tFinal (lowest metric): {recommended}s")
            print("  Consider increasing T_MAX or relaxing plateau thresholds.")
    else:
        print("⚠ Could not determine a recommended tFinal.")
        print("  All simulations produced invalid convergence values.")

    print("=" * 70)


if __name__ == '__main__':
    _log_handle     = None
    _original_stdout = sys.stdout
    _original_stderr = sys.stderr
    try:
        _log_handle, _original_stdout, _original_stderr = setup_terminal_logging(
            'auto_convergence_runner'
        )
        main()
    finally:
        sys.stdout = _original_stdout
        sys.stderr = _original_stderr
        if _log_handle is not None:
            _log_handle.close()
