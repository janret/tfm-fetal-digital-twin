#!/usr/bin/env python3
"""
Convergence Checker for tFinal Selection
=========================================

This script implements a visual way to determine which tFinal value to select
to conclude that the model has reached stability.

The approach:
1. Run the model for different tFinal values
2. Use checkConvergence(tCycle) to compare the state at the end vs one cardiac cycle before (T=0.43s)
3. The checkConvergence function returns the norm of the difference between states
4. Plot the convergence metric to visualize when it approaches zero
5. A convergence value close to 0 indicates the model has stabilized

How it works:
- The checkConvergence(tCycle) method in ModelSolver computes:
  norm(states[-1] - states[N]) where N is the index tCycle seconds before the end
- This measures how much the state has changed in one cardiac cycle
- When this value is small (0.01), the model has reached a stable periodic solution
- The plot shows both linear and log-scale views to identify the convergence point

Usage:
    python convergence_checker.py
    
    The script will:
    - Test tFinal values from 5 to 50 seconds (step 5)
    - Generate a convergence plot showing how the metric changes
    - Recommend a tFinal value where convergence is achieved
"""

import sys
import os
import datetime as dt
import numpy as np
import matplotlib.pyplot as plt

# Configuration constants
CARDIAC_CYCLE_TIME = 0.43  # seconds
CONVERGENCE_THRESHOLD = 0.01  # threshold for determining convergence

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.append(WORKSPACE_ROOT)


class TeeStream:
    """Mirror writes to multiple stream-like objects."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_terminal_logging(script_name):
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

try:
    import libcellmlSolver
    from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper
    from libcellmlSolver import model as model_module
except Exception as e:
    print('Error importing libcellmlSolver:', e)
    raise


def compute_convergence_metrics(model_path, sundials_include_path, sundials_lib_path, 
                                tFinals, t_cycle=0.43):
    """
    Run the model for different tFinal values and compute convergence metrics.
    
    Args:
        model_path: Path to the CellML model
        sundials_include_path: Path to SUNDIALS include directory
        sundials_lib_path: Path to SUNDIALS lib directory
        tFinals: List of tFinal values to test
        t_cycle: Cardiac cycle time in seconds (default: 0.43)
    
    Returns:
        dict: {tFinal: convergence_value}
    """
    wrapper = LibcellMLWrapper.createFromCellML(
        model_path,
        sundials_include_path=sundials_include_path,
        sundials_lib_path=sundials_lib_path
    )
    m = model_module.ModelSolver(wrapper=wrapper)
    
    convergence_values = {}
    
    for tFinal in tFinals:
        try:
            # Reset model to initial state
            m.resetStatesAndConstants()
            
            print(f'Running simulation for tFinal = {tFinal}s...')
            m.solve(tFinal=tFinal)
            
            # Check convergence: compare final state with state one cycle ago
            conv_value = m.checkConvergence(t_cycle)
            convergence_values[tFinal] = conv_value
            
            print(f'  tFinal = {tFinal}s: convergence = {conv_value:.6e}')
            
        except Exception as e:
            print(f'Error for tFinal = {tFinal}s: {e}')
            convergence_values[tFinal] = np.nan
    
    return convergence_values


def plot_convergence(convergence_values, output_path, threshold=None):
    """
    Create a plot showing convergence metric vs tFinal.
    
    Args:
        convergence_values: dict of {tFinal: convergence_value}
        output_path: Path to save the plot
        threshold: Optional convergence threshold to mark on the plot
    """
    tFinals = np.array(sorted(convergence_values.keys()), dtype=float)
    conv_vals = np.array([convergence_values[t] for t in tFinals], dtype=float)

    finite_mask = np.isfinite(conv_vals)
    positive_mask = finite_mask & (conv_vals > 0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Linear plot: include finite values and mark invalid points explicitly.
    ax_linear = axes[0]
    if finite_mask.any():
        ax_linear.plot(
            tFinals[finite_mask], conv_vals[finite_mask], 'o-',
            linewidth=2, markersize=8, label='Convergence metric'
        )
    if (~finite_mask).any():
        ax_linear.plot(
            tFinals[~finite_mask], np.zeros((~finite_mask).sum()), 'x',
            color='tab:red', markersize=8, label='Invalid convergence value'
        )

    ax_linear.set_xlabel('tFinal (seconds)', fontsize=12)
    ax_linear.set_ylabel('Convergence Metric (norm of state difference)', fontsize=12)
    ax_linear.set_title('Model Convergence vs Simulation Time', fontsize=14, fontweight='bold')
    ax_linear.grid(True, alpha=0.3)

    if threshold is not None:
        ax_linear.axhline(
            y=threshold, color='r', linestyle='--', linewidth=2,
            label=f'Threshold = {threshold:.2e}'
        )

    ax_linear.legend()

    # Log plot: only positive finite values can be shown in log scale.
    ax_log = axes[1]
    if positive_mask.any():
        ax_log.semilogy(
            tFinals[positive_mask], conv_vals[positive_mask], 'o-',
            linewidth=2, markersize=8, label='Convergence metric (log scale)'
        )
    else:
        ax_log.text(
            0.5, 0.5,
            'No positive finite values\nfor log-scale plotting',
            ha='center', va='center', transform=ax_log.transAxes, fontsize=11
        )

    ax_log.set_xlabel('tFinal (seconds)', fontsize=12)
    ax_log.set_ylabel('Convergence Metric (log scale)', fontsize=12)
    ax_log.set_title('Model Convergence (Log Scale)', fontsize=14, fontweight='bold')
    ax_log.grid(True, alpha=0.3, which='both')

    if threshold is not None and threshold > 0:
        ax_log.axhline(
            y=threshold, color='r', linestyle='--', linewidth=2,
            label=f'Threshold = {threshold:.2e}'
        )

    ax_log.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f'\nConvergence plot saved to: {output_path}')
    plt.close(fig)


def find_convergence_threshold(convergence_values, threshold=CONVERGENCE_THRESHOLD):
    """
    Find the minimum tFinal where convergence is below the threshold.
    
    Args:
        convergence_values: dict of {tFinal: convergence_value}
        threshold: Convergence threshold value
    
    Returns:
        tFinal value where model is considered converged, or None
    """
    sorted_items = sorted(convergence_values.items())
    
    for tFinal, conv_val in sorted_items:
        if not np.isnan(conv_val) and conv_val < threshold:
            return tFinal
    
    return None


def main():
    """Main execution function."""
    # Setup paths
    model_path = os.path.join(WORKSPACE_ROOT, 'model_fetal_36', 'Main.cellml')
    sundials_include_path = os.path.join(WORKSPACE_ROOT, 'include')
    sundials_lib_path = os.path.join(WORKSPACE_ROOT, 'lib')
    
    # Define tFinal values to test (from 5 to 50 seconds with step 5)
    tFinals = list(range(5, 51, 5))
    
    print("=" * 70)
    print("Model Convergence Checker")
    print("=" * 70)
    print(f"Testing tFinal values: {tFinals}")
    print(f"Cardiac cycle time: {CARDIAC_CYCLE_TIME}s")
    print(f"Convergence threshold: {CONVERGENCE_THRESHOLD:.2e}")
    print("=" * 70)
    print()
    
    # Compute convergence metrics
    convergence_values = compute_convergence_metrics(
        model_path, sundials_include_path, sundials_lib_path, 
        tFinals, CARDIAC_CYCLE_TIME
    )
    
    # Create output directory
    output_dir = os.path.join(SCRIPT_DIR, 'plots')
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate convergence plot
    output_path = os.path.join(output_dir, 'convergence_analysis.png')
    plot_convergence(convergence_values, output_path, threshold=CONVERGENCE_THRESHOLD)
    
    # Find recommended tFinal
    recommended_tFinal = find_convergence_threshold(convergence_values, CONVERGENCE_THRESHOLD)
    
    print()
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print("\nConvergence values:")
    for tFinal in sorted(convergence_values.keys()):
        conv_val = convergence_values[tFinal]
        status = "✓ CONVERGED" if np.isfinite(conv_val) and conv_val < CONVERGENCE_THRESHOLD else "  "
        print(f"  tFinal = {tFinal:2d}s: {conv_val:.6e} {status}")
    
    print()
    if recommended_tFinal is not None:
        print(f"✓ Recommended tFinal: {recommended_tFinal}s")
        print(f"  (first value where convergence < {CONVERGENCE_THRESHOLD:.2e})")
    else:
        print(f"⚠ No tFinal achieved convergence below {CONVERGENCE_THRESHOLD:.2e}")
        print(f"  Consider testing larger tFinal values or adjusting the threshold")
    
    print("=" * 70)


if __name__ == '__main__':
    _log_handle = None
    _original_stdout = sys.stdout
    _original_stderr = sys.stderr
    try:
        _log_handle, _original_stdout, _original_stderr = setup_terminal_logging('convergence_checker')
        main()
    finally:
        sys.stdout = _original_stdout
        sys.stderr = _original_stderr
        if _log_handle is not None:
            _log_handle.close()
