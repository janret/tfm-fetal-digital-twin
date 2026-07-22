"""
run_refined_sa.py
=================
Main execution script for Refined Sensitivity Analysis.
Mirroring logic from SA/SA_complete.py:
- Iterative Morris Screening with Jaccard convergence check
- Sobol Refinement on top K parameters
- Parallel execution for all simulations

Usage:
    python run_refined_sa.py --morris_n 100 --sobol_n 128 --cores 4

Author: Biomedical Engineering Team
Date: 2026-01-26
"""

import argparse
import multiprocessing
import sys
import numpy as np
import pandas as pd
import os
import logging
import time
import json
from tqdm import tqdm
from functools import partial

from sa_engine import SensitivityAnalysisEngine
from constrained_sampling import (
    generate_constrained_morris_samples,
    generate_constrained_sobol_samples,
    apply_constraints_to_samples,
)
from constraint_manager import ParameterManager
from model_interface import worker_init_function, worker_simulate, CANONICAL_OUTPUT_KEYS

# SALib imports
from SALib.analyze import morris as ma
from SALib.analyze import sobol as sa
from SALib.sample import sobol as sobol_sample

# Configure Logging - Placeholder, will be reconfigured in main
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

def print_analysis_info(engine, analysis_type="Analysis"):
    """
    Print information about the analysis being initialized.
    
    Parameters
    ----------
    engine : SensitivityAnalysisEngine
        The SA engine instance
    analysis_type : str
        Type of analysis (e.g., "Morris", "Sobol")
    """
    logger.info("=" * 60)
    logger.info(f"{analysis_type} Analysis Initialization")
    logger.info("=" * 60)
    
    # Number of parameters
    num_params = len(engine.param_manager.get_filtered_names())
    logger.info(f"Parameters analyzed: {num_params}")
    
    # Get constraints
    rc_pairs = engine.constraint_manager.rc_pairs
    scale_groups = engine.constraint_manager.scale_together_groups
    symmetry_constraints = engine.constraint_manager.symmetry_constraints
    temporal_constraints = engine.constraint_manager.temporal_constraints
    hierarchy_constraints = engine.constraint_manager.hierarchy_constraints
    
    # Calculate total constraints
    total_constraints = (
        len(rc_pairs) +  # Each RC pair is 1 constraint (preserve tau)
        sum(len(group) - 1 for group in scale_groups) +  # N params in group = N-1 constraints
        len(symmetry_constraints) +
        len(temporal_constraints) +
        len(hierarchy_constraints)
    )
    
    logger.info(f"Total constraints applied: {total_constraints}")
    
    # Calculate DoF
    dof = num_params - total_constraints
    logger.info(f"Degrees of Freedom (DoF): {dof}")
    
    logger.info("")
    logger.info("Constraint Details:")
    logger.info(f"  - R-C coupling constraints (VESSEL): {len(rc_pairs)}")
    if rc_pairs:
        for i, pair in enumerate(rc_pairs):  # Show all
            logger.info(f"    • {pair['R_param']} ↔ {pair['C_param']} (preserve tau)")
    
    logger.info(f"  - Scale-together groups: {len(scale_groups)}")
    if scale_groups:
        for i, group in enumerate(scale_groups):  # Show all
            logger.info(f"    • Group {i+1}: {', '.join(group)}")
    
    logger.info(f"  - Symmetry constraints (L/R): {len(symmetry_constraints)}")
    if symmetry_constraints:
        for i, sym in enumerate(symmetry_constraints):  # Show all
            logger.info(f"    • {sym['param1']} = {sym['param2']} (±{sym['tolerance_percent']}%)")
    
    logger.info(f"  - Temporal constraints: {len(temporal_constraints)}")
    if temporal_constraints:
        for i, temp in enumerate(temporal_constraints):  # Show all
            logger.info(f"    • {' + '.join(temp['components'])} < {temp['limit']}")
    
    logger.info(f"  - Hierarchy constraints: {len(hierarchy_constraints)}")
    if hierarchy_constraints:
        for i, hier in enumerate(hierarchy_constraints):  # Show all
            logger.info(f"    • {hier['left']} {hier['operator']} {hier['right']}")
    
    logger.info("=" * 60)
    logger.info("")

def setup_logging(results_dir):
    """Setup logging to file and console."""
    log_file = os.path.join(results_dir, 'analysis.log')
    
    # Remove existing handlers to avoid duplicates
    root_logger = logging.getLogger()
    if root_logger.handlers:
        for handler in root_logger.handlers:
            root_logger.removeHandler(handler)
            
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(os.sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def validate_problem_dict(problem, selected_indices):
    """
    FIX #17: Explicit validation of problem_dict before SA execution.
    
    Checks:
    - All selected_indices are within bounds [0, num_vars)
    - problem['bounds'] has exactly num_vars rows
    - problem['names'] has exactly num_vars entries
    - Each selected index maps to valid parameter
    
    Parameters
    ----------
    problem : dict
        Problem dictionary with 'num_vars', 'names', 'bounds'
    selected_indices : list or np.ndarray
        Indices of selected parameters
    
    Raises
    ------
    ValueError
        If any validation check fails
    """
    logger.info("FIX #17: Validating problem_dict and selected indices...")
    
    # CHECK 1: num_vars consistency
    num_vars = problem.get('num_vars', 0)
    if num_vars <= 0:
        raise ValueError(f"problem['num_vars'] invalid: {num_vars} (expected > 0)")
    
    # CHECK 2: bounds array size
    bounds = problem.get('bounds', [])
    if len(bounds) != num_vars:
        raise ValueError(
            f"Inconsistent problem['bounds']: {len(bounds)} rows, but num_vars={num_vars}. "
            f"Expected bounds to have exactly num_vars rows."
        )
    
    # CHECK 3: names array size
    names = problem.get('names', [])
    if len(names) != num_vars:
        raise ValueError(
            f"Inconsistent problem['names']: {len(names)} entries, but num_vars={num_vars}. "
            f"Expected names to have exactly num_vars entries."
        )
    
    # CHECK 4: selected indices validity
    selected_indices = np.asarray(selected_indices)
    if len(selected_indices) == 0:
        raise ValueError("No parameters selected for analysis (selected_indices is empty)")
    
    invalid_indices = selected_indices[(selected_indices < 0) | (selected_indices >= num_vars)]
    if len(invalid_indices) > 0:
        raise ValueError(
            f"Invalid indices in selected_indices: {invalid_indices}. "
            f"Expected all indices to be in [0, {num_vars-1}]. "
            f"This may indicate Morris analysis failed to identify important parameters."
        )
    
    # CHECK 5: Bounds format (each should be [lower, upper] with lower < upper)
    for i, (lower, upper) in enumerate(bounds):
        if lower >= upper:
            raise ValueError(
                f"Invalid bounds for parameter {i} ('{names[i]}'): "
                f"[{lower}, {upper}]. Expected lower < upper."
            )
    
    # SUCCESS: All checks passed
    logger.info(
        f"✅ Validation passed: {num_vars} total params, "
        f"{len(selected_indices)} selected for Sobol analysis"
    )

# =============================================================================
# PARALLEL EXECUTION HELPER
# =============================================================================

def calculate_failure_stats(outputs):
    """
    Calculate failure statistics for simulation outputs.
    
    Parameters
    ----------
    outputs : Dict[str, np.ndarray]
        Dictionary of outputs from simulations
        
    Returns
    -------
    Dict
        Dictionary with failure statistics
    """
    stats = {
        'total_sims': 0,
        'failed_sims': 0,
        'failure_rate': 0.0,
        'output_failures': {}
    }
    
    if not outputs:
        return stats
    
    # Get total number of simulations from first output
    first_key = list(outputs.keys())[0]
    stats['total_sims'] = len(outputs[first_key])
    
    # Calculate failures per output and overall
    all_failed = np.zeros(stats['total_sims'], dtype=bool)
    
    for output_name, values in outputs.items():
        failed_mask = np.isnan(values)
        n_failed = np.sum(failed_mask)
        stats['output_failures'][output_name] = {
            'count': int(n_failed),
            'rate': float(n_failed / len(values)) if len(values) > 0 else 0.0
        }
        all_failed |= failed_mask
    
    stats['failed_sims'] = int(np.sum(all_failed))
    stats['failure_rate'] = float(stats['failed_sims'] / stats['total_sims']) if stats['total_sims'] > 0 else 0.0
    
    return stats

def run_parallel_simulations(X, param_names, nominal_dict, model_interface, cores=None, desc="Simulating"):
    """
    Run simulations in parallel using multiprocessing.
    
    Parameters
    ----------
    X : np.ndarray
        (N_samples, n_params) matrix of parameter multipliers
    param_names : list
        List of parameter names
    nominal_dict : dict
        Dictionary of nominal parameter values
    model_interface : ModelInterface
        An instance of the model interface
    cores : int
        Number of cores to use
    desc : str
        Description for tqdm progress bar
        
    Returns
    -------
    Tuple[Dict[str, np.ndarray], Dict]
        Tuple containing:
        - outputs: Dictionary of outputs {output_name: (N_samples,)}
        - failure_stats: Dictionary with failure statistics including
          'total_sims', 'failed_sims', 'failure_rate', and 'output_failures'
    """
    if cores is None:
        cores = multiprocessing.cpu_count()
    
    logger.info(f"Starting parallel pool with {cores} workers for {len(X)} simulations")
    
    # Convert Multipliers -> Absolute using the provided nominal values
    nominal_vec = np.array([nominal_dict[p] for p in param_names])
    X_abs = X * nominal_vec
    
    # Prepare args for map
    map_args = [(param_names, row) for row in X_abs]
    
    # Lib paths for worker
    lib_path = model_interface.lib_path
    model_path = model_interface.model_path
    include_dir = model_interface.include_dir
    lib_dir = model_interface.lib_dir
    
    init_func = partial(worker_init_function, model_path, lib_path, include_dir, lib_dir)
    
    results_list = []
    
    with multiprocessing.Pool(processes=cores, initializer=init_func) as pool:
        for res in tqdm(pool.imap(worker_simulate, map_args), total=len(X), desc=desc):
            results_list.append(res)
            
    # Aggregate results
    outputs = {}
    if not results_list:
        return {}, {'total_sims': 0, 'failed_sims': 0, 'failure_rate': 0.0, 'output_failures': {}}
        
    # Get keys from first valid result
    valid_res = next((r for r in results_list if r and not np.all(np.isnan(list(r.values())))), None)
    if not valid_res:
         logger.warning("All simulations failed or returned NaN")
         param_keys = CANONICAL_OUTPUT_KEYS
    else:
         param_keys = list(valid_res.keys())
         
    for key in param_keys:
        col_data = []
        for res in results_list:
            if res and key in res:
                col_data.append(res[key])
            else:
                col_data.append(np.nan)
        outputs[key] = np.array(col_data)
    
    # Calculate failure statistics
    failure_stats = calculate_failure_stats(outputs)
    
    return outputs, failure_stats

# =============================================================================
# MORRIS TRAJECTORY FILTERING
# =============================================================================

def filter_complete_trajectories(X_data, Y_data, num_vars):
    """Filter Morris trajectories, falling back to NaN imputation when needed.

    First attempts strict filtering (trajectories with no failed simulations).
    If fewer than 2 complete trajectories remain, NaN values are imputed with
    the output mean so that all trajectories can be used for analysis. This is
    consistent with how the Sobol phase handles simulation failures.

    Parameters
    ----------
    X_data : np.ndarray
        (N_samples, num_vars) parameter matrix from Morris sampling.
    Y_data : np.ndarray
        (N_samples,) model output vector; NaN indicates a failed simulation.
    num_vars : int
        Number of parameters (each trajectory has num_vars + 1 samples).

    Returns
    -------
    X_filtered : np.ndarray
    Y_filtered : np.ndarray
    n_valid : int
        Number of retained trajectories (after imputation if triggered).
    """
    trajectory_size = num_vars + 1
    num_trajectories = len(X_data) // trajectory_size

    X_reshaped = X_data[:num_trajectories * trajectory_size].reshape(
        num_trajectories, trajectory_size, num_vars)
    Y_reshaped = Y_data[:num_trajectories * trajectory_size].reshape(
        num_trajectories, trajectory_size)

    # Valid trajectories are those where NO simulation failed
    valid_mask = ~np.any(np.isnan(Y_reshaped), axis=1)
    n_valid = int(np.sum(valid_mask))

    # Fallback: if fewer than 2 complete trajectories survive strict filtering,
    # impute NaN values with the mean so all trajectories can be used.
    if n_valid < 2:
        n_valid_before = n_valid
        nan_mask = np.isnan(Y_reshaped)
        if nan_mask.any() and not nan_mask.all():
            Y_reshaped = Y_reshaped.copy()
            Y_reshaped[nan_mask] = np.nanmean(Y_reshaped)
            valid_mask = ~np.any(np.isnan(Y_reshaped), axis=1)
            n_valid = int(np.sum(valid_mask))
            logger.warning(
                f"filter_complete_trajectories: only {n_valid_before} NaN-free trajectories "
                f"before imputation. Imputed NaN values with mean; using all {n_valid} trajectories."
            )

    X_filtered = X_reshaped[valid_mask].reshape(-1, num_vars)
    Y_filtered = Y_reshaped[valid_mask].reshape(-1)
    return X_filtered, Y_filtered, n_valid


# =============================================================================
# MAIN WORKFLOW
# =============================================================================

def main():
    global logger
    parser = argparse.ArgumentParser(description="Refined Sensitivity Analysis Execution")
    parser.add_argument("-q", "--quick", action="store_true", help="Run in quick mode for debugging.")
    parser.add_argument("--morris_n", type=int, default=50, help="Initial/max Morris trajectories (N) for iterative convergence. Default: 50")
    parser.add_argument("--convergence_step", type=int, default=50, help="Step size for Morris convergence (trajectories added per iteration). Default: 50")
    parser.add_argument("--sobol_n", type=int, default=1024, help="Sobol samples (N). Default: 1024")
    parser.add_argument("--cores", type=int, default=None, help="CPU cores (Default: All available)")
    parser.add_argument("--output", type=str, default="results_morris_then_sobol", help="Output directory")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--skip_morris", action="store_true", help="Skip Morris phase and run Sobol directly on ALL parameters")
    args = parser.parse_args()

    all_saves_successful = True
    
    # Configure settings based on mode
    if args.quick:
        logger.info("RUNNING IN QUICK MODE (DEBUGGING)")
        args.morris_n = 16
        args.convergence_step = 4
        args.sobol_n = 8
        MAX_PARAMS_QUICK = 15
    else:
        logger.info("RUNNING IN FULL ANALYSIS MODE")
        MAX_PARAMS_QUICK = None
    
    os.makedirs(args.output, exist_ok=True)
    
    # Setup logging to file
    logger = setup_logging(args.output)
    
    # FIX #12: Remove duplicate header (was lines 73-77 copied)
    logger.info("="*60)
    logger.info("REFINED SENSITIVITY ANALYSIS FRAMEWORK")
    logger.info("="*60)
    logger.info(f"Configuration: Morris N={args.morris_n}, Step={args.convergence_step}, Sobol N={args.sobol_n}")
    if args.seed is not None:
        logger.info(f"Reproducibility: Random Seed set to {args.seed}")
        np.random.seed(args.seed)

    
    # 1. Initialize Engine
    logger.info("Step 1: Initializing SA Engine & Loading Parameters...")

    # Fetch nominal values before initializing the engine
    from model_interface import ModelInterface
    
    # Temporarily create a parameter manager to get the list of params
    # Import centralized configuration
    try:
        from config import CONFIG
    except ImportError:
        CONFIG = None

    param_manager = ParameterManager()
    param_names_for_nominals = param_manager.get_filtered_names()

    logger.info("Fetching nominal parameter values from model...")
    # Initialize with centralized configuration if available
    if CONFIG:
        model_interface = ModelInterface(
            model_path=CONFIG['model_path'],
            lib_path=CONFIG['lib_path'],
            include_dir=CONFIG['sundials_include'],
            lib_dir=CONFIG['sundials_lib']
        )
    else:
        model_interface = ModelInterface()
    nominal_values = model_interface.get_nominal_values(param_names_for_nominals)
    
    # Now, initialize the engine with the fetched nominal values
    engine = SensitivityAnalysisEngine(
        nominal_values=nominal_values, output_dir=args.output
    )
    engine.problem = engine.param_manager.get_problem_dict()
    
    # Limit parameters if in quick mode
    if args.quick and not args.skip_morris:
        logger.info(f"Quick mode: Limiting to first {MAX_PARAMS_QUICK} parameters.")
        full_names = engine.problem['names']
        full_bounds = engine.problem['bounds']
        
        # Update problem
        engine.problem['names'] = full_names[:MAX_PARAMS_QUICK]
        engine.problem['bounds'] = full_bounds[:MAX_PARAMS_QUICK]
        engine.problem['num_vars'] = len(engine.problem['names'])
        
        # NOTE: This is safe because `apply_constraints_to_samples` inside
        # `constrained_sampling` handles cases where a parameter is not found.
    
    param_names = engine.problem['names']
    logger.info(f"Target Parameters: {len(param_names)}")
    
    if args.skip_morris:
        logger.info("\n" + "="*30)
        logger.info("SKIPPING PHASE 1: Morris Screening")
        logger.info("="*30)
        logger.info("Running Sobol analysis directly on ALL parameters.")
        
        # Always use all parameters when skipping Morris
        important_indices = list(range(engine.problem['num_vars']))
        last_selected_set = set(important_indices)
    else:
        # =============================================================================
        # PHASE 1: ITERATIVE MORRIS SCREENING
        # =============================================================================
        logger.info("\n" + "="*30)
        logger.info("PHASE 1: Iterative Morris Screening")
        logger.info("="*30)
        
        # Print analysis initialization info
        print_analysis_info(engine, "Morris")

        # Save complete constraint log for Morris phase
        try:
            _cpath = os.path.join(args.output, 'constraint_log_morris.csv')
            engine.constraint_manager.get_constraint_summary().to_csv(_cpath, index=False)
            logger.info(f"Constraint log (Morris) saved → {_cpath}")
        except Exception as _e:
            logger.warning(f"Could not save Morris constraint log: {_e}")

        N = 0
        MAX_N = args.morris_n
        STEP = args.convergence_step
        converged = False
        
        all_X_morris = np.empty((0, engine.problem['num_vars']))
        all_Y_morris_dict = {}
        
        last_selected_set = set()
        convergence_history = []
        
        while N < MAX_N and not converged:
            iter_num = (N // STEP) + 1
            N += STEP
            logger.info(f"--- Iteration {iter_num}: Running +{STEP} trajectories (Total N={N}) ---")
            
            X_batch = generate_constrained_morris_samples(
                engine.problem,
                engine.constraint_manager,
                N=STEP,
                num_levels=4,
                seed=args.seed
            )
            
            Y_batch_dict, failure_stats = run_parallel_simulations(
                X_batch, param_names, nominal_values, model_interface, args.cores, desc=f"Morris Batch {iter_num}"
            )
            
            # Report failure statistics
            logger.info(f"Morris Batch {iter_num} - Simulations: {failure_stats['total_sims']}, "
                       f"Failed: {failure_stats['failed_sims']} ({failure_stats['failure_rate']:.1%})")
            for output_name, stats in failure_stats['output_failures'].items():
                if stats['rate'] > 0:
                    logger.info(f"  {output_name}: {stats['count']} failures ({stats['rate']:.1%})")
            
            all_X_morris = np.vstack([all_X_morris, X_batch])
            
            for key, y_vals in Y_batch_dict.items():
                if key not in all_Y_morris_dict:
                    all_Y_morris_dict[key] = np.array([])
                all_Y_morris_dict[key] = np.concatenate([all_Y_morris_dict[key], y_vals])
                
            current_selected_indices = set()
            
            for output_name, Y in all_Y_morris_dict.items():
                try:
                    X_f, Y_f, n_valid = filter_complete_trajectories(all_X_morris, Y, engine.problem['num_vars'])
                    if n_valid < 2:
                        continue
                        
                    Si = ma.analyze(
                        engine.problem,
                        X_f,
                        Y_f,
                        conf_level=0.95
                    )
                    # Match SA/SA_complete.py: mean(mu_star) scaled by number of parameters
                    mu_star_threshold = np.mean(Si['mu_star']) / len(Si['mu_star'])
                    selected = np.where(Si['mu_star'] > mu_star_threshold)[0]
                    current_selected_indices.update(selected)
                except Exception as e:
                    logger.debug(f"Analysis iteration failed for {output_name}: {e}")
                    pass
                    
            jaccard = 0.0
            if last_selected_set:
                intersection = len(current_selected_indices.intersection(last_selected_set))
                union = len(current_selected_indices.union(last_selected_set))
                jaccard = intersection / union if union > 0 else 1.0
                
                logger.info(f"Jaccard Index: {jaccard:.3f} (Selected Params: {len(current_selected_indices)})")
                
                if jaccard > 0.95:
                    converged = True
                    logger.info("✅ Convergence criteria met!")
                    
            last_selected_set = current_selected_indices
            convergence_history.append({'N': N, 'Jaccard': jaccard, 'Selected': len(current_selected_indices)})
            
        # Save Morris Results
        logger.info("Saving Morris Results...")
        try:
            path = f"{args.output}/X_morris_final.npy"
            np.save(path, all_X_morris)
        except Exception as e:
            logger.error(f"Failed to save Morris X: {e}")

        try:
            path = f"{args.output}/Y_morris_final.csv"
            pd.DataFrame(all_Y_morris_dict).to_csv(path, index=False)
        except Exception as e:
            logger.error(f"Failed to save Morris Y: {e}")

        important_indices = sorted(list(last_selected_set)) if last_selected_set else []
        
        for output_name, Y in all_Y_morris_dict.items():
            X_f, Y_f, n_valid = filter_complete_trajectories(all_X_morris, Y, engine.problem['num_vars'])
            if n_valid < 2: continue
            
            Si = ma.analyze(engine.problem, X_f, Y_f, conf_level=0.95)
            res_df = pd.DataFrame({
                'Parameter': engine.problem['names'],
                'mu_star': Si['mu_star'],
                'sigma': Si['sigma']
            }).sort_values('mu_star', ascending=False)
            
            res_df.to_csv(f"{args.output}/morris_stats_{output_name}.csv", index=False)
            
            hier = engine.hierarchical_analysis.compute_hierarchical_sensitivity(Si)
            output_dir = f"{args.output}/hier_{output_name}"
            os.makedirs(output_dir, exist_ok=True)
            engine.hierarchical_analysis.save_hierarchical_results(hier, output_dir)

        # Save Indices
        indices_out_path = os.path.join(args.output, 'important_indices.json')
        with open(indices_out_path, 'w') as f:
            json.dump([int(i) for i in important_indices], f)
        logger.info(f"Saved important indices to {indices_out_path}")

    # =============================================================================
    # PHASE 2: SOBOL REFINEMENT
    # =============================================================================
    logger.info("\n" + "="*30)
    logger.info("PHASE 2: Sobol Refinement on Top Parameters")
    logger.info("="*30)
    
    sobol_names = [engine.problem['names'][i] for i in important_indices]
    sobol_bounds = [engine.problem['bounds'][i] for i in important_indices]
    
    logger.info(f"Running Sobol on {len(sobol_names)} parameters")
    logger.info(f"Sample N={args.sobol_n}")
    
    problem_sobol = {'num_vars': len(sobol_names), 'names': sobol_names, 'bounds': sobol_bounds}
    
    # Print Sobol analysis info (use same engine, constraints still apply)
    logger.info("")
    logger.info("=" * 60)
    logger.info("Sobol Analysis Initialization")
    logger.info("=" * 60)
    logger.info(f"Parameters analyzed: {len(sobol_names)} (filtered from Morris)")
    
    # Get constraints that apply to selected parameters
    rc_pairs = engine.constraint_manager.rc_pairs
    scale_groups = engine.constraint_manager.scale_together_groups
    symmetry_constraints = engine.constraint_manager.symmetry_constraints
    temporal_constraints = engine.constraint_manager.temporal_constraints
    hierarchy_constraints = engine.constraint_manager.hierarchy_constraints
    
    # Filter constraints to only those affecting selected parameters
    selected_set = set(sobol_names)
    applicable_rc = [p for p in rc_pairs if p['R_param'] in selected_set or p['C_param'] in selected_set]
    applicable_scale = [g for g in scale_groups if any(p in selected_set for p in g)]
    applicable_symmetry = [s for s in symmetry_constraints if s['param1'] in selected_set or s['param2'] in selected_set]
    applicable_temporal = [t for t in temporal_constraints if any(c in selected_set for c in t['components'])]
    applicable_hierarchy = [h for h in hierarchy_constraints if h['left'] in selected_set or h['right'] in selected_set]
    
    # Calculate scale group constraints (N params in group = N-1 constraints)
    scale_constraints = 0
    for group in applicable_scale:
        group_selected = [p for p in group if p in selected_set]
        if len(group_selected) > 1:
            scale_constraints += len(group_selected) - 1
    
    total_constraints = (
        len(applicable_rc) +
        scale_constraints +
        len(applicable_symmetry) +
        len(applicable_temporal) +
        len(applicable_hierarchy)
    )
    
    dof = len(sobol_names) - total_constraints
    logger.info(f"Total constraints applied: {total_constraints}")
    logger.info(f"Degrees of Freedom (DoF): {dof}")
    logger.info("=" * 60)
    logger.info("")

    # Save constraint log filtered to parameters active in this Sobol phase
    try:
        _cpath = os.path.join(args.output, 'constraint_log_sobol.csv')
        engine.constraint_manager.get_constraint_summary(
            selected_params=selected_set
        ).to_csv(_cpath, index=False)
        logger.info(f"Constraint log (Sobol) saved → {_cpath}")
    except Exception as _e:
        logger.warning(f"Could not save Sobol constraint log: {_e}")
    
    # FIX #17: EXPLICIT VALIDATION before proceeding to Sobol
    try:
        validate_problem_dict(problem_sobol, list(range(len(sobol_names))))
    except ValueError as e:
        logger.error(f"FIX #17: Problem dict validation failed: {e}")
        logger.error("Cannot proceed with Sobol analysis. Aborting.")
        sys.exit(1)
    
    # 🔴 CRITICAL FIX #4: Reset np.random.seed BEFORE Sobol sample generation
    # This ensures reproducibility and independence from Morris path
    if args.seed is not None:
        logger.info(f"Resetting seed to {args.seed} for Sobol sampling (reproducibility)")
        np.random.seed(args.seed)
    else:
        logger.info("No seed set: Sobol will use random state from Morris phase")

    X_sobol_subset = sobol_sample.sample(problem_sobol, args.sobol_n, calc_second_order=True)
    
    N_sobol = X_sobol_subset.shape[0]
    X_sobol_full = np.ones((N_sobol, engine.problem['num_vars']))
    
    for subset_idx, full_idx in enumerate(important_indices):
        X_sobol_full[:, full_idx] = X_sobol_subset[:, subset_idx]
        
    X_sobol_constrained = apply_constraints_to_samples(
        X_sobol_full,
        engine.problem['names'],
        engine.constraint_manager
    )
    
    logger.info(f"Running {N_sobol} Sobol Simulations...")
    Y_sobol_dict, failure_stats = run_parallel_simulations(
        X_sobol_constrained, param_names, nominal_values, model_interface, args.cores, desc="Sobol Sims"
    )
    
    # Report failure statistics
    logger.info(f"Sobol Analysis - Simulations: {failure_stats['total_sims']}, "
               f"Failed: {failure_stats['failed_sims']} ({failure_stats['failure_rate']:.1%})")
    for output_name, stats in failure_stats['output_failures'].items():
        if stats['rate'] > 0:
            logger.info(f"  {output_name}: {stats['count']} failures ({stats['rate']:.1%})")
    
    try:
        path = f"{args.output}/X_sobol.npy"
        np.save(path, X_sobol_constrained)
        if not os.path.exists(path): raise IOError("File not created.")
    except Exception as e:
        logger.error(f"Failed to save {os.path.basename(path)}: {e}")
        all_saves_successful = False

    try:
        path = f"{args.output}/Y_sobol.csv"
        pd.DataFrame(Y_sobol_dict).to_csv(path, index=False)
        if not os.path.exists(path): raise IOError("File not created.")
    except Exception as e:
        logger.error(f"Failed to save {os.path.basename(path)}: {e}")
        all_saves_successful = False
    
    for output_name, Y in Y_sobol_dict.items():
        Y_arr = np.array(Y)
        failure_rate = np.sum(np.isnan(Y_arr)) / len(Y_arr)
        
        if failure_rate > 0.2:
            logger.error(f"Sobol analysis for '{output_name}' aborted. Failure rate {failure_rate:.2%} exceeded threshold.")
            debug_dir = os.path.join(args.output, "debug_data")
            os.makedirs(debug_dir, exist_ok=True)
            
            try:
                path = os.path.join(debug_dir, f"sobol_failed_inputs_{output_name}.npy")
                np.save(path, X_sobol_constrained)
                if not os.path.exists(path): raise IOError("File not created.")
            except Exception as e:
                logger.error(f"Failed to save debug file {os.path.basename(path)}: {e}")
                all_saves_successful = False

            try:
                path = os.path.join(debug_dir, f"sobol_failed_outputs_{output_name}.csv")
                debug_df = pd.DataFrame(Y_sobol_dict)
                debug_df[f'failed_{output_name}'] = np.isnan(Y_arr)
                debug_df.to_csv(path, index=False)
                if not os.path.exists(path): raise IOError("File not created.")
            except Exception as e:
                logger.error(f"Failed to save debug file {os.path.basename(path)}: {e}")
                all_saves_successful = False
            continue
            
        if np.isnan(Y_arr).any():
             nan_mask = np.isnan(Y_arr)
             Y_arr[nan_mask] = np.nanmean(Y_arr)
             
        try:
            Si_sobol = sa.analyze(problem_sobol, Y_arr, calc_second_order=True, print_to_console=False)
            total_Si, first_Si, second_Si = Si_sobol.to_df()
            df = pd.concat([first_Si, total_Si], axis=1)
            df = df.loc[:, ~df.columns.duplicated()].sort_values(by='ST', ascending=False)
            
            try:
                path = f"{args.output}/sobol_stats_{output_name}.csv"
                df.to_csv(path)
                if not os.path.exists(path): raise IOError("File not created.")
            except Exception as e:
                logger.error(f"Failed to save {os.path.basename(path)}: {e}")
                all_saves_successful = False

        except Exception as e:
            logger.error(f"Sobol analysis error for {output_name}: {e}")
            continue

        # 🔴 CRITICAL FIX #2: Hierarchical Aggregation for Sobol with validation
        try:
            logger.info(f"Running Hierarchical Aggregation for Sobol output: {output_name}")
            sobol_hier = engine.hierarchical_analysis.compute_sobol_hierarchical_sensitivity(df)
            
            # Validate hierarchical result structure before saving
            if sobol_hier is None:
                logger.warning(f"Hierarchical aggregation returned None for {output_name}. Skipping.")
                continue
            
            if not isinstance(sobol_hier, dict) or len(sobol_hier) == 0:
                logger.warning(f"Hierarchical aggregation returned empty/invalid structure for {output_name}. Skipping.")
                continue
            
            # Use subdirectory to avoid name collisions
            output_dir_sobol_hier = os.path.join(args.output, f"sobol_hier_{output_name}")
            os.makedirs(output_dir_sobol_hier, exist_ok=True)
            
            engine.hierarchical_analysis.save_hierarchical_results(sobol_hier, output_dir_sobol_hier)
            
            # Verify files were created
            expected_files = [f"{output_dir_sobol_hier}/level{i+1}_{name}.csv" for i, name in enumerate(['parameters', 'subgroups', 'groups', 'system'])]
            missing_files = [f for f in expected_files if not os.path.exists(f)]
            if missing_files:
                logger.warning(f"Some hierarchical Sobol result files missing for {output_name}: {missing_files}")
            
        except Exception as e:
            logger.error(f"Hierarchical Sobol aggregation failed for {output_name}: {e}")
            
    if not all_saves_successful:
        logger.critical("FATAL: One or more output files could not be saved. Check permissions and paths.")
        sys.exit(1)

    logger.info("="*60)
    logger.info(f"✅ Refined Analysis Complete. All results successfully saved to {args.output}/")
    logger.info("="*60)

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()