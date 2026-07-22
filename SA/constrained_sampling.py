"""
constrained_sampling.py
=======================
Module 2: Constrained Morris/Sobol Sampling with R-C Constraints
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Callable
import logging
from SALib.sample import morris as ms
from SALib.sample import sobol as sobol_sample

logger = logging.getLogger(__name__)


# =============================================================================
# 1. MORRIS SAMPLING
# =============================================================================

def generate_constrained_morris_samples(
    problem: Dict,
    constraint_manager,
    N: int = 100,
    num_levels: int = 4,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate Morris One-At-A-Time samples with R-C constraints.
    
    Parameters
    ----------
    problem : Dict
        SALib problem definition
    constraint_manager : ConstraintManager
        Constraint manager instance
    N : int
        Number of Morris trajectories
    num_levels : int
        Grid levels
    seed : Optional[int]
        Random seed
    
    Returns
    -------
    np.ndarray
        Constrained sample matrix
    """
    np.random.seed(seed)
    X = ms.sample(problem, N=N, num_levels=num_levels)
    logger.info(f"Generated {len(X)} base Morris samples")
    
    X_constrained = apply_constraints_to_samples(
        X, problem['names'], constraint_manager
    )
    
    logger.info(f"Applied constraints to {len(X_constrained)} samples")
    return X_constrained


# =============================================================================
# 2. SAMPLE CONSTRAINT APPLICATION
# =============================================================================

def apply_constraints_to_samples(
    X: np.ndarray,
    param_names: list,
    constraint_manager
) -> np.ndarray:
    """
    Post-process samples to enforce all physiological constraints.
    
    Applies constraints in order:
        1. R-C coupling (for vessels: preserve τ)
        2. Scale-together groups
        3. Symmetry constraints (L/R pairs)
        4. Temporal constraints (sum < T)
        5. Hierarchy constraints (A < B)
        6. Sum equality constraints (A = B + C)
        7. Approximation constraints (A ≈ B)
    """
    X_constrained = X.copy()
    
    # 1. Apply R-C coupling constraints
    for pair in constraint_manager.rc_pairs:
        try:
            r_idx = param_names.index(pair['R_param'])
            c_idx = param_names.index(pair['C_param'])
            
            for sample_idx in range(len(X_constrained)):
                r_multiplier = X_constrained[sample_idx, r_idx]
                delta_r = r_multiplier - 1.0

                r_new_abs, c_new_abs = constraint_manager.apply_rc_coupling(
                    pair['nominal_R'],
                    pair['nominal_C'],
                    delta_r,
                    pair['tau_constant']
                )
                
                X_constrained[sample_idx, r_idx] = r_new_abs / pair['nominal_R']
                X_constrained[sample_idx, c_idx] = c_new_abs / pair['nominal_C']
        
        except ValueError:
            logger.debug(f"R-C pair {pair['R_param']}/{pair['C_param']} not in parameters")
            continue

    # 2. Apply scale-together groups
    scale_groups = getattr(constraint_manager, 'scale_groups', [])
    for group in scale_groups:
        indices = [param_names.index(name) for name in group if name in param_names]
        if len(indices) < 2:
            continue
        ref_idx = indices[0]
        ref_values = X_constrained[:, ref_idx]
        for idx in indices[1:]:
            X_constrained[:, idx] = ref_values
    
    # 3. Apply symmetry constraints (L/R pairs)
    symmetry_constraints = getattr(constraint_manager, 'symmetry_constraints', [])
    for constraint in symmetry_constraints:
        try:
            idx1 = param_names.index(constraint['param1'])
            idx2 = param_names.index(constraint['param2'])
            
            # Average the two values to maintain symmetry
            avg_values = (X_constrained[:, idx1] + X_constrained[:, idx2]) / 2
            X_constrained[:, idx1] = avg_values
            X_constrained[:, idx2] = avg_values
        except ValueError:
            continue
    
    # 4. Apply temporal constraints (sact + p_tact < T)
    temporal_constraints = getattr(constraint_manager, 'temporal_constraints', [])
    for constraint in temporal_constraints:
        try:
            components = constraint['components']
            limit_param = constraint['limit']
            
            comp_indices = [param_names.index(c) for c in components]
            limit_idx = param_names.index(limit_param)
            
            for sample_idx in range(len(X_constrained)):
                # Get absolute values
                comp_values = [X_constrained[sample_idx, idx] * constraint_manager.nominal_values.get(components[i], 1.0) 
                              for i, idx in enumerate(comp_indices)]
                limit_value = X_constrained[sample_idx, limit_idx] * constraint_manager.nominal_values.get(limit_param, 1.0)
                
                # Check if sum exceeds limit
                total = sum(comp_values)
                if total >= limit_value:
                    # Scale down components proportionally to satisfy constraint
                    # Leave a 5% margin for safety
                    scale_factor = (limit_value * 0.95) / total
                    for i, idx in enumerate(comp_indices):
                        X_constrained[sample_idx, idx] *= scale_factor
        except (ValueError, KeyError):
            continue
    
    # 5. Apply hierarchy constraints (A < B or A > B)
    hierarchy_constraints = getattr(constraint_manager, 'hierarchy_constraints', [])
    for constraint in hierarchy_constraints:
        try:
            left_idx = param_names.index(constraint['left'])
            right_idx = param_names.index(constraint['right'])
            operator = constraint['operator']
            
            for sample_idx in range(len(X_constrained)):
                left_val = X_constrained[sample_idx, left_idx]
                right_val = X_constrained[sample_idx, right_idx]
                
                # Check if constraint is violated
                if operator == '<' and left_val >= right_val:
                    # Swap and add small margin
                    X_constrained[sample_idx, left_idx] = right_val * 0.95
                    X_constrained[sample_idx, right_idx] = left_val * 1.05
                elif operator == '>' and left_val <= right_val:
                    # Swap and add small margin
                    X_constrained[sample_idx, left_idx] = right_val * 1.05
                    X_constrained[sample_idx, right_idx] = left_val * 0.95
        except (ValueError, KeyError):
            continue
    
    # 6. Apply sum equality constraints (A = B + C)
    # NOTE: Sum equality constraints are applied in multiplier space, which
    # may not preserve exact absolute sums when nominal values differ significantly.
    # For physiologically accurate results, consider computing dependent variables
    # (e.g., Amdead_* = Ami + Apv) post-hoc from model outputs rather than during sampling.
    sum_equality_constraints = getattr(constraint_manager, 'sum_equality_constraints', [])
    for constraint in sum_equality_constraints:
        try:
            target_idx = param_names.index(constraint['target'])
            part_indices = [param_names.index(p) for p in constraint['parts']]
            
            for sample_idx in range(len(X_constrained)):
                # Get absolute values
                part_values = [X_constrained[sample_idx, idx] * constraint_manager.nominal_values.get(constraint['parts'][i], 1.0)
                              for i, idx in enumerate(part_indices)]
                
                # Set target to sum of parts (converted back to multiplier)
                sum_parts = sum(part_values)
                target_nominal = constraint_manager.nominal_values.get(constraint['target'], 1.0)
                if target_nominal > 0:
                    X_constrained[sample_idx, target_idx] = sum_parts / target_nominal
        except (ValueError, KeyError):
            continue
    
    # 7. Apply approximation constraints (A ≈ B)
    approximation_constraints = getattr(constraint_manager, 'approximation_constraints', [])
    for constraint in approximation_constraints:
        try:
            idx1 = param_names.index(constraint['param1'])
            idx2 = param_names.index(constraint['param2'])
            
            # Average the two values to make them approximately equal
            avg_values = (X_constrained[:, idx1] + X_constrained[:, idx2]) / 2
            X_constrained[:, idx1] = avg_values
            X_constrained[:, idx2] = avg_values
        except (ValueError, KeyError):
            continue
    
    logger.info(f"Applied all constraints to {len(X_constrained)} samples")
    return X_constrained


# =============================================================================
# 3. SOBOL SAMPLING
# =============================================================================

def _validate_problem_bounds(problem: Dict) -> bool:
    """
    Validate that all bound pairs [lower, upper] have lower < upper.
    
    Parameters
    ----------
    problem : Dict
        SALib problem with 'bounds' list of [min, max] tuples
    
    Returns
    -------
    bool
        True if all bounds are valid, False if any overlap/invalid
    """
    for i, (param_name, bounds) in enumerate(zip(problem['names'], problem['bounds'])):
        lower, upper = bounds
        if lower >= upper:
            logger.error(
                f"Invalid bounds for parameter {i}: '{param_name}'. "
                f"Lower bound ({lower}) must be < upper bound ({upper})."
            )
            return False
    return True

def _validate_sobol_sample_size(num_vars: int, sobol_n: int) -> bool:
    """
    🔴 CRITICAL FIX #5: Validate Sobol sample count meets minimum requirement.
    
    SALib's Sobol with calc_second_order=True generates Saltelli scheme:
    N_total = N * (2K + 2) where K = num_vars
    
    For analysis to be valid, typically N >= 2 to provide sufficient samples.
    
    Parameters
    ----------
    num_vars : int
        Number of variables (K)
    sobol_n : int
        Sample count (N)
    
    Returns
    -------
    bool
        True if sample size is valid
    """
    min_required = 2 * (2 * num_vars + 2)
    
    if sobol_n < min_required:
        logger.error(
            f"Sobol sample size insufficient. N={sobol_n} but minimum required is {min_required} "
            f"for K={num_vars} parameters with second-order interactions. "
            f"SALib generates N*(2K+2) = {sobol_n}*{2*num_vars+2} = {sobol_n*(2*num_vars+2)} total samples."
        )
        return False
    
    logger.info(f"Sobol sample size valid: N={sobol_n} >= {min_required} (K={num_vars} params)")
    return True

def generate_constrained_sobol_samples(
    problem: Dict,
    constraint_manager,
    N: int = 1024,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate Sobol quasi-random samples with constraints.
    
    🔴 CRITICAL FIX #3: Validate bounds before sampling
    🔴 CRITICAL FIX #5: Validate sample size before generation
    """
    # 🔴 CRITICAL FIX #3: Validate all bounds [lower, upper] have lower < upper
    if not _validate_problem_bounds(problem):
        raise ValueError(
            "Problem bounds validation failed. Check log for details. "
            "Ensure all bounds are [min, max] with min < max."
        )
    
    # 🔴 CRITICAL FIX #5: Validate Sobol sample size meets minimum requirement
    if not _validate_sobol_sample_size(problem['num_vars'], N):
        raise ValueError(
            f"Sobol sample size N={N} is too small for K={problem['num_vars']} parameters. "
            f"Minimum required: {2 * (2 * problem['num_vars'] + 2)}. "
            "Use larger N to ensure sufficient sampling resolution."
        )
    
    np.random.seed(seed)
    X = sobol_sample.sample(problem, N, calc_second_order=True)
    logger.info(f"Generated {len(X)} base Sobol samples (Saltelli matrix: N*(2K+2) = {N}*{2*problem['num_vars']+2})")
    
    X_constrained = apply_constraints_to_samples(
        X, problem['names'], constraint_manager
    )
    
    logger.info(f"Applied constraints to Sobol samples")
    return X_constrained


# =============================================================================
# 4. SAMPLE VALIDATION
# =============================================================================

def validate_constrained_samples(
    X: np.ndarray,
    constraint_manager,
    param_names: list
) -> Dict:
    """
    Validate that all samples respect physiological constraints.
    """
    results = {
        'valid': True,
        'tau_errors': [],
        'negative_values': 0,
        'num_samples': len(X)
    }
    
    for pair in constraint_manager.rc_pairs:
        try:
            r_idx = param_names.index(pair['R_param'])
            c_idx = param_names.index(pair['C_param'])
            
            R_col = X[:, r_idx]
            C_col = X[:, c_idx]
            
            if (R_col < 0).any() or (C_col < 0).any():
                results['negative_values'] += (R_col < 0).sum() + (C_col < 0).sum()
                results['valid'] = False
            
            if pair['tau_constant']:
                tau_nominal = pair['nominal_R'] * pair['nominal_C']
                tau_actual = R_col * C_col
                tau_error = np.abs(tau_actual - tau_nominal) / tau_nominal
                max_error = np.max(tau_error)
                results['tau_errors'].append(max_error)
                
                if max_error > 1e-6:
                    results['valid'] = False
                    logger.warning(f"Tau error for {pair['component']}: {max_error:.2e}")
        
        except ValueError:
            continue
    
    results['summary'] = f"{'✅' if results['valid'] else '❌'} " \
                        f"{len(results['tau_errors'])} pairs validated, " \
                        f"{results['negative_values']} invalid values"
    
    logger.info(results['summary'])
    return results


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    print("✅ Constrained sampling module ready")