"""
constraint_manager.py
=====================
Module 1: Constraint Manager for Sensitivity Analysis Framework
Loads parameters from JSON configuration and manages physiological constraints.

Author: Biomedical Engineering Team
Date: 2026-01-26
"""

import json
import logging
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# Config file path
CONFIG_FILE = 'sa_constraints_config.json'


# =============================================================================
# 1. PARAMETER DEFINITIONS
# =============================================================================

def get_default_parameters(output_dir: Optional[str] = None) -> Dict[str, Dict]:
    """
    Load parameters directly using ParameterLoader from CSV.
    
    Returns
    -------
    Dict[str, Dict]
        Parameter definitions
    """
    try:
        try:
            from .parameter_loader import ParameterLoader
        except ImportError:
            from parameter_loader import ParameterLoader
        try:
            from .config import CSV_PARAMS
            csv_path = str(CSV_PARAMS)
        except Exception:
            try:
                from config import CSV_PARAMS
                csv_path = str(CSV_PARAMS)
            except Exception:
                csv_path = 'SA_parameters.csv'
        loader = ParameterLoader(csv_path, output_dir=output_dir)
        return loader.load_parameters()
    except Exception as e:
        logger.error(f"Error loading parameters: {e}")
        return {}


# =============================================================================
# 2. PARAMETER FILTERING & HIERARCHY
# =============================================================================

class ParameterManager:
    """
    Manage parameter definitions, filtering, and hierarchical organization.
    """
    
    def __init__(self, parameters: Optional[Dict[str, Dict]] = None, 
                 exclude_filter: Optional[List[str]] = None,
                 output_dir: Optional[str] = None):
        """
        Initialize ParameterManager.
        
        Parameters
        ----------
        parameters : Dict[str, Dict]
            Parameter definitions. If None, loads from CSV via get_default_parameters.
        exclude_filter : List[str]
            Parameter names to exclude (additional to those in CSV).
        output_dir : str, optional
            Path to the output directory for logs.
        """
        if parameters is None:
            parameters = get_default_parameters(output_dir=output_dir)
        
        self.all_parameters = parameters
        self.exclude_filter = exclude_filter or []
        
        # Apply filtering
        self.filtered_parameters = self._apply_filters()
        
        # Build hierarchy
        self.param_hierarchy = self._build_hierarchy()
        
        logger.info(f"Using {len(self.filtered_parameters)} parameters for SA")
    
    def _apply_filters(self) -> Dict[str, Dict]:
        """Filter out excluded parameters."""
        filtered = {}
        for name, meta in self.all_parameters.items():
            # Check explicit exclude flag from Loader
            if meta.get('exclude', False):
                continue
                
            # Check runtime filter
            if name in self.exclude_filter:
                continue
                
            filtered[name] = meta
        return filtered
    
    def _build_hierarchy(self) -> Dict[str, Dict]:
        """Build {GROUP: {SUBGROUP: [param1, param2, ...]}}"""
        hierarchy = {}
        for name, meta in self.filtered_parameters.items():
            group = meta.get('group', 'Uncategorized')
            subgroup = meta.get('subgroup', 'General')
            
            if group not in hierarchy:
                hierarchy[group] = {}
            if subgroup not in hierarchy[group]:
                hierarchy[group][subgroup] = []
            
            hierarchy[group][subgroup].append(name)
        
        return hierarchy
    
    def get_filtered_names(self) -> List[str]:
        """Get list of parameter names (filtered)."""
        return list(self.filtered_parameters.keys())
    
    def get_bounds(self) -> List[Tuple[float, float]]:
        """
        Get bounds for filtered parameters.
        Expects 'variation' -> 'bounds_multiplier'.
        Returns multiplier bounds (e.g. [0.9, 1.1]).
        """
        names = self.get_filtered_names()
        bounds = []
        for name in names:
            meta = self.filtered_parameters[name]
            var_info = meta.get('variation', {})
            b = var_info.get('bounds_multiplier', [0.8, 1.2])
            bounds.append(tuple(b))
        return bounds
    
    def get_problem_dict(self) -> Dict:
        """Get SALib problem dictionary."""
        names = self.get_filtered_names()
        bounds = self.get_bounds()
        return {
            'num_vars': len(names),
            'names': names,
            'bounds': bounds
        }


# =============================================================================
# 3. R-C PAIR IDENTIFICATION & CONSTRAINTS
# =============================================================================

class ConstraintManager:
    """
    Manages physiological constraints for sensitivity analysis.
    """
    
    def __init__(self, param_manager: ParameterManager, nominal_values: Optional[Dict[str, float]] = None):
        self.param_manager = param_manager
        self.nominal_values = nominal_values or {}
        if not self.nominal_values:
            logger.warning("ConstraintManager initialized without nominal values. Using 1.0 as fallback.")
        self.rc_pairs = self._identify_rc_pairs()
        self.scale_groups = self._identify_scale_groups()
        # Backwards compatibility: some callers expect the attribute
        # to be named `scale_together_groups`.
        self.scale_together_groups = self.scale_groups
        
        # Parse constraints from CSV
        try:
            from .constraint_parser import ConstraintParser
        except ImportError:
            from constraint_parser import ConstraintParser
        
        self.parser = ConstraintParser()
        self.parsed_constraints = self._parse_all_constraints()
        
        # Extract specific constraint types for enforcement
        self.symmetry_constraints = self._extract_symmetry_constraints()
        self.temporal_constraints = self._extract_temporal_constraints()
        self.hierarchy_constraints = self._extract_hierarchy_constraints()
        self.sum_equality_constraints = self._extract_sum_equality_constraints()
        self.approximation_constraints = self._extract_approximation_constraints()
        
        logger.info(f"ConstraintManager initialized with {len(self.rc_pairs)} R-C pairs (VESSEL ONLY)")
        logger.info(f"  - {len(self.symmetry_constraints)} symmetry constraints")
        logger.info(f"  - {len(self.temporal_constraints)} temporal constraints")
        logger.info(f"  - {len(self.hierarchy_constraints)} hierarchy constraints")
        logger.info(f"  - {len(self.sum_equality_constraints)} sum equality constraints")
        logger.info(f"  - {len(self.approximation_constraints)} approximation constraints")
    
    def _identify_rc_pairs(self) -> List[Dict]:
        """
        Extract R-C pairs from parameter metadata.
        CRITICAL: Only selects VESSEL pairs (tau_type='VESSEL') for coupling.
        ORGAN pairs are excluded so R and C vary independently.
        """
        rc_pairs = []
        organ_pairs = []  # Track excluded ORGAN pairs for reporting
        params = self.param_manager.filtered_parameters
        processed_pairs = set()
        
        for name, meta in params.items():
            # Check if parameter has RC pair info
            if 'rc_pair' not in meta:
                continue
                
            c_param = meta['rc_pair']
            possible_tau_type = meta.get('tau_type', 'ORGAN')
            
            # ✅ CRITICAL FIX: Skip ORGAN pairs
            if possible_tau_type != 'VESSEL':
                # Parameter pairing information saved to parameters.log, suppress terminal output
                organ_pairs.append(f"{name}/{c_param}")
                logger.debug(f"Identified ORGAN pair: {name}/{c_param} (Independent R-C Variation)")
                continue
            
            # Verify C param also exists in filtered set
            if c_param not in params:
                continue
                
            # Avoid duplicates (R-C and C-R)
            pair_id = tuple(sorted([name, c_param]))
            if pair_id in processed_pairs:
                continue
            processed_pairs.add(pair_id)
            
            # Determine R and C
            if name.startswith('Parameters.R') or name.startswith('R'):
                r_name = name
                c_name = c_param
            else:
                r_name = c_param
                c_name = name
            
            pair = {
                'R_param': r_name,
                'C_param': c_name,
                'component': meta.get('subgroup', 'Unknown'),
                'group': meta.get('group', 'Unknown'),
                'subgroup': meta.get('subgroup', 'Unknown'),
                'tau_constant': True, # Only VESSEL here, so always True
                'nominal_R': self.nominal_values.get(r_name, 1.0),
                'nominal_C': self.nominal_values.get(c_name, 1.0)
            }
            rc_pairs.append(pair)
        
        # Summary log for ORGAN pairs (suppress to avoid clutter - info in parameters.log)
        if organ_pairs:
            logger.debug(f"Total ORGAN pairs identified (independent R-C): {len(organ_pairs)}")
                
        return rc_pairs

    def _identify_scale_groups(self) -> List[List[str]]:
        """Extract scale-together groups from parameter metadata."""
        groups: Dict[str, set] = {}
        params = self.param_manager.filtered_parameters
        rc_params = {pair['R_param'] for pair in self.rc_pairs} | {pair['C_param'] for pair in self.rc_pairs}

        for name, meta in params.items():
            group_id = meta.get('scale_group_id')
            if not group_id:
                continue

            group_members = meta.get('scale_group', [])
            members = [member for member in group_members if member in params]
            if len(members) < 2:
                continue

            if rc_params.intersection(members):
                logger.warning(
                    "Scale-together group intersects R-C coupling params. "
                    "Skipping group: %s",
                    ', '.join(sorted(members))
                )
                continue

            groups.setdefault(group_id, set()).update(members)

        return [sorted(list(members)) for members in groups.values()]
    
    def apply_rc_coupling(
        self,
        r_nominal: float,
        c_nominal: float,
        delta_r_factor: float,
        tau_constant: bool
    ) -> Tuple[float, float]:
        """
        Apply R-C physiological constraint (VESSEL only).
        Preserve Tau = R * C with validation.
        
        Parameters
        ----------
        r_nominal : float
            Nominal resistance value (must be > 0)
        c_nominal : float
            Nominal compliance value (must be > 0)
        delta_r_factor : float
            Relative change in resistance (e.g., 0.1 for +10%)
        tau_constant : bool
            If True, preserve τ = R × C (VESSEL)
            If False, allow independent variation (ORGAN - should not be called)
        
        Returns
        -------
        Tuple[float, float]
            (r_new, c_new) adjusted resistance and compliance
        
        Raises
        ------
        ValueError
            If ORGAN pair is passed (should not happen with current logic)
        """
        # 🔴 CRITICAL FIX #1: Validate R > 0
        r_new = r_nominal * (1 + delta_r_factor)
        
        if r_new <= 0:
            logger.warning(
                f"Invalid R value: {r_new:.6e} (nominal={r_nominal:.6e}, delta={delta_r_factor:.4f}). "
                f"Clipping to nominal value to preserve physiological validity."
            )
            r_new = r_nominal  # Fallback to nominal
        
        if tau_constant:
            # VESSEL: Tau preserved (τ = R × C = constant)
            tau_nominal = r_nominal * c_nominal
            c_new = tau_nominal / r_new  # r_new now guaranteed > 0
            return r_new, c_new
        else:
            # Should not happen as we filtered ORGANs out
            raise ValueError("ORGAN pairs should not be processed in coupling constraint!") 

    def _parse_all_constraints(self) -> Dict[str, List[Dict]]:
        """Parse all constraints from parameter metadata."""
        all_constraints = {}
        params = self.param_manager.filtered_parameters
        
        for name, meta in params.items():
            constraint_str = meta.get('constraint_str', '')
            if constraint_str:
                parsed = self.parser.parse(name, constraint_str)
                if parsed:
                    all_constraints[name] = parsed
        
        return all_constraints
    
    def _extract_symmetry_constraints(self) -> List[Dict]:
        """Extract symmetry constraints (L/R pairs)."""
        symmetry = []
        processed_pairs = set()
        
        for name, constraints in self.parsed_constraints.items():
            for c in constraints:
                if c['type'] == 'symmetry':
                    target = c['target']
                    counterpart = c['counterpart']
                    
                    # Check both params exist in filtered set
                    if counterpart not in self.param_manager.filtered_parameters:
                        continue
                    
                    # Avoid duplicates
                    pair_id = tuple(sorted([target, counterpart]))
                    if pair_id in processed_pairs:
                        continue
                    processed_pairs.add(pair_id)
                    
                    symmetry.append({
                        'param1': target,
                        'param2': counterpart,
                        'tolerance_percent': c['tolerance_percent']
                    })
        
        return symmetry
    
    def _extract_temporal_constraints(self) -> List[Dict]:
        """Extract temporal constraints (sact + p_tact < T)."""
        temporal = []
        
        for name, constraints in self.parsed_constraints.items():
            for c in constraints:
                if c['type'] == 'temporal_sum_limit':
                    # Verify all components exist
                    components = c['components']
                    limit = c['limit']
                    
                    all_exist = all(comp in self.param_manager.filtered_parameters 
                                   for comp in components)
                    if all_exist and limit in self.param_manager.filtered_parameters:
                        temporal.append(c)
        
        return temporal
    
    def _extract_hierarchy_constraints(self) -> List[Dict]:
        """Extract hierarchy constraints (A < B)."""
        hierarchy = []
        
        for name, constraints in self.parsed_constraints.items():
            for c in constraints:
                if c['type'] == 'hierarchy':
                    left = c['left']
                    right = c['right']
                    
                    # Try to resolve short names to full parameter names
                    left_full = self._resolve_param_name(left)
                    right_full = self._resolve_param_name(right)
                    
                    if left_full and right_full:
                        hierarchy.append({
                            'left': left_full,
                            'right': right_full,
                            'operator': c['operator']
                        })
        
        return hierarchy
    
    def _extract_sum_equality_constraints(self) -> List[Dict]:
        """
        Extract sum equality constraints (A = B + C).
        
        NOTE: These constraints are challenging to enforce perfectly during sampling
        because they involve absolute value relationships (e.g., Amdead_la = Ami + Apv)
        but sampling uses multipliers. The constraint is applied best-effort, but for
        exact compliance, dependent variables should ideally be excluded from SA and
        computed post-hoc from model outputs.
        """
        sum_eq = []
        
        for name, constraints in self.parsed_constraints.items():
            for c in constraints:
                if c['type'] == 'sum_equality':
                    target = self._resolve_param_name(c['target'])
                    parts = [self._resolve_param_name(p) for p in c['parts']]
                    
                    # Check all parameters exist
                    if target and all(parts):
                        sum_eq.append({
                            'target': target,
                            'parts': parts
                        })
        
        return sum_eq
    
    def _extract_approximation_constraints(self) -> List[Dict]:
        """Extract approximation constraints (A ≈ B)."""
        approx = []
        
        for name, constraints in self.parsed_constraints.items():
            for c in constraints:
                if c['type'] == 'approximation':
                    param1 = self._resolve_param_name(c['param1'])
                    param2 = self._resolve_param_name(c['param2'])
                    
                    if param1 and param2:
                        approx.append({
                            'param1': param1,
                            'param2': param2,
                            'tolerance': c.get('tolerance', 10.0)
                        })
        
        return approx
    
    def _resolve_param_name(self, short_name: str) -> Optional[str]:
        """Resolve short parameter name to full name."""
        # If already full name
        if short_name in self.param_manager.filtered_parameters:
            return short_name
        
        # Try adding Parameters. prefix
        full_name = f"Parameters.{short_name}"
        if full_name in self.param_manager.filtered_parameters:
            return full_name
        
        # Try case-insensitive search
        short_lower = short_name.lower()
        for param_name in self.param_manager.filtered_parameters.keys():
            if param_name.lower().endswith(short_lower):
                return param_name
        
        return None
    
    def get_constraint_summary(self, selected_params=None) -> pd.DataFrame:
        """
        Return all applied constraints as a tidy DataFrame.

        Each row represents one constraint.  The DataFrame has columns:

        * ``constraint_type`` – one of ``RC_coupling``, ``scale_together``,
          ``symmetry_LR``, ``temporal``, ``hierarchy``.
        * ``parameters`` – pipe-separated list of parameter names involved.
        * ``detail`` – human-readable description of the constraint rule.
        * ``group`` – anatomical group (populated for RC_coupling; empty otherwise).

        Parameters
        ----------
        selected_params : set or list, optional
            When provided only constraints that involve **at least one** of
            the listed parameter names are included.  Pass the set of Sobol-
            phase parameter names to obtain the per-phase filtered log.
        """
        def _included(params):
            if selected_params is None:
                return True
            return any(p in selected_params for p in params)

        rows = []

        # --- R-C coupling (VESSEL, tau preserved) ---
        for pair in self.rc_pairs:
            ps = [pair['R_param'], pair['C_param']]
            if _included(ps):
                rows.append({
                    'constraint_type': 'RC_coupling',
                    'parameters': ' | '.join(ps),
                    'detail': 'tau_constant (R*C preserved)',
                    'group': pair['group'],
                })

        # --- Scale-together groups ---
        for group in self.scale_groups:
            if _included(group):
                rows.append({
                    'constraint_type': 'scale_together',
                    'parameters': ' | '.join(group),
                    'detail': f'scaled as one unit (n={len(group)})',
                    'group': '',
                })

        # --- Symmetry (L/R) constraints ---
        for s in self.symmetry_constraints:
            ps = [s['param1'], s['param2']]
            if _included(ps):
                rows.append({
                    'constraint_type': 'symmetry_LR',
                    'parameters': ' | '.join(ps),
                    'detail': f"L\u2248R (\u00b1{s['tolerance_percent']}%)",
                    'group': '',
                })

        # --- Temporal constraints (sum < limit) ---
        for t in self.temporal_constraints:
            ps = t.get('components', [])
            if _included(ps):
                rows.append({
                    'constraint_type': 'temporal',
                    'parameters': ' | '.join(ps),
                    'detail': f"sum < {t.get('limit', '?')}",
                    'group': '',
                })

        # --- Hierarchy constraints (A < B) ---
        for h in self.hierarchy_constraints:
            ps = [h['left'], h['right']]
            if _included(ps):
                rows.append({
                    'constraint_type': 'hierarchy',
                    'parameters': ' | '.join(ps),
                    'detail': f"{h['left']} {h['operator']} {h['right']}",
                    'group': '',
                })

        return pd.DataFrame(rows, columns=['constraint_type', 'parameters', 'detail', 'group'])

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    print("Testing ConstraintManager...")
    pm = ParameterManager()
    cm = ConstraintManager(pm)
    print(cm.get_constraint_summary())
    print("✅ Done")