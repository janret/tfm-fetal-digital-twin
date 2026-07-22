"""
constraint_parser.py
====================
Parse constraint strings from human-readable text to structured data.

Detects:
- Symmetry (L/R)
- Temporal constraints (Sum < T)
- Area relationships
- Hierarchy (Value A > Value B)

Author: Biomedical Engineering Team
Date: 2026-01-26
"""

import re
import logging
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

class ConstraintParser:
    """Parse constraint strings into structured definitions."""
    
    def __init__(self):
        self.constraint_patterns = [
            (r'Symmetry L/R\s*±?(\d*)%?', self._parse_symmetry),
            (r'delay_[a-z]+/T', self._parse_temporal_ratio),
            (r'sact_[a-z] \+ p_tact_[a-z] < T', self._parse_temporal_sum),
            (r'([A-Za-z0-9_]+)\s*(>|<)\s*([A-Za-z0-9_]+)', self._parse_hierarchy),
            (r'([A-Za-z0-9_]+)\s*=\s*([A-Za-z0-9_]+)\s*\+\s*([A-Za-z0-9_]+)', self._parse_sum_equality),
            (r'([A-Za-z_][A-Za-z0-9_]*)\s*≈\s*([A-Za-z_][A-Za-z0-9_]*)', self._parse_approximation),
            (r'Neg Corr with ([A-Za-z0-9_]+)', self._parse_correlation),
            (r'Same as ([A-Za-z0-9_]+)', self._parse_equality),
        ]
    
    def parse(self, param_name: str, constraint_str: str) -> List[Dict[str, Any]]:
        """
        Parse a constraint string and return a list of structured constraints.
        
        Parameters
        ----------
        param_name : str
            Name of the parameter (e.g., "Parameters.Raa")
        constraint_str : str
            The raw string from CSV (e.g., "Symmetry L/R ±5%")
            
        Returns
        -------
        List[Dict]
            List of constraint definitions.
        """
        if not constraint_str or constraint_str.lower() == 'nan':
            return []
            
        constraints = []
        
        # Split multiple constraints if separated by '&' or ','
        # Be careful not to split inside math expressions implies checking patterns first
        # For simplicity, we try to match patterns against the whole string or substrings
        
        # Check for specific patterns
        for pattern, handler in self.constraint_patterns:
            matches = re.finditer(pattern, constraint_str, re.IGNORECASE)
            for match in matches:
                try:
                    constraint = handler(param_name, match)
                    if constraint:
                        constraints.append(constraint)
                except Exception as e:
                    logger.warning(f"Error parsing constraint '{constraint_str}' with pattern '{pattern}': {e}")
                    
        return constraints

    def _parse_symmetry(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse Symmetry L/R constraint."""
        tolerance = match.group(1)
        tolerance = float(tolerance) if tolerance else 5.0
        
        # Infer counterpart
        name_lower = param_name.lower()
        
        # 1. Underscore patterns (most robust) - check both lowercase and uppercase
        if '_r_' in name_lower and '_l_' not in name_lower:
            # Find the exact pattern in original case
            if '_R_' in param_name: return self._make_sym(param_name, '_R_', '_L_', tolerance)
            if '_r_' in param_name: return self._make_sym(param_name, '_r_', '_l_', tolerance)
        if '_l_' in name_lower and '_r_' not in name_lower:
            if '_L_' in param_name: return self._make_sym(param_name, '_L_', '_R_', tolerance)
            if '_l_' in param_name: return self._make_sym(param_name, '_l_', '_r_', tolerance)
        if param_name.endswith('_r') or param_name.endswith('_R'):
            return self._make_sym(param_name, param_name[-2:], param_name[-2:].replace('r', 'l').replace('R', 'L'), tolerance)
        if param_name.endswith('_l') or param_name.endswith('_L'):
            return self._make_sym(param_name, param_name[-2:], param_name[-2:].replace('l', 'r').replace('L', 'R'), tolerance)
        if '_ra' in param_name: return self._make_sym(param_name, '_ra', '_la', tolerance)
        if '_la' in param_name: return self._make_sym(param_name, '_la', '_ra', tolerance)
        if '_rv' in param_name: return self._make_sym(param_name, '_rv', '_lv', tolerance)
        if '_lv' in param_name: return self._make_sym(param_name, '_lv', '_rv', tolerance)
        
        # 2. Variable name patterns (e.g. Vla0 -> Vra0)
        # Check for 'la' vs 'ra' embedded
        if 'la' in name_lower and 'ra' not in name_lower:
            # Try replacing first occurrence of la with ra?
            # Safer to match case
            if 'la' in param_name: return self._make_sym(param_name, 'la', 'ra', tolerance)
            if 'La' in param_name: return self._make_sym(param_name, 'La', 'Ra', tolerance)
            if 'LA' in param_name: return self._make_sym(param_name, 'LA', 'RA', tolerance)
        
        if 'ra' in name_lower and 'la' not in name_lower:
            if 'ra' in param_name: return self._make_sym(param_name, 'ra', 'la', tolerance)
            if 'Ra' in param_name: return self._make_sym(param_name, 'Ra', 'La', tolerance)
            if 'RA' in param_name: return self._make_sym(param_name, 'RA', 'LA', tolerance)
            
        # 3. LV vs RV
        if 'lv' in name_lower and 'rv' not in name_lower:
            if 'lv' in param_name: return self._make_sym(param_name, 'lv', 'rv', tolerance)
            if 'Lv' in param_name: return self._make_sym(param_name, 'Lv', 'Rv', tolerance)
            if 'LV' in param_name: return self._make_sym(param_name, 'LV', 'RV', tolerance)
            
        if 'rv' in name_lower and 'lv' not in name_lower:
            if 'rv' in param_name: return self._make_sym(param_name, 'rv', 'lv', tolerance)
            if 'Rv' in param_name: return self._make_sym(param_name, 'Rv', 'Lv', tolerance)
            if 'RV' in param_name: return self._make_sym(param_name, 'RV', 'LV', tolerance)

        # 4. _R_ vs _L_ generic (already covered by 1 but just in case)
        if 'R' in param_name and 'L' not in param_name:
             # Be careful with just R (e.g. Resistance)
             # usually separated by underscore or case change
             pass

        return None

    def _make_sym(self, name: str, old: str, new: str, tol: float) -> Dict[str, Any]:
        """Helper to create symmetry dict."""
        return {
            'type': 'symmetry',
            'target': name,
            'counterpart': name.replace(old, new),
            'tolerance_percent': tol
        }

    def _parse_temporal_ratio(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse temporal ratio (param/T ≈ range)."""
        # This is usually a check, not strictly a sampling constraint unless we enforce it
        return {
            'type': 'temporal_ratio',
            'param': param_name,
            'base': 'Parameters.T'
        }

    def _parse_temporal_sum(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse sact + p_tact < T."""
        # Need to identify the two components
        # Usually found in param like 'sact_a' or 'p_tact_a'
        
        suffix = param_name.split('_')[-1] # 'a' or 'v'
        
        return {
            'type': 'temporal_sum_limit',
            'components': [f'Parameters.sact_{suffix}', f'Parameters.p_tact_{suffix}'],
            'limit': 'Parameters.T'
        }

    def _parse_hierarchy(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse A > B or A < B."""
        left, op, right = match.groups()
        
        # Need to ensure full parameter names
        # Assuming current param is one of them, we check if left/right match short names
        
        return {
            'type': 'hierarchy',
            'left': left,
            'operator': op,
            'right': right
        }

    def _parse_sum_equality(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse A = B + C."""
        target, part1, part2 = match.groups()
        return {
            'type': 'sum_equality',
            'target': target,
            'parts': [part1, part2]
        }

    def _parse_approximation(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse A ≈ B."""
        left, right = match.groups()
        return {
            'type': 'approximation',
            'param1': left,
            'param2': right,
            'tolerance': 10.0 # Default tolerance
        }
        
    def _parse_correlation(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse Neg Corr with X."""
        target = match.group(1)
        return {
            'type': 'negative_correlation',
            'param1': param_name,
            'param2': target # Need to resolve full name later
        }

    def _parse_equality(self, param_name: str, match: re.Match) -> Dict[str, Any]:
        """Parse Same as X."""
        target = match.group(1)
        return {
            'type': 'equality',
            'param1': param_name,
            'param2': target
        }

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = ConstraintParser()
    
    test_strings = [
        ("Parameters.delay_la", "delay_la/T ≈ 0.10-0.15 & |delay_la - delay_ra| <= 0.05*T"),
        ("Parameters.sact_a", "sact_a + p_tact_a < T"),
        ("Parameters.kS_a", "Hierarchy: kS_a < kS_v"),
        ("Parameters.Vla0", "Symmetry L/R ±5%"),
        ("Parameters.Amdead_la", "Amdead_la = Ami + Apv"),
        ("Parameters.Rda", "Neg Corr with Rdv_fo"),
        ("Parameters.Rlung", "nan"),
    ]
    
    print("\n" + "="*70)
    print("CONSTRAINT PARSER TEST")
    print("="*70)
    
    for name, s in test_strings:
        print(f"\nInput: [{name}] {s}")
        parsed = parser.parse(name, s)
        for p in parsed:
            print(f"  -> {p}")
            
    print("\n" + "="*70)
