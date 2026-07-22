"""
parameter_loader.py
===================
Load and parse sensitivity analysis parameters from CSV file.

Reads SA_parameters.csv and extracts:
- Parameter names, groups, subgroups
- Variation ranges (±10%, +100%/-30%, etc.)
- Constraint relationships
- Filters out parameters marked "No cambiar"

Author: Biomedical Engineering Team
Date: 2026-01-26
"""

import csv
import re
import logging
import os
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Import centralized configuration
try:
    from .config import CSV_PARAMS
    DEFAULT_CSV = str(CSV_PARAMS)
except ImportError:
    try:
        from config import CSV_PARAMS
        DEFAULT_CSV = str(CSV_PARAMS)
    except ImportError:
        DEFAULT_CSV = "SA_parameters.csv"

logger = logging.getLogger(__name__)


class ParameterLoader:
    """Load and parse SA parameters from CSV file."""

    _SCALE_TOGETHER_PATTERN = re.compile(r"scale together\s*\(([^)]*)\)", re.IGNORECASE)
    
    def __init__(self, csv_path: str = None, output_dir: str = None):
        """
        Initialize ParameterLoader.
        
        Parameters
        ----------
        csv_path : str
            Path to SA_parameters.csv file (uses DEFAULT_CSV if None)
        output_dir : str, optional
            Path to the output directory for logs.
        """
        self.csv_path = csv_path or DEFAULT_CSV
        self.output_dir = output_dir
        self.parameters = {}
        self.excluded_params = []
        
        if not Path(self.csv_path).exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        
        logger.info(f"Initializing ParameterLoader from {self.csv_path}")

    def _log_parameter_pairing(self, parameters: Dict[str, Dict]):
        """Logs the paired and independent parameters to a file."""
        if not self.output_dir:
            return

        log_file_path = os.path.join(self.output_dir, 'parameters.log')

        vessel_pairs = []
        organ_pairs = []
        independent_params = []
        
        processed = set()

        for name, meta in sorted(parameters.items()):
            if name in processed:
                continue

            if 'rc_pair' in meta:
                pair_name = meta['rc_pair']
                if pair_name in parameters:
                    pair_id = tuple(sorted((name, pair_name)))
                    if pair_id in processed:
                        continue
                    
                    tau_type = meta.get('tau_type', 'ORGAN')
                    if tau_type == 'VESSEL':
                        vessel_pairs.append(pair_id)
                    else: # ORGAN
                        organ_pairs.append(pair_id)
                    
                    processed.add(pair_id)
                    processed.add(name)
                    processed.add(pair_name)
                else:
                    # Pair mentioned but does not exist in loaded params
                    independent_params.append(name)
                    processed.add(name)
            else:
                independent_params.append(name)
                processed.add(name)

        with open(log_file_path, 'w') as f:
            f.write("="*30 + "\n")
            f.write("Parameter Pairing Log\n")
            f.write("="*30 + "\n\n")

            f.write("--- Paired Parameters (τ constant) ---\n")
            if vessel_pairs:
                for r, c in vessel_pairs:
                    f.write(f"- {r} <--> {c}\n")
            else:
                f.write("No VESSEL pairs (τ constant).\n")
            
            f.write("\n--- Paired Parameters (Independent R-C) ---\n")
            if organ_pairs:
                for r, c in organ_pairs:
                    f.write(f"- {r} <--> {c}\n")
            else:
                f.write("No ORGAN pairs (independent R-C).\n")

            f.write("\n--- Independent Parameters ---\n")
            if independent_params:
                for p in sorted(independent_params):
                    f.write(f"- {p}\n")
            else:
                f.write("No other independent parameters.\n")
        
        # Silently save to file without logging to terminal/analysis.log

    def parse_variation(self, variation_str: str) -> Dict:
        """
        Parse SA VARIATION column value.
        
        Formats supported:
        - "±10%" → symmetric: {type: 'symmetric', percent: 10}
        - "+100% / -30%" → asymmetric: {type: 'asymmetric', upper: 100, lower: -30}
        - "±15%" → symmetric: {type: 'symmetric', percent: 15}
        
        Parameters
        ----------
        variation_str : str
            Variation string from CSV
        
        Returns
        -------
        Dict
            {type: 'symmetric'/'asymmetric', percent: float, upper: float, lower: float}
        
        Raises
        ------
        ValueError
            If bounds_multiplier is invalid (e.g., upper < lower or either <= 0)
        """
        if not variation_str or variation_str.strip() == '':
            logger.warning("Empty variation string, using default ±20%")
            return {'type': 'symmetric', 'percent': 20.0, 'bounds_multiplier': (0.8, 1.2)}
        
        variation_str = variation_str.strip()
        bounds_multiplier = None
        
        # Pattern 1: ±XX%
        match_symmetric = re.match(r'±(\d+(?:\.\d+)?)%', variation_str)
        if match_symmetric:
            percent = float(match_symmetric.group(1))
            bounds_multiplier = (1 - percent/100, 1 + percent/100)
            
            # Validation: ERROR #15
            if bounds_multiplier[0] <= 0 or bounds_multiplier[1] <= 0:
                raise ValueError(f"Symmetric bounds multiplier must be > 0: {bounds_multiplier}")
            if bounds_multiplier[0] >= bounds_multiplier[1]:
                raise ValueError(f"Lower bound >= upper bound: {bounds_multiplier}")
            
            return {
                'type': 'symmetric',
                'percent': percent,
                'bounds_multiplier': bounds_multiplier
            }
        
        # Pattern 2: +XX% / -YY%
        match_asymmetric = re.match(r'\+(\d+(?:\.\d+)?)%\s*/\s*-(\d+(?:\.\d+)?)%', variation_str)
        if match_asymmetric:
            upper = float(match_asymmetric.group(1))
            lower = float(match_asymmetric.group(2))
            bounds_multiplier = (1 - lower/100, 1 + upper/100)
            
            # Validation: ERROR #15
            if bounds_multiplier[0] <= 0 or bounds_multiplier[1] <= 0:
                raise ValueError(f"Asymmetric bounds multiplier must be > 0: {bounds_multiplier}")
            if bounds_multiplier[0] >= bounds_multiplier[1]:
                raise ValueError(f"Lower bound >= upper bound: {bounds_multiplier}")
            
            return {
                'type': 'asymmetric',
                'upper_percent': upper,
                'lower_percent': lower,
                'bounds_multiplier': bounds_multiplier
            }
        
        logger.warning(f"Could not parse variation '{variation_str}', using default ±20%")
        return {'type': 'symmetric', 'percent': 20.0, 'bounds_multiplier': (0.8, 1.2)}

    def _parse_scale_together(self, *texts: str) -> Optional[List[str]]:
        """Parse Scale Together groups from constraint or notes."""
        for text in texts:
            if not text:
                continue
            match = self._SCALE_TOGETHER_PATTERN.search(text)
            if not match:
                continue
            raw_items = match.group(1)
            items = [item.strip() for item in raw_items.split(',') if item.strip()]
            if not items:
                return None
            normalized = []
            for item in items:
                if item.startswith('Parameters.'):
                    normalized.append(item)
                else:
                    normalized.append(f"Parameters.{item}")
            return list(dict.fromkeys(normalized))
        return None

    def _make_scale_group_id(self, scale_group: List[str]) -> str:
        """Create a stable identifier for a scale-together group."""
        return "|".join(sorted(scale_group))
    
    def should_exclude_parameter(self, notes: str) -> bool:
        """
        Check if parameter should be excluded based on NOTES column.
        
        Parameters
        ----------
        notes : str
            Content of NOTES column
        
        Returns
        -------
        bool
            True if parameter should be excluded
        """
        if not notes:
            return False
        
        notes_lower = notes.lower().strip()
        
        # Exclude if contains "No cambiar" (case-insensitive)
        if 'no cambiar' in notes_lower:
            return True
        
        return False
    
    def identify_rc_pair(self, param_name: str, all_params: List[str]) -> Optional[str]:
        """
        Identify if this parameter has an R-C pair.
        
        Logic:
        - Uses a hardcoded map based on the model structure in Main.cellml.
        - If a parameter is not in the map, it is assumed to not have a pair.
        
        Parameters
        ----------
        param_name : str
            Parameter name (e.g., "Parameters.Raa")
        all_params : List[str]
            List of all parameter names (unused, but kept for compatibility)
        
        Returns
        -------
        Optional[str]
            Name of paired parameter, or None
        """
        rc_map = {
            "Parameters.Raa": "Parameters.Caa", "Parameters.Caa": "Parameters.Raa",
            "Parameters.RaAoA": "Parameters.CaAoA", "Parameters.CaAoA": "Parameters.RaAoA",
            "Parameters.RdAoA": "Parameters.CdAoA", "Parameters.CdAoA": "Parameters.RdAoA",
            "Parameters.Rpa": "Parameters.Cpa", "Parameters.Cpa": "Parameters.Rpa",
            "Parameters.Rla": "Parameters.Clung", "Parameters.Clung": "Parameters.Rla",
            "Parameters.Rsvc": "Parameters.Csvc", "Parameters.Csvc": "Parameters.Rsvc",
            "Parameters.Rdaao": "Parameters.Cao2", "Parameters.Cao2": "Parameters.Rdaao",
            "Parameters.Ruv": "Parameters.Cuv", "Parameters.Cuv": "Parameters.Ruv",
            "Parameters.Rivc": "Parameters.Civc", "Parameters.Civc": "Parameters.Rivc",
            "Parameters.Rbct": "Parameters.Cbct", "Parameters.Cbct": "Parameters.Rbct",
            "Parameters.R_R_SC": "Parameters.C_R_SC", "Parameters.C_R_SC": "Parameters.R_R_SC",
            "Parameters.R_R_ICA": "Parameters.C_R_ICA", "Parameters.C_R_ICA": "Parameters.R_R_ICA",
            "Parameters.R_L_ICA": "Parameters.C_L_ICA", "Parameters.C_L_ICA": "Parameters.R_L_ICA",
            "Parameters.R_L_SC": "Parameters.C_L_SC", "Parameters.C_L_SC": "Parameters.R_L_SC",
            "Parameters.Rdtao": "Parameters.Cao1", "Parameters.Cao1": "Parameters.Rdtao",
            "Parameters.Rrev": "Parameters.Ckid", "Parameters.Ckid": "Parameters.Rrev",
            "Parameters.Rporv": "Parameters.Cinte", "Parameters.Cinte": "Parameters.Rporv",
            "Parameters.Rfv": "Parameters.Cleg", "Parameters.Cleg": "Parameters.Rfv",
            "Parameters.Rua": "Parameters.Cua", "Parameters.Cua": "Parameters.Rua",
            "Parameters.Rplac": "Parameters.Cplac", "Parameters.Cplac": "Parameters.Rplac",
            "Parameters.Rplac_prox": "Parameters.Cfoo", "Parameters.Cfoo": "Parameters.Rplac_prox",
            "Parameters.Rhv": "Parameters.Che", "Parameters.Che": "Parameters.Rhv",
            "Parameters.R_R_ub": "Parameters.C_R_ub", "Parameters.C_R_ub": "Parameters.R_R_ub",
            "Parameters.R_R_CCA": "Parameters.C_R_CCA", "Parameters.C_R_CCA": "Parameters.R_R_CCA",
            "Parameters.R_R_br": "Parameters.C_R_br", "Parameters.C_R_br": "Parameters.R_R_br",
            "Parameters.R_L_CCA": "Parameters.C_L_CCA", "Parameters.C_L_CCA": "Parameters.R_L_CCA",
            "Parameters.R_L_br": "Parameters.C_L_br", "Parameters.C_L_br": "Parameters.R_L_br",
            "Parameters.R_L_ub": "Parameters.C_L_ub", "Parameters.C_L_ub": "Parameters.R_L_ub",
        }
        
        return rc_map.get(param_name)
    
    def determine_tau_type(self, param_name: str, constraint_str: str, group: str) -> str:
        """
        Determine if R-C pair is VESSEL (constant τ) or ORGAN (independent).
        
        Priority order:
        1. **Constraint string first** (explicit intent from CSV)
           - If contains "τ constant" → VESSEL
           - If contains "independent" → ORGAN
        2. Parameter name heuristics (Raa, Rplac, etc.)
        3. Group heuristics (AORTA, PLACENTA, etc.)
        4. Default: ORGAN (safe fallback)
        
        Parameters
        ----------
        param_name : str
            Parameter name
        constraint_str : str
            Constraint/relationship string from CSV
        group : str
            Parameter group
        
        Returns
        -------
        str
            'VESSEL' or 'ORGAN'
        """
        # ERROR #7: Constraint-first determination (explicit intent)
        if constraint_str and constraint_str.strip():
            constraint_lower = constraint_str.lower()
            
            # Check for explicit constraint indicators
            if 'τ constant' in constraint_lower or 'tau constant' in constraint_lower:
                logger.debug(f"{param_name}: Tau type determined from constraint → VESSEL (τ constant)")
                return 'VESSEL'
            
            if 'independent' in constraint_lower:
                logger.debug(f"{param_name}: Tau type determined from constraint → ORGAN (independent R-C)")
                return 'ORGAN'
        
        # Default to ORGAN for safety
        tau_type = 'ORGAN'
        
        # Extract short name
        param_short = param_name.split('.')[-1].lower()
        group_lower = group.lower()
        
        # VESSEL indicators (heuristic fallback)
        vessel_indicators = [
            'aorta', 'artery', 'vein', 'placenta', 'umbilical',
            'aa', 'plac', 'ua', 'uv', 'pa', 'isthm', 'cao', 'caa',
            'daoa', 'cdaoa', 'rdaoa'  # Ductus Arteriosus - must have constant τ
        ]
        
        # ORGAN indicators (heuristic fallback)
        organ_indicators = [
            'lung', 'kidney', 'liver', 'brain', 'heart'
        ]
        
        # Check for vessel indicators (heuristic)
        if any(indicator in param_short for indicator in vessel_indicators):
            tau_type = 'VESSEL'
        
        if any(indicator in group_lower for indicator in ['placenta', 'aorta', 'vein']):
            tau_type = 'VESSEL'
        
        # Check for organ indicators (heuristic, override vessel)
        if any(indicator in param_short for indicator in organ_indicators):
            tau_type = 'ORGAN'
        
        if any(indicator in group_lower for indicator in ['lung', 'kidney', 'brain']):
            tau_type = 'ORGAN'
        
        # Log heuristic determination for audit
        if not constraint_str or not constraint_str.strip():
            logger.debug(f"{param_name}: Tau type determined from heuristics → {tau_type}")
        
        return tau_type
    
    def load_parameters(self) -> Dict[str, Dict]:
        """
        Load parameters from CSV file.
        
        Returns
        -------
        Dict[str, Dict]
            Dictionary of parameters with metadata:
            {
                'Parameters.T': {
                    'group': '1. HEART',
                    'subgroup': 'Timing',
                    'description': 'Cardiac Cycle Period',
                    'variation': {...},
                    'constraint_str': '...',
                    'exclude': False
                },
                ...
            }
        
        Raises
        ------
        RuntimeError
            If RC pair mismatch detected (ERROR #6)
        ValueError
            If bounds multiplier invalid (ERROR #15)
        """
        parameters = {}
        all_param_names = []
        
        # First pass: collect all parameter names
        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                param_name = row.get('PARAMETER', '').strip()
                if param_name and param_name != '':
                    all_param_names.append(param_name)
        
        # Second pass: build parameter dictionary
        with open(self.csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for idx, row in enumerate(reader, start=2):
                param_name = (row.get('PARAMETER') or '').strip()
                group = (row.get('GROUP') or '').strip()
                subgroup = (row.get('SUBGROUP') or '').strip()
                description = (row.get('DESCRIPTION') or '').strip()
                constraint_str = (row.get('CONSTRAINT / RELATIONSHIP') or '').strip()
                variation_str = (row.get('SA VARIATION') or '').strip()
                notes = (row.get('NOTES') or '').strip()
                
                # Skip empty rows
                if not param_name:
                    continue
                
                # Check if should exclude
                exclude = self.should_exclude_parameter(notes)
                
                if exclude:
                    self.excluded_params.append({
                        'name': param_name,
                        'reason': 'No cambiar in NOTES',
                        'notes': notes
                    })
                    logger.debug(f"Excluding parameter: {param_name} (reason: {notes})")
                    continue
                
                # Parse variation with validation (ERROR #15)
                try:
                    variation = self.parse_variation(variation_str)
                except ValueError as e:
                    logger.error(f"Variation parsing error for {param_name}: {e}")
                    raise
                
                # Identify R-C pair with strict validation (ERROR #6)
                try:
                    rc_pair = self.identify_rc_pair(param_name, all_param_names)
                except RuntimeError as e:
                    logger.error(f"RC pair validation failed for {param_name}")
                    raise
                
                # Determine tau type with constraint priority (ERROR #7)
                tau_type = self.determine_tau_type(param_name, constraint_str, group)

                # Parse Scale Together group (if any)
                scale_group = self._parse_scale_together(constraint_str, notes)
                
                # Build parameter metadata
                param_meta = {
                    'group': group,
                    'subgroup': subgroup,
                    'description': description,
                    'variation': variation,
                    'constraint_str': constraint_str,
                    'notes': notes,
                    'exclude': False,
                    'csv_row': idx
                }

                if scale_group:
                    param_meta['scale_group'] = scale_group
                    param_meta['scale_group_id'] = self._make_scale_group_id(scale_group)
                
                # Add R-C pair info if exists
                if rc_pair:
                    param_meta['rc_pair'] = rc_pair
                    param_meta['tau_type'] = tau_type
                
                parameters[param_name] = param_meta
        
        self.parameters = parameters

        # Log parameter pairings to file (silently)
        self._log_parameter_pairing(parameters)
        
        return parameters
    
    def get_bounds_multipliers(self) -> Dict[str, Tuple[float, float]]:
        """
        Get bounds multipliers for all parameters.
        
        Returns
        -------
        Dict[str, Tuple[float, float]]
            {param_name: (lower_mult, upper_mult)}
            To apply: bounds = (nominal * lower_mult, nominal * upper_mult)
        """
        if not self.parameters:
            self.load_parameters()
        
        bounds = {}
        for name, meta in self.parameters.items():
            bounds[name] = meta['variation']['bounds_multiplier']
        
        return bounds
    
    def get_parameter_hierarchy(self) -> Dict[str, Dict[str, List[str]]]:
        """
        Build hierarchical structure: {GROUP: {SUBGROUP: [params]}}.
        
        Returns
        -------
        Dict[str, Dict[str, List[str]]]
            Nested dictionary for hierarchy
        """
        if not self.parameters:
            self.load_parameters()
        
        hierarchy = {}
        
        for param_name, meta in self.parameters.items():
            group = meta['group']
            subgroup = meta['subgroup']
            
            if group not in hierarchy:
                hierarchy[group] = {}
            
            if subgroup not in hierarchy[group]:
                hierarchy[group][subgroup] = []
            
            hierarchy[group][subgroup].append(param_name)
        
        return hierarchy
    
    def get_summary(self) -> Dict:
        """
        Get summary statistics.
        
        Returns
        -------
        Dict
            Summary information
        """
        if not self.parameters:
            self.load_parameters()
        
        hierarchy = self.get_parameter_hierarchy()
        
        return {
            'total_parameters': len(self.parameters),
            'excluded_parameters': len(self.excluded_params),
            'num_groups': len(hierarchy),
            'num_subgroups': sum(len(subgroups) for subgroups in hierarchy.values()),
            'groups': list(hierarchy.keys())
        }


if __name__ == '__main__':
    # Test the loader
    logging.basicConfig(level=logging.INFO)
    
    loader = ParameterLoader()
    params = loader.load_parameters()
    
    print("\n" + "="*70)
    print("PARAMETER LOADER TEST")
    print("="*70)
    
    summary = loader.get_summary()
    print(f"\nSummary:")
    print(f"  Total parameters: {summary['total_parameters']}")
    print(f"  Excluded: {summary['excluded_parameters']}")
    print(f"  Groups: {summary['num_groups']}")
    print(f"  Subgroups: {summary['num_subgroups']}")
    
    print(f"\nFirst 5 parameters:")
    for i, (name, meta) in enumerate(list(params.items())[:5]):
        print(f"\n  {i+1}. {name}")
        print(f"     Group: {meta['group']}")
        print(f"     Subgroup: {meta['subgroup']}")
        print(f"     Variation: {meta['variation']}")
        if 'rc_pair' in meta:
            print(f"     R-C Pair: {meta['rc_pair']} ({meta['tau_type']})")
    
    print(f"\nExcluded parameters:")
    for exc in loader.excluded_params[:5]:
        print(f"  - {exc['name']}: {exc['reason']}")
    
    print("\n" + "="*70)
    print("✅ Parameter loader test complete!")
    print("="*70 + "\n")
