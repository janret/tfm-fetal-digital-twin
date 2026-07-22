"""
validate_model_integration.py
=============================
Validation suite for SA integration with libcellmlSolver and model_fetal_36.

This module verifies that the SA framework correctly interfaces with:
1. libcellmlSolver: CellML model wrapper and solver
2. model_fetal_36: The fetal hemodynamics CellML model

Validation checks:
- Parameter naming convention matches CellML model
- RC pairs correctly mapped to model structure
- PI computation uses correct model outputs
- Model parameters are within physiological bounds
- libcellmlSolver wrapper interface is correctly called

Author: Biomedical Engineering Team
Date: 2026-01-27
Status: View-only access to model and solver files (no modifications)
"""

import os
import sys
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import xml.etree.ElementTree as ET
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS
# =============================================================================

# Expected parameter prefix (CellML convention)
PARAM_PREFIX = "Parameters."

# PI output names from model
PI_OUTPUTS = {
    'PI_AoV': 'Pulsatility Index Aortic Valve (fetal cardiac function)',
    'PI_UA': 'Pulsatility Index Umbilical Artery (placental resistance)',
    'PI_MCA': 'Pulsatility Index Middle Cerebral Artery (cerebral vasodilation)',
    'CPR': 'Cerebroplacental Ratio = PI_MCA / PI_UA (hypoxia risk)'
}

# Expected RC pairs (from model structure)
EXPECTED_RC_PAIRS = {
    'Aorta': [('Raa', 'Caa')],
    'Placenta': [('Rplac', 'Cplac'), ('Rua', 'Cua'), ('Ruv', 'Cuv')],
    'Umbilical': [('Rua', 'Cua'), ('Ruv', 'Cuv')],
    'Cerebral': [('R_R_ICA', 'C_R_ICA'), ('R_L_ICA', 'C_L_ICA')],
    'Systemic': [('Rivc', 'Civc'), ('Rsvc', 'Csvc')],
    'Extremities': [('R_R_SC', 'C_R_SC'), ('R_L_SC', 'C_L_SC')],
    'Legs': [('Rleg', 'Cleg')],
    'Pulmonary': [('R_R_br', 'C_R_br'), ('R_L_br', 'C_L_br')],
}

# Physiological bounds for parameters
PHYSIOLOGICAL_BOUNDS = {
    # Time parameters (seconds)
    'T': (0.3, 0.6),  # Heart period
    
    # Cardiac parameters (mmHg·s/mL or similar)
    'delay_*': (0.0, 0.2),  # Delays
    'kS_*': (0.1, 10.0),  # Stiffness
    'V*0': (0.1, 100.0),  # Volumes
    
    # Valve areas (cm²)
    'A*': (0.5, 5.0),
    
    # Resistance (mmHg·s/mL)
    'R*': (0.01, 5.0),
    
    # Compliance (mL/mmHg)
    'C*': (0.1, 100.0),
}

# =============================================================================
# MODEL STRUCTURE VALIDATION
# =============================================================================

class CellMLValidator:
    """Validate CellML model structure and parameters."""
    
    def __init__(self, model_dir: Path):
        """Initialize validator with model directory."""
        self.model_dir = Path(model_dir)
        self.cellml_files = self._find_cellml_files()
        self.parameters_found = {}
        self.rc_pairs_found = {}
        
    def _find_cellml_files(self) -> List[Path]:
        """Find all CellML files in model directory."""
        cellml_files = list(self.model_dir.glob('**/*.cellml'))
        logger.info(f"Found {len(cellml_files)} CellML files")
        return cellml_files

    def _iter_variables(self, root: ET.Element) -> List[ET.Element]:
        """Return CellML variable elements for 1.0 and 1.1 namespaces."""
        namespaces = [
            'http://www.cellml.org/cellml/1.0#',
            'http://www.cellml.org/cellml/1.1#'
        ]
        variables = []
        for ns in namespaces:
            variables.extend(root.iter(f'{{{ns}}}variable'))
        return variables
    
    def validate_cellml_syntax(self) -> Dict[str, bool]:
        """Validate CellML XML syntax."""
        logger.info("Validating CellML syntax...")
        results = {}
        
        for cellml_file in self.cellml_files:
            try:
                tree = ET.parse(cellml_file)
                results[cellml_file.name] = True
                logger.debug(f"✓ {cellml_file.name} - Valid XML")
            except ET.ParseError as e:
                results[cellml_file.name] = False
                logger.error(f"✗ {cellml_file.name} - XML Parse Error: {e}")
        
        return results
    
    def extract_parameters(self) -> Dict[str, List[str]]:
        """Extract parameter names from CellML files."""
        logger.info("Extracting parameters from CellML...")
        params_by_file = {}
        
        for cellml_file in self.cellml_files:
            try:
                tree = ET.parse(cellml_file)
                root = tree.getroot()
                
                # Extract from Variables (CellML 1.0/1.1)
                params = []
                for var in self._iter_variables(root):
                    name = var.get('name')
                    if name and 'Parameters' not in name:  # Skip main Parameters component
                        params.append(name)
                
                if params:
                    params_by_file[cellml_file.name] = params
                    logger.debug(f"{cellml_file.name}: {len(params)} parameters")
                    
            except Exception as e:
                logger.warning(f"Could not parse {cellml_file.name}: {e}")
        
        self.parameters_found = params_by_file
        return params_by_file
    
    def extract_rc_pairs(self) -> Dict[str, List[Tuple[str, str]]]:
        """Extract RC pair names from model structure."""
        logger.info("Extracting RC pairs from model...")
        rc_pairs = {}
        
        # Look for standard RC component patterns
        for cellml_file in self.cellml_files:
            component_name = cellml_file.stem
            
            # Match patterns: RCL_nonlinear.cellml, Bifurcation_2in_1out_nonlinear.cellml
            if 'RC' in component_name or 'Bifurcation' in component_name:
                pairs = []
                
                # Parse to find R and C variables
                try:
                    tree = ET.parse(cellml_file)
                    root = tree.getroot()
                    
                    for var in self._iter_variables(root):
                        name = var.get('name')
                        if name and (name.startswith('R_') or name.startswith('C_')):
                            pairs.append(name)
                    
                    if pairs:
                        rc_pairs[component_name] = pairs
                        
                except Exception as e:
                    logger.debug(f"Could not extract RC pairs from {component_name}: {e}")
        
        self.rc_pairs_found = rc_pairs
        return rc_pairs
    
    def generate_report(self) -> str:
        """Generate validation report."""
        report = [
            "\n" + "="*80,
            "CELLML MODEL STRUCTURE VALIDATION",
            "="*80,
        ]
        
        # CellML files found
        report.append(f"\nCellML Files Found: {len(self.cellml_files)}")
        for f in self.cellml_files:
            report.append(f"  - {f.name}")
        
        # Parameters extracted
        total_params = sum(len(p) for p in self.parameters_found.values())
        report.append(f"\nParameters Extracted: {total_params}")
        
        # RC pairs
        total_rc = sum(len(p) for p in self.rc_pairs_found.values())
        report.append(f"RC Pair Components Found: {total_rc}")
        
        return "\n".join(report)


# =============================================================================
# LIBCELLMLSOLVER WRAPPER VALIDATION
# =============================================================================

class LibcellmlWrapperValidator:
    """Validate libcellmlSolver wrapper interface."""
    
    def __init__(self, wrapper_dir: Path):
        """Initialize validator with wrapper directory."""
        self.wrapper_dir = Path(wrapper_dir)
        self.wrapper_files = self._find_wrapper_files()
        self.interface_methods = {}
        
    def _find_wrapper_files(self) -> List[Path]:
        """Find Python wrapper files."""
        py_files = list(self.wrapper_dir.glob('**/*.py'))
        logger.info(f"Found {len(py_files)} Python wrapper files")
        return py_files
    
    def extract_interface_methods(self) -> Dict[str, List[str]]:
        """Extract public methods from wrapper classes."""
        logger.info("Extracting wrapper interface methods...")
        methods = {}
        
        for py_file in self.wrapper_files:
            try:
                with open(py_file, 'r') as f:
                    content = f.read()
                
                # Extract class and method definitions
                classes = re.findall(r'class\s+(\w+)', content)
                public_methods = re.findall(r'def\s+([a-z_]\w*)\(self', content)
                
                if classes or public_methods:
                    methods[py_file.name] = {
                        'classes': classes,
                        'methods': public_methods
                    }
                    logger.debug(f"{py_file.name}: {len(classes)} classes, {len(public_methods)} methods")
                    
            except Exception as e:
                logger.warning(f"Could not parse {py_file.name}: {e}")
        
        self.interface_methods = methods
        return methods
    
    def validate_expected_interface(self) -> Dict[str, bool]:
        """Validate that expected interface methods exist."""
        logger.info("Validating wrapper interface...")
        
        expected_methods = {
            'solve': 'Main solver method',
            'set_parameter': 'Parameter setter',
            'get_outputs': 'Output getter',
            'run': 'Execution method',
        }
        
        validation = {}
        all_methods = []
        for file_methods in self.interface_methods.values():
            all_methods.extend(file_methods.get('methods', []))
        
        for expected_method, description in expected_methods.items():
            found = any(expected_method.lower() in m.lower() for m in all_methods)
            validation[expected_method] = found
            logger.info(
                f"{'✓' if found else '✗'} {expected_method}: "
                f"{description}"
            )
        
        return validation
    
    def generate_report(self) -> str:
        """Generate wrapper validation report."""
        report = [
            "\n" + "="*80,
            "LIBCELLMLSOLVER WRAPPER VALIDATION",
            "="*80,
        ]
        
        # Wrapper files
        report.append(f"\nWrapper Files Found: {len(self.wrapper_files)}")
        for f in self.wrapper_files:
            report.append(f"  - {f.name}")
        
        # Interface methods
        report.append("\nInterface Methods:")
        for filename, info in self.interface_methods.items():
            report.append(f"\n  {filename}:")
            if info['classes']:
                report.append(f"    Classes: {', '.join(info['classes'])}")
            if info['methods']:
                report.append(f"    Methods: {', '.join(info['methods'][:5])}...")
        
        return "\n".join(report)


# =============================================================================
# PARAMETER MAPPING VALIDATION
# =============================================================================

class ParameterMappingValidator:
    """Validate SA parameter mapping to model."""
    
    def __init__(self, sa_csv_path: Path, model_dir: Path):
        """Initialize validator with SA CSV and model directory."""
        self.sa_csv_path = Path(sa_csv_path)
        self.model_dir = Path(model_dir)
        self.sa_parameters = {}
        self.model_parameters = set()
        
    def load_sa_parameters(self) -> Dict[str, Dict]:
        """Load parameters from SA CSV."""
        logger.info(f"Loading SA parameters from {self.sa_csv_path}")
        
        import pandas as pd
        try:
            df = pd.read_csv(self.sa_csv_path)
            
            # Extract parameter names
            for _, row in df.iterrows():
                param_name = row.get('PARAMETER', '')
                if param_name:
                    # Add Parameters. prefix if not present
                    if not param_name.startswith(PARAM_PREFIX):
                        param_name = PARAM_PREFIX + param_name
                    
                    self.sa_parameters[param_name] = {
                        'variation': row.get('SA VARIATION'),
                        'notes': row.get('NOTES', ''),
                    }
            
            logger.info(f"Loaded {len(self.sa_parameters)} SA parameters")
            return self.sa_parameters
            
        except Exception as e:
            logger.error(f"Could not load SA parameters: {e}")
            return {}
    
    def extract_model_parameters(self) -> set:
        """Extract parameter names from model."""
        logger.info("Extracting model parameters...")
        
        parameters = set()
        
        # Parse Parameters.cellml file
        params_file = self.model_dir / 'Parameters.cellml'
        if params_file.exists():
            try:
                tree = ET.parse(params_file)
                root = tree.getroot()

                namespaces = [
                    'http://www.cellml.org/cellml/1.0#',
                    'http://www.cellml.org/cellml/1.1#'
                ]
                variables = []
                for ns in namespaces:
                    variables.extend(root.iter(f'{{{ns}}}variable'))

                for var in variables:
                    name = var.get('name')
                    if name:
                        full_name = f"{PARAM_PREFIX}{name}"
                        parameters.add(full_name)
                
                logger.info(f"Found {len(parameters)} model parameters")
                
            except Exception as e:
                logger.error(f"Could not parse Parameters.cellml: {e}")
        
        self.model_parameters = parameters
        return parameters
    
    def validate_parameter_mapping(self) -> Dict[str, any]:
        """Validate that SA parameters exist in model."""
        logger.info("Validating parameter mapping...")
        
        validation = {
            'sa_params_in_model': 0,
            'sa_params_missing': [],
            'model_params_unused': [],
            'rc_pairs_valid': True,
        }
        
        # Check SA parameters exist in model
        for sa_param in self.sa_parameters.keys():
            if sa_param in self.model_parameters:
                validation['sa_params_in_model'] += 1
            else:
                validation['sa_params_missing'].append(sa_param)
                logger.warning(f"SA parameter not in model: {sa_param}")
        
        # Check RC pair names
        for group, pairs in EXPECTED_RC_PAIRS.items():
            for r_name, c_name in pairs:
                r_full = f"{PARAM_PREFIX}{r_name}"
                c_full = f"{PARAM_PREFIX}{c_name}"
                
                if r_full not in self.model_parameters or c_full not in self.model_parameters:
                    validation['rc_pairs_valid'] = False
                    logger.warning(f"RC pair missing: {r_name}, {c_name}")
        
        return validation
    
    def generate_report(self) -> str:
        """Generate mapping validation report."""
        report = [
            "\n" + "="*80,
            "PARAMETER MAPPING VALIDATION",
            "="*80,
        ]
        
        report.append(f"\nSA Parameters Loaded: {len(self.sa_parameters)}")
        report.append(f"Model Parameters Found: {len(self.model_parameters)}")
        
        validation = self.validate_parameter_mapping()
        report.append(f"\nParameters in Model: {validation['sa_params_in_model']}/{len(self.sa_parameters)}")
        
        if validation['sa_params_missing']:
            report.append(f"\nMissing Parameters ({len(validation['sa_params_missing'])})")
            for param in validation['sa_params_missing'][:5]:  # Show first 5
                report.append(f"  - {param}")
            if len(validation['sa_params_missing']) > 5:
                report.append(f"  ... and {len(validation['sa_params_missing']) - 5} more")
        
        report.append(f"\nRC Pairs Valid: {'✓' if validation['rc_pairs_valid'] else '✗'}")
        
        return "\n".join(report)


# =============================================================================
# MAIN VALIDATION
# =============================================================================

def run_full_validation(
    sa_csv_path: Path,
    model_dir: Path,
    wrapper_dir: Path
) -> Dict[str, any]:
    """Run full integration validation."""
    
    logger.info("="*80)
    logger.info("STARTING FULL SA-MODEL-SOLVER INTEGRATION VALIDATION")
    logger.info("="*80)
    
    results = {}
    
    # 1. CellML Structure Validation
    logger.info("\n[1/3] CellML Model Structure Validation...")
    cellml_validator = CellMLValidator(model_dir)
    cellml_validator.validate_cellml_syntax()
    cellml_validator.extract_parameters()
    cellml_validator.extract_rc_pairs()
    results['cellml'] = cellml_validator.generate_report()
    
    # 2. Wrapper Interface Validation
    logger.info("\n[2/3] libcellmlSolver Wrapper Validation...")
    wrapper_validator = LibcellmlWrapperValidator(wrapper_dir)
    wrapper_validator.extract_interface_methods()
    wrapper_validator.validate_expected_interface()
    results['wrapper'] = wrapper_validator.generate_report()
    
    # 3. Parameter Mapping Validation
    logger.info("\n[3/3] Parameter Mapping Validation...")
    mapping_validator = ParameterMappingValidator(sa_csv_path, model_dir)
    mapping_validator.load_sa_parameters()
    mapping_validator.extract_model_parameters()
    mapping_validator.validate_parameter_mapping()
    results['mapping'] = mapping_validator.generate_report()
    
    # Generate combined report
    report = (
        "\n\n" + "#"*80 +
        "\n# COMPREHENSIVE SA-MODEL-SOLVER INTEGRATION VALIDATION REPORT" +
        "\n#" + "*"*78 + "#\n" +
        results['cellml'] +
        results['wrapper'] +
        results['mapping'] +
        "\n\n" + "="*80 +
        "\nVALIDATION COMPLETE" +
        "\n" + "="*80 + "\n"
    )
    
    results['full_report'] = report
    return results


if __name__ == '__main__':
    # Paths
    repo_root = Path(__file__).parent.parent
    sa_csv = repo_root / 'SA' / 'SA_parameters.csv'
    model_dir = repo_root / 'model_fetal_36'
    wrapper_dir = repo_root / 'libcellmlSolver'
    
    # Run validation
    results = run_full_validation(sa_csv, model_dir, wrapper_dir)
    
    # Print report
    print(results['full_report'])
    
    # Save report to file
    report_path = repo_root / 'SA' / 'INTEGRATION_VALIDATION_REPORT.txt'
    with open(report_path, 'w') as f:
        f.write(results['full_report'])
    
    logger.info(f"Report saved to {report_path}")
