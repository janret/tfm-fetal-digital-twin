"""
generate_constraint_config.py
=============================
Generate JSON configuration for Sensitivity Analysis.

Steps:
1. Load parameters from CSV via ParameterLoader
2. Parse constraint strings via ConstraintParser
3. Structure data for SA framework
4. Save to sa_constraints_config.json

Author: Biomedical Engineering Team
Date: 2026-01-26
"""

import json
import logging
import copy
from typing import Dict, List, Any

try:
    from .parameter_loader import ParameterLoader
except ImportError:
    from parameter_loader import ParameterLoader
from constraint_parser import ConstraintParser

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def generate_config(output_file: str = 'sa_constraints_config.json'):
    """Generate and save the constraint configuration."""
    
    # 1. Initialize tools
    loader = ParameterLoader('SA_parameters.csv')
    parser = ConstraintParser()
    
    # 2. Load raw parameters
    logger.info("Loading parameters from CSV...")
    raw_params = loader.load_parameters()
    
    # 3. Process parameters
    config_params = {}
    constraint_groups = {
        'symmetry': [],
        'rc_pairs': [],
        'temporal_sum_limit': [],
        'hierarchy': [],
        'sum_equality': [],
        'equality': [],
        'negative_correlation': []
    }
    
    logger.info("Processing constraints...")
    
    for name, meta in raw_params.items():
        # Base config structure
        param_config = {
            'group': meta['group'],
            'subgroup': meta['subgroup'],
            'description': meta['description'],
            'variation': meta['variation'],
            'exclude': meta.get('exclude', False),
            'notes': meta.get('notes', ''),
            'constraints': []
        }
        
        # Add R-C pair info if present (from loader)
        if 'rc_pair' in meta:
            param_config['rc_info'] = {
                'pair': meta['rc_pair'],
                'type': meta['tau_type']
            }
            # Add to global list if not already there (avoid duplicates)
            # Standardize order: R first
            if name.startswith('Parameters.R'):
                constraint_groups['rc_pairs'].append({
                    'R': name,
                    'C': meta['rc_pair'],
                    'type': meta['tau_type']
                })
        
        # Parse text constraints
        if meta.get('constraint_str'):
            parsed_constraints = parser.parse(name, meta['constraint_str'])
            
            for constr in parsed_constraints:
                c_type = constr['type']
                
                # Add to local 'constraints' list? Or global groups?
                # Some constraints are global relationships (symmetry), some are checks
                
                if c_type == 'symmetry':
                    # Global constraint
                    # Check if already added (A-B vs B-A)
                    exists = False
                    for existing in constraint_groups['symmetry']:
                        if (existing['p1'] == constr['target'] and existing['p2'] == constr['counterpart']) or \
                           (existing['p1'] == constr['counterpart'] and existing['p2'] == constr['target']):
                            exists = True
                            break
                    
                    if not exists:
                        constraint_groups['symmetry'].append({
                            'p1': constr['target'],
                            'p2': constr['counterpart'],
                            'tolerance': constr['tolerance_percent']
                        })
                        
                elif c_type == 'temporal_sum_limit':
                     constraint_groups['temporal_sum_limit'].append(constr)
                     
                elif c_type == 'hierarchy':
                    constraint_groups['hierarchy'].append(constr)
                    
                elif c_type == 'sum_equality':
                    constraint_groups['sum_equality'].append(constr)
                
                elif c_type == 'negative_correlation':
                    constraint_groups['negative_correlation'].append({
                        'p1': constr['param1'],
                        'p2': constr['param2']
                    })
                
                # Also store raw constraint info in parameter for reference
                param_config['constraints'].append(constr)

        config_params[name] = param_config

    # 4. Construct final config object
    full_config = {
        'metadata': {
            'generated_from': 'SA_parameters.csv',
            'total_parameters': len(config_params),
            'excluded_count': len(loader.excluded_params)
        },
        'parameters': config_params,
        'global_constraints': constraint_groups
    }
    
    # 5. Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(full_config, f, indent=2)
        
    logger.info(f"✅ Configuration saved to {output_file}")
    logger.info(f"   - {len(config_params)} parameters processed")
    logger.info(f"   - {len(constraint_groups['rc_pairs'])} R-C pairs identified")
    logger.info(f"   - {len(constraint_groups['symmetry'])} symmetry pairs identified")
    
    return full_config

if __name__ == '__main__':
    generate_config()
