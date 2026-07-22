"""
config.py
=========
Centralized configuration for SA workflow.
Automatically detects if running locally or on cluster.

Author: Biomedical Engineering Team
Date: 2026-02-05
"""

import os
import sys
from pathlib import Path

# ============================================================================
# ENVIRONMENT DETECTION
# ============================================================================

def is_cluster():
    """Detect if running on cluster."""
    return (
        'SLURM_JOB_ID' in os.environ or
        'PBS_JOBID' in os.environ or
        os.path.exists('/gpfs') or
        os.path.exists('/home/jregla')
    )

# ============================================================================
# PATH CONFIGURATION
# ============================================================================

if is_cluster():
    # CLUSTER CONFIGURATION (UPF OHPC)
    PROJECT_ROOT = Path('/home/jregla/TFM')
    LIB_PATH = PROJECT_ROOT / 'libcellmlSolver'
    MODEL_PATH = PROJECT_ROOT / 'model_fetal_36' / 'Main.cellml'
    
    # SUNDIALS paths (loaded via module)
    SUNDIALS_INCLUDE = os.environ.get('SUNDIALS_INCLUDE', '/soft/easybuild/x86_64/software/SUNDIALS/6.6.0-foss-2020b/include')
    SUNDIALS_LIB = os.environ.get('SUNDIALS_LIB', '/soft/easybuild/x86_64/software/SUNDIALS/6.6.0-foss-2020b/lib')
    
else:
    # LOCAL CONFIGURATION (MacBook)
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    LIB_PATH = PROJECT_ROOT
    MODEL_PATH = LIB_PATH / 'model_fetal_36' / 'Main.cellml'
    SUNDIALS_INCLUDE = LIB_PATH / 'include'
    SUNDIALS_LIB = LIB_PATH / 'lib'

# ============================================================================
# SA WORKFLOW PATHS
# ============================================================================

SA_DIR = PROJECT_ROOT / 'SA'
CSV_PARAMS = SA_DIR / 'SA_parameters.csv'
CONSTRAINT_CONFIG = SA_DIR / 'sa_constraints_config.json'

# ============================================================================
# VALIDATION
# ============================================================================

def validate_paths():
    """Validate that all required paths exist."""
    required_paths = {
        'PROJECT_ROOT': PROJECT_ROOT,
        'LIB_PATH': LIB_PATH,
        'MODEL_PATH': MODEL_PATH,
        'SA_DIR': SA_DIR,
        'CSV_PARAMS': CSV_PARAMS,
        'CONSTRAINT_CONFIG': CONSTRAINT_CONFIG
    }
    
    missing = []
    for name, path in required_paths.items():
        if not path.exists():
            missing.append(f"  {name}: {path}")
    
    if missing:
        error_msg = "CONFIGURATION ERROR: Missing required paths:\n" + "\n".join(missing)
        raise FileNotFoundError(error_msg)
    
    return True

# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

CONFIG = {
    'is_cluster': is_cluster(),
    'project_root': str(PROJECT_ROOT),
    'lib_path': str(LIB_PATH),
    'model_path': str(MODEL_PATH),
    'sundials_include': str(SUNDIALS_INCLUDE),
    'sundials_lib': str(SUNDIALS_LIB),
    'sa_dir': str(SA_DIR),
    'csv_params': str(CSV_PARAMS),
    'constraint_config': str(CONSTRAINT_CONFIG)
}

if __name__ == '__main__':
    import json
    print("=" * 60)
    print("CONFIGURATION VALIDATION")
    print("=" * 60)
    print(f"\nEnvironment: {'CLUSTER' if is_cluster() else 'LOCAL'}")
    print(f"\nConfiguration:")
    print(json.dumps(CONFIG, indent=2))
    
    print(f"\nValidating paths...")
    try:
        validate_paths()
        print("All paths validated successfully!")
    except FileNotFoundError as e:
        print(f"Validation failed:\n{e}")
        sys.exit(1)
    
    print("=" * 60)
