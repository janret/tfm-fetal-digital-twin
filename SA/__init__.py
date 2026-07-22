"""
sa_framework
============
Modular Sensitivity Analysis Framework for Cardiovascular Models

Simple, production-ready framework without Excel dependency.
Parameters defined directly in Python.
"""

from .constraint_manager import (
    ParameterManager,
    ConstraintManager,
    get_default_parameters
)

from .constrained_sampling import (
    generate_constrained_morris_samples,
    generate_constrained_sobol_samples,
    apply_constraints_to_samples,
    validate_constrained_samples
)

from .hierarchical_analysis import HierarchicalAnalysis

from .sa_engine import SensitivityAnalysisEngine

__version__ = "1.0.0"
__author__ = "Biomedical Engineering Team"

__all__ = [
    'ParameterManager',
    'ConstraintManager',
    'HierarchicalAnalysis',
    'SensitivityAnalysisEngine',
    'generate_constrained_morris_samples',
    'generate_constrained_sobol_samples',
    'validate_constrained_samples',
]
