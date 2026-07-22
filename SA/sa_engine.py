"""
sa_engine.py
============
Module 4: Sensitivity Analysis Engine - Orchestrator
"""

import pandas as pd
import numpy as np
import os
import logging
from typing import Callable, Dict, Optional

try:
    from .constraint_manager import ParameterManager, ConstraintManager
    from .constrained_sampling import generate_constrained_morris_samples, generate_constrained_sobol_samples
    from .hierarchical_analysis import HierarchicalAnalysis
except ImportError:
    from constraint_manager import ParameterManager, ConstraintManager
    from constrained_sampling import generate_constrained_morris_samples, generate_constrained_sobol_samples
    from hierarchical_analysis import HierarchicalAnalysis
from SALib.analyze import morris as ma
from SALib.analyze import sobol as sobol_analyze

logger = logging.getLogger(__name__)


class SensitivityAnalysisEngine:
    """End-to-end SA framework orchestrator."""
    
    def __init__(
        self,
        parameters: Optional[Dict] = None,
        exclude_filter: Optional[list] = None,
        nominal_values: Optional[Dict[str, float]] = None,
        output_dir: Optional[str] = None
    ):
        """
        Initialize SA Engine.
        
        Parameters
        ----------
        parameters : Dict
            Parameter definitions. If None, uses defaults
        exclude_filter : List[str]
            Parameter names to exclude from SA
        nominal_values : Dict[str, float], optional
            Dictionary of nominal parameter values.
        output_dir : str, optional
            Path to the output directory for logs.
        """
        # Setup parameter manager
        self.param_manager = ParameterManager(
            parameters, exclude_filter, output_dir=output_dir
        )
        
        # Setup constraint manager
        self.constraint_manager = ConstraintManager(self.param_manager, nominal_values=nominal_values)

        # Add early warning for missing nominal values if constraints are present
        if self.constraint_manager.rc_pairs and nominal_values is None:
            logger.warning(
                "WARNING: The model includes R-C parameters that require constraints, "
                "but no 'nominal_values' dictionary was provided. This will likely "
                "cause a KeyError later during the sampling process. Please provide "
                "nominal values to the SensitivityAnalysisEngine."
            )
        
        # Setup hierarchical analysis
        self.hierarchical_analysis = HierarchicalAnalysis(
            self.param_manager.param_hierarchy
        )
        
        self.problem = None
        logger.info(f"✅ Engine initialized: {len(self.param_manager.get_filtered_names())} parameters")
    
    def run_morris(
        self,
        model_function: Callable,
        N: int = 50,
        num_levels: int = 4,
        seed: Optional[int] = None
    ) -> Dict:
        """
        Execute Morris sensitivity analysis.
        
        Parameters
        ----------
        model_function : Callable
            Function with signature f(X) -> Y
            X: (N, n_params) parameter samples
            Y: (N,) model outputs
        N : int
            Number of Morris trajectories
        num_levels : int
            Grid levels
        seed : Optional[int]
            Random seed
        
        Returns
        -------
        Dict with keys:
            - 'X': samples
            - 'Y': model outputs
            - 'results': Morris results from SALib
        """
        self.problem = self.param_manager.get_problem_dict()
        
        # Generate samples
        X = generate_constrained_morris_samples(
            self.problem,
            self.constraint_manager,
            N=N,
            num_levels=num_levels,
            seed=seed
        )
        
        # Run model
        logger.info(f"Running {len(X)} Morris simulations...")
        Y = model_function(X)
        
        # Analyze
        Si = ma.analyze(self.problem, X, Y)
        
        logger.info(f"Morris analysis complete")
        return {
            'X': X,
            'Y': Y,
            'results': Si
        }
    
    def run_sobol(
        self,
        model_function: Callable,
        N: int = 1024,
        seed: Optional[int] = None
    ) -> Dict:
        """
        Execute Sobol sensitivity analysis.
        
        FIX #11: ENABLE SECOND-ORDER INDICES
        - Generate Sobol samples using Saltelli scheme (already does this)
        - ENABLE calc_second_order=True in analyzer
        - Validate S2 indices are computed
        
        Parameters
        ----------
        model_function : Callable
            Function with signature f(X) -> Y
        N : int
            Number of samples (will be expanded by Saltelli scheme)
        seed : Optional[int]
            Random seed
        
        Returns
        -------
        Dict with keys:
            - 'X': samples
            - 'Y': model outputs
            - 'results': Sobol results INCLUDING second-order indices
        """
        # Validate problem dict exists
        if self.problem is None:
            self.problem = self.param_manager.get_problem_dict()
        
        if self.problem is None or self.problem.get('num_vars', 0) == 0:
            raise RuntimeError(
                "Problem dict is empty or invalid. "
                "Run run_morris() first or ensure parameters are properly loaded."
            )
        
        # Generate Sobol samples (Saltelli scheme includes S2 calculation)
        X = generate_constrained_sobol_samples(
            self.problem,
            self.constraint_manager,
            N=N,
            seed=seed
        )
        
        # Run model
        logger.info(f"Running {len(X)} Sobol simulations (Saltelli scheme with S2 computation)...")
        Y = model_function(X)
        
        # FIX #11: ENABLE calc_second_order=True
        logger.info("Computing Sobol indices INCLUDING second-order (S2) interactions...")
        Si = sobol_analyze.analyze(
            self.problem,
            Y,
            calc_second_order=True  # FIX: Was missing, now explicit
        )
        
        # Validate S2 was computed
        if isinstance(Si, dict):
            if 'S2' in Si and len(Si['S2']) > 0:
                logger.info(
                    f"✅ Sobol analysis complete with second-order indices. "
                    f"Shape of S2 matrix: {np.array(Si['S2']).shape}"
                )
            else:
                logger.warning(
                    "Sobol analysis completed but S2 (second-order indices) appear empty. "
                    "This may indicate an issue with the Saltelli scheme implementation."
                )
        
        return {
            'X': X,
            'Y': Y,
            'results': Si
        }
    
    def run_hierarchical_aggregation(self, sa_results: Dict) -> Dict:
        """Compute 4-level hierarchical decomposition."""
        hier_results = self.hierarchical_analysis.compute_hierarchical_sensitivity(
            sa_results['results']
        )
        logger.info("Hierarchical aggregation complete")
        return hier_results
    
    def save_results(
        self,
        sa_results: Dict,
        hier_results: Dict,
        output_dir: str = './results_morris_then_sobol'
    ) -> None:
        """Save all outputs."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save constraint summary
        summary = self.constraint_manager.get_constraint_summary()
        summary.to_csv(f"{output_dir}/constraint_summary.csv", index=False)
        
        # Save hierarchical results
        self.hierarchical_analysis.save_hierarchical_results(hier_results, output_dir)
        
        # Save tornado plot
        self.hierarchical_analysis.plot_hierarchical_tornado(hier_results, output_dir)
        
        logger.info(f"✅ Results saved to {output_dir}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    print("✅ SA Engine module ready")
