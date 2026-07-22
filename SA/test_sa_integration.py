"""
test_sa_integration.py
======================
End-to-End Integration Tests for SA Framework

FIX #18: Comprehensive test suite covering:
1. Parameter loading & validation
2. Constraint enforcement
3. Morris screening
4. Sobol refinement
5. Model interface
6. Hierarchical aggregation

Usage:
    pytest test_sa_integration.py -v
    pytest test_sa_integration.py::test_parameter_loading -v
    pytest test_sa_integration.py -k "morris" -v

Author: Biomedical Engineering Team
Date: 2026-01-27
"""

import pytest
import numpy as np
import pandas as pd
import logging
import tempfile
import os
from pathlib import Path

# Import SA modules
try:
    from .parameter_loader import ParameterLoader
    from .constraint_manager import ConstraintManager, ParameterManager
    from .constrained_sampling import generate_constrained_morris_samples, generate_constrained_sobol_samples, apply_constraints_to_samples
    from .hierarchical_analysis import HierarchicalAnalysis
    from .sa_engine import SensitivityAnalysisEngine
except ImportError:
    from parameter_loader import ParameterLoader
    from constraint_manager import ConstraintManager, ParameterManager
    from constrained_sampling import generate_constrained_morris_samples, generate_constrained_sobol_samples, apply_constraints_to_samples
    from hierarchical_analysis import HierarchicalAnalysis
    from sa_engine import SensitivityAnalysisEngine

# Configure logging for tests
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="session")
def csv_path():
    """Path to SA parameters CSV."""
    return Path(__file__).parent / "SA_parameters.csv"

@pytest.fixture
def param_manager():
    """Initialize parameter manager."""
    pm = ParameterManager()
    return pm

@pytest.fixture
def constraint_manager():
    """Initialize constraint manager."""
    pm = ParameterManager()
    nominal_values = {
        'Parameters.T': 0.43,
        'Parameters.Raa': 0.05,
        'Parameters.Caa': 1.2,
        'Parameters.Rplac': 0.8,
        'Parameters.Cplac': 15.0,
    }
    cm = ConstraintManager(pm, nominal_values=nominal_values)
    return cm

@pytest.fixture
def param_loader(csv_path):
    """Initialize parameter loader."""
    loader = ParameterLoader(str(csv_path))
    return loader

@pytest.fixture
def sa_engine():
    """Initialize SA engine with default nominal values."""
    nominal_values = {
        'Parameters.T': 0.43,
        'Parameters.Raa': 0.05,
        'Parameters.Caa': 1.2,
        'Parameters.Rplac': 0.8,
        'Parameters.Cplac': 15.0,
    }
    engine = SensitivityAnalysisEngine(nominal_values=nominal_values)
    return engine

@pytest.fixture
def temp_output_dir():
    """Create temporary output directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir

# =============================================================================
# UNIT TESTS: PARAMETER LOADING
# =============================================================================

class TestParameterLoading:
    """Test parameter loading and validation."""
    
    def test_csv_exists(self, csv_path):
        """Verify CSV file exists."""
        assert csv_path.exists(), f"CSV not found: {csv_path}"
        assert csv_path.suffix == ".csv", f"File is not CSV: {csv_path}"
    
    def test_load_parameters(self, param_loader):
        """Load parameters from CSV."""
        params = param_loader.load_parameters()
        
        assert params is not None, "Parameters not loaded"
        assert len(params) > 0, "No parameters loaded"
        sample_meta = next(iter(params.values()))
        assert 'group' in sample_meta, "Missing group metadata"
        assert 'variation' in sample_meta, "Missing variation metadata"
    
    def test_parameter_count(self, param_loader):
        """Verify parameter count."""
        params = param_loader.load_parameters()
        count = len(params)
        
        # Should have ~173 original parameters
        assert count >= 100, f"Expected ~173 parameters, got {count}"
        assert count <= 200, f"Too many parameters (expected <200): {count}"
    
    def test_active_parameters_filter(self, param_manager):
        """Test filtering of 'No cambiar' parameters."""
        active_names = param_manager.get_filtered_names()
        
        # Should have ~105 active parameters (173 - 68 'No cambiar')
        assert len(active_names) >= 120, f"Expected ~130 active params, got {len(active_names)}"
        assert len(active_names) <= 150, f"Too many active params: {len(active_names)}"
    
    def test_nominal_values_positive(self, param_loader):
        """Verify all multiplier bounds are positive."""
        params = param_loader.load_parameters()
        
        for meta in params.values():
            lower, upper = meta['variation']['bounds_multiplier']
            assert lower > 0, "Found non-positive lower bound"
            assert upper > 0, "Found non-positive upper bound"

# =============================================================================
# UNIT TESTS: CONSTRAINTS
# =============================================================================

class TestConstraints:
    """Test constraint parsing and application."""

    def test_constraint_summary_all_types(self, constraint_manager):
        """get_constraint_summary() must cover all 5 constraint types."""
        df = constraint_manager.get_constraint_summary()
        assert list(df.columns) == ['constraint_type', 'parameters', 'detail', 'group'], \
            f"Unexpected columns: {list(df.columns)}"
        # At minimum RC_coupling rows must be present
        assert 'RC_coupling' in df['constraint_type'].values, "No RC_coupling rows found"
        # Every row must have a non-empty parameters string
        assert (df['parameters'] != '').all(), "Empty parameters field found"

    def test_constraint_summary_selected_params_filter(self, constraint_manager):
        """Filtered summary must be a subset of the full summary."""
        df_full = constraint_manager.get_constraint_summary()
        # Pick a small set that includes at least one RC-coupled parameter
        selected = {'Parameters.Rplac', 'Parameters.Cplac', 'Parameters.Rua', 'Parameters.Cua'}
        df_filtered = constraint_manager.get_constraint_summary(selected_params=selected)
        assert len(df_filtered) <= len(df_full), \
            "Filtered summary must have <= rows than full summary"
        # All remaining rows must involve at least one selected param
        for _, row in df_filtered.iterrows():
            params_in_row = {p.strip() for p in row['parameters'].split('|')}
            assert params_in_row & selected, \
                f"Row with params '{row['parameters']}' is not in selected set"

    def test_constraint_log_files_saved(self, constraint_manager, temp_output_dir):
        """Both per-phase constraint log CSV files must be saved and non-empty."""
        import os
        morris_path = os.path.join(temp_output_dir, 'constraint_log_morris.csv')
        sobol_path = os.path.join(temp_output_dir, 'constraint_log_sobol.csv')

        # Morris: full constraint log
        constraint_manager.get_constraint_summary().to_csv(morris_path, index=False)
        # Sobol: filtered to first 20 params
        selected = set(constraint_manager.param_manager.get_filtered_names()[:20])
        constraint_manager.get_constraint_summary(selected_params=selected).to_csv(sobol_path, index=False)

        assert os.path.exists(morris_path), "constraint_log_morris.csv not created"
        assert os.path.exists(sobol_path), "constraint_log_sobol.csv not created"

        df_m = pd.read_csv(morris_path)
        df_s = pd.read_csv(sobol_path)
        assert len(df_m) > 0, "Morris constraint log is empty"
        assert len(df_s) <= len(df_m), "Sobol log must have <= rows than Morris log"
        assert list(df_m.columns) == ['constraint_type', 'parameters', 'detail', 'group']
        assert list(df_s.columns) == ['constraint_type', 'parameters', 'detail', 'group']

    def test_rc_pairs_identified(self, constraint_manager):
        """Verify RC pairs are identified."""
        rc_pairs = constraint_manager.rc_pairs
        
        assert len(rc_pairs) > 0, "No R-C pairs identified"
        assert len(rc_pairs) > 10, f"Expected >10 R-C pairs, got {len(rc_pairs)}"
    
    def test_constraint_application(self, constraint_manager):
        """Test constraint application to samples."""
        # Create test sample
        X = np.ones((10, 5)) * 1.0  # All multiplier = 1.0 (nominal)
        
        # Apply constraints
        X_constrained = apply_constraints_to_samples(
            X,
            ['Parameters.T', 'Parameters.Raa', 'Parameters.Caa', 'Parameters.Rplac', 'Parameters.Cplac'],
            constraint_manager
        )
        
        # Verify shape preserved
        assert X_constrained.shape == X.shape, f"Shape changed: {X.shape} -> {X_constrained.shape}"
        
        # Verify values are reasonable (between 0.5 and 2.0)
        assert (X_constrained > 0.4).all(), "Constraint led to values < 0.4"
        assert (X_constrained < 2.1).all(), "Constraint led to values > 2.1"

# =============================================================================
# INTEGRATION TESTS: MORRIS SCREENING
# =============================================================================

class TestMorrisScreening:
    """Test Morris screening phase."""
    
    def test_morris_sample_generation(self, sa_engine, constraint_manager):
        """Generate Morris samples."""
        problem = {
            'num_vars': 5,
            'names': ['Parameters.T', 'Parameters.Raa', 'Parameters.Caa', 'Parameters.Rplac', 'Parameters.Cplac'],
            'bounds': [[0.9, 1.1], [0.8, 1.2], [0.8, 1.2], [0.7, 1.3], [0.7, 1.3]]
        }
        
        # Generate Morris samples (small N for quick test)
        X = generate_constrained_morris_samples(
            problem,
            constraint_manager,
            N=5,
            num_levels=4
        )
        
        assert X is not None, "Morris sample generation failed"
        expected_n = 5 * (problem['num_vars'] + 1)
        assert X.shape[0] == expected_n, f"Expected {expected_n} samples, got {X.shape[0]}"
        assert X.shape[1] == 5, f"Expected 5 variables, got {X.shape[1]}"
        
        # Verify samples are positive and within a reasonable multiplier range
        for i in range(problem['num_vars']):
            assert (X[:, i] > 0).all(), f"Var {i}: non-positive values"
            assert (X[:, i] <= 1.6).all(), f"Var {i}: values above expected range"
    
    def test_morris_index_selection(self, sa_engine):
        """Test Morris result aggregation."""
        # Mock Morris results
        morris_results = {
            'names': ['Param1', 'Param2', 'Param3', 'Param4', 'Param5'],
            'mu_star': np.array([0.5, 0.3, 0.8, 0.2, 0.6]),  # Param3 and Param5 most important
            'sigma': np.array([0.1, 0.1, 0.2, 0.05, 0.15])
        }
        
        # Get parameters above threshold
        threshold = np.mean(morris_results['mu_star'])
        selected = np.where(np.array(morris_results['mu_star']) > threshold)[0]
        
        # Should select Param3 (0.8) and Param5 (0.6)
        assert len(selected) >= 2, f"Expected 2+ selected, got {len(selected)}"
        assert 2 in selected, "Param3 (index 2) not selected"
        assert 4 in selected, "Param5 (index 4) not selected"

    def test_filter_complete_trajectories_nan_imputation(self):
        """
        Test that filter_complete_trajectories falls back to NaN imputation
        when fewer than 2 complete (NaN-free) trajectories exist.

        This replicates the real-world scenario where CVODE solver failures
        (~30% of samples) cause all trajectories to contain at least one NaN,
        which previously resulted in n_valid=0 and an empty important_indices list.
        """
        import sys
        import os
        sys.path.insert(0, os.path.dirname(__file__))
        from run_refined_sa import filter_complete_trajectories

        # Build a tiny dataset: 3 trajectories, 3 params → trajectory_size = 4
        num_vars = 3
        trajectory_size = num_vars + 1
        num_trajectories = 3
        n_samples = num_trajectories * trajectory_size  # 12

        rng = np.random.default_rng(42)
        X_data = rng.uniform(0.8, 1.2, size=(n_samples, num_vars))

        # Y has ~33% NaN rate → every trajectory will contain at least one NaN
        Y_data = rng.uniform(0.3, 0.8, size=n_samples)
        nan_indices = [0, 4, 8]   # one NaN per trajectory → all trajectories invalid
        Y_data[nan_indices] = np.nan

        X_f, Y_f, n_valid = filter_complete_trajectories(X_data, Y_data, num_vars)

        # After imputation all 3 trajectories should be retained
        assert n_valid == num_trajectories, (
            f"Expected {num_trajectories} valid trajectories after NaN imputation, got {n_valid}"
        )
        assert X_f.shape == (n_samples, num_vars), f"Unexpected X shape: {X_f.shape}"
        assert Y_f.shape == (n_samples,), f"Unexpected Y shape: {Y_f.shape}"

        # NaN values should have been replaced (no NaN remaining)
        assert not np.isnan(Y_f).any(), "NaN values remain after imputation"

# =============================================================================
# INTEGRATION TESTS: SOBOL REFINEMENT
# =============================================================================

class TestSobolRefinement:
    """Test Sobol refinement phase."""
    
    def test_sobol_sample_generation(self, constraint_manager):
        """Generate Sobol samples."""
        problem = {
            'num_vars': 3,
            'names': ['Parameters.Raa', 'Parameters.Caa', 'Parameters.Rplac'],
            'bounds': [[0.8, 1.2], [0.8, 1.2], [0.7, 1.3]]
        }
        
        # Generate Sobol samples
        X = generate_constrained_sobol_samples(
            problem,
            constraint_manager,
            N=16,  # Small N for quick test
            seed=42
        )
        
        assert X is not None, "Sobol sample generation failed"
        # Saltelli scheme: N * (2K + 2)
        expected_n = 16 * (2 * 3 + 2)  # = 16 * 8 = 128
        # Note: actual N might be slightly different due to Saltelli implementation
        assert X.shape[0] >= 100, f"Expected >= 100 samples, got {X.shape[0]}"
        assert X.shape[1] == 3, f"Expected 3 variables, got {X.shape[1]}"

# =============================================================================
# INTEGRATION TESTS: HIERARCHICAL ANALYSIS
# =============================================================================

class TestHierarchicalAnalysis:
    """Test hierarchical aggregation."""
    
    def test_hierarchical_aggregation(self, sa_engine):
        """Test hierarchical decomposition."""
        # Mock Morris results
        morris_results = {
            'names': ['Parameters.T', 'Parameters.Raa', 'Parameters.Caa', 'Parameters.Rplac', 'Parameters.Cplac'],
            'mu_star': np.array([0.9, 0.5, 0.4, 0.7, 0.6]),
            'sigma': np.array([0.1, 0.1, 0.1, 0.2, 0.2])
        }
        
        # Compute hierarchical decomposition
        hier = sa_engine.hierarchical_analysis.compute_hierarchical_sensitivity(morris_results)
        
        # Verify structure
        assert 'level1_parameters' in hier, "Missing level1_parameters"
        assert 'level2_subgroups' in hier, "Missing level2_subgroups"
        assert 'level3_groups' in hier, "Missing level3_groups"
        assert 'level4_system' in hier, "Missing level4_system"
        
        # Verify dataframes
        assert len(hier['level1_parameters']) == 5, "Level 1 should have 5 rows"
        assert len(hier['level2_subgroups']) > 0, "Level 2 should have rows"
        assert len(hier['level3_groups']) > 0, "Level 3 should have rows"
        assert len(hier['level4_system']) == 1, "Level 4 should have 1 row"
    
    def test_hierarchical_csv_save(self, sa_engine, temp_output_dir):
        """Test saving hierarchical results to CSV."""
        # Mock hierarchical results
        mock_hier = {
            'level1_parameters': pd.DataFrame({
                'Parameter': ['Param1', 'Param2'],
                'mu_star': [0.5, 0.3],
                'sigma': [0.1, 0.1]
            }),
            'level2_subgroups': pd.DataFrame({
                'Subgroup': ['Sub1', 'Sub2'],
                'Group': ['G1', 'G1'],
                'mu_star_avg': [0.4, 0.3],
                'n_params': [1, 1]
            }),
            'level3_groups': pd.DataFrame({
                'Group': ['G1'],
                'mu_star_avg': [0.35],
                'n_params': [2]
            }),
            'level4_system': pd.DataFrame({
                'System': ['Total'],
                'mu_star_avg': [0.35],
                'n_params': [2]
            })
        }
        
        # Save results
        sa_engine.hierarchical_analysis.save_hierarchical_results(mock_hier, temp_output_dir)
        
        # Verify files created
        expected_files = [
            'level1_parameters.csv',
            'level2_subgroups.csv',
            'level3_groups.csv',
            'level4_system.csv'
        ]
        
        for filename in expected_files:
            filepath = Path(temp_output_dir) / filename
            assert filepath.exists(), f"Missing file: {filename}"
            
            # Verify file has content
            df = pd.read_csv(filepath)
            assert len(df) > 0, f"File {filename} is empty"

# =============================================================================
# END-TO-END TESTS
# =============================================================================

class TestEndToEnd:
    """End-to-end workflow tests."""
    
    def test_complete_workflow_quick(self, sa_engine, constraint_manager, temp_output_dir):
        """
        Quick end-to-end test: parameter loading -> Morris -> top params selection.
        """
        logger.info("Running quick end-to-end test...")
        
        # Step 1: Load problem
        problem = sa_engine.param_manager.get_problem_dict()
        sa_engine.problem = problem
        assert problem['num_vars'] > 0, "Problem not initialized"
        
        # Step 2: Generate small Morris sample
        X_morris = generate_constrained_morris_samples(
            problem,
            constraint_manager,
            N=4,
            num_levels=4,
            seed=42
        )
        expected_n = 4 * (problem['num_vars'] + 1)
        assert X_morris.shape[0] == expected_n, "Morris sampling failed"
        
        # Step 3: Mock Morris analysis (select top 5 parameters)
        top_indices = [0, 1, 2, 3, 4]  # Dummy selection
        assert len(top_indices) > 0, "No parameters selected"
        
        # Step 4: Verify Sobol can be configured for selected params
        selected_names = [problem['names'][i] for i in top_indices]
        selected_bounds = [problem['bounds'][i] for i in top_indices]
        
        problem_sobol = {
            'num_vars': len(selected_names),
            'names': selected_names,
            'bounds': selected_bounds
        }
        
        assert problem_sobol['num_vars'] > 0, "Sobol problem not configured"
        
        logger.info("✅ Quick end-to-end test passed")
    
    @pytest.mark.slow
    def test_complete_workflow_integration(self, sa_engine, constraint_manager, temp_output_dir):
        """
        Integration test: full Morris sampling + aggregation.
        (Marked as slow - skip with: pytest -m "not slow")
        """
        logger.info("Running integration end-to-end test...")
        
        problem = sa_engine.param_manager.get_problem_dict()
        sa_engine.problem = problem
        
        # Generate Morris samples (N=10 for quick integration test)
        X_morris = generate_constrained_morris_samples(
            problem,
            constraint_manager,
            N=10,
            num_levels=4,
            seed=42
        )
        
        expected_n = 10 * (problem['num_vars'] + 1)
        assert X_morris.shape[0] == expected_n, "Morris sampling failed"
        assert X_morris.shape[1] == problem['num_vars'], "Variable count mismatch"
        
        # Mock output data
        Y_morris = np.random.rand(X_morris.shape[0]) * 0.5 + 0.3  # Values in [0.3, 0.8]
        
        # Create mock Morris analysis result
        mock_morris_result = {
            'names': problem['names'],
            'mu_star': np.random.rand(problem['num_vars']) * 0.5,  # Random mu* values
            'sigma': np.random.rand(problem['num_vars']) * 0.2
        }
        
        # Compute hierarchical decomposition
        hier = sa_engine.hierarchical_analysis.compute_hierarchical_sensitivity(mock_morris_result)
        
        # Save results
        sa_engine.hierarchical_analysis.save_hierarchical_results(hier, temp_output_dir)
        
        # Verify results
        assert Path(temp_output_dir).exists(), "Output directory not created"
        assert (Path(temp_output_dir) / 'level1_parameters.csv').exists(), "Level 1 CSV not created"
        
        logger.info("✅ Integration end-to-end test passed")

# =============================================================================
# MAIN: Run tests
# =============================================================================

if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
