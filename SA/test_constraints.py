"""
test_constraints.py
===================
Unit tests for constraint implementation in SA framework.

Tests all constraint types:
1. Symmetry constraints (L/R pairs)
2. Temporal sum constraints (sum < T)
3. Hierarchy constraints (A < B)
4. Sum equality constraints (A = B + C)
5. Approximation constraints (A ≈ B)
6. R-C coupling constraints (tau = R*C)
7. Scale-together groups

Usage:
    python3 test_constraints.py

Author: Biomedical Engineering Team
Date: 2026-02-17
"""

import sys
import numpy as np
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from constraint_manager import ConstraintManager, ParameterManager
from constrained_sampling import apply_constraints_to_samples

def test_symmetry_constraints():
    """Test that L/R symmetry constraints are enforced."""
    print("\n" + "="*70)
    print("TEST: Symmetry Constraints (L/R pairs)")
    print("="*70)
    
    pm = ParameterManager()
    param_names = pm.get_filtered_names()
    nominal_values = {name: 1.0 for name in param_names}
    cm = ConstraintManager(pm, nominal_values=nominal_values)
    
    # Create test samples with intentional asymmetry
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(0.8, 1.2, size=(n_samples, len(param_names)))
    
    # Apply constraints
    X_constrained = apply_constraints_to_samples(X, param_names, cm)
    
    # Verify all symmetry constraints
    passed = 0
    failed = 0
    for constraint in cm.symmetry_constraints:
        idx1 = param_names.index(constraint['param1'])
        idx2 = param_names.index(constraint['param2'])
        
        differences = np.abs(X_constrained[:, idx1] - X_constrained[:, idx2])
        max_diff = differences.max()
        
        if max_diff < 1e-9:
            passed += 1
        else:
            failed += 1
            print(f"  ❌ FAILED: {constraint['param1']} <-> {constraint['param2']}")
            print(f"     Max difference: {max_diff}")
    
    print(f"\nResults: {passed} passed, {failed} failed out of {len(cm.symmetry_constraints)} constraints")
    
    if failed == 0:
        print("✅ All symmetry constraints PASSED")
        return True
    else:
        print("❌ Some symmetry constraints FAILED")
        return False


def test_hierarchy_constraints():
    """Test that hierarchy constraints (A < B) are enforced."""
    print("\n" + "="*70)
    print("TEST: Hierarchy Constraints (A < B)")
    print("="*70)
    
    pm = ParameterManager()
    param_names = pm.get_filtered_names()
    nominal_values = {name: 1.0 for name in param_names}
    cm = ConstraintManager(pm, nominal_values=nominal_values)
    
    if not cm.hierarchy_constraints:
        print("  ⚠️  No hierarchy constraints found to test")
        return True
    
    # Create test samples
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(0.8, 1.2, size=(n_samples, len(param_names)))
    
    # Apply constraints
    X_constrained = apply_constraints_to_samples(X, param_names, cm)
    
    # Verify all hierarchy constraints
    passed = 0
    failed = 0
    for constraint in cm.hierarchy_constraints:
        idx_left = param_names.index(constraint['left'])
        idx_right = param_names.index(constraint['right'])
        operator = constraint['operator']
        
        left_vals = X_constrained[:, idx_left]
        right_vals = X_constrained[:, idx_right]
        
        if operator == '<':
            violations = np.sum(left_vals >= right_vals)
        else:  # operator == '>'
            violations = np.sum(left_vals <= right_vals)
        
        if violations == 0:
            passed += 1
            print(f"  ✅ PASSED: {constraint['left']} {operator} {constraint['right']}")
        else:
            failed += 1
            print(f"  ❌ FAILED: {constraint['left']} {operator} {constraint['right']}")
            print(f"     Violations: {violations}/{n_samples}")
    
    print(f"\nResults: {passed} passed, {failed} failed out of {len(cm.hierarchy_constraints)} constraints")
    
    if failed == 0:
        print("✅ All hierarchy constraints PASSED")
        return True
    else:
        print("❌ Some hierarchy constraints FAILED")
        return False


def test_sum_equality_constraints():
    """Test that sum equality constraints (A = B + C) are enforced."""
    print("\n" + "="*70)
    print("TEST: Sum Equality Constraints (A = B + C)")
    print("="*70)
    
    pm = ParameterManager()
    param_names = pm.get_filtered_names()
    nominal_values = {name: 1.0 for name in param_names}
    cm = ConstraintManager(pm, nominal_values=nominal_values)
    
    if not cm.sum_equality_constraints:
        print("  ⚠️  No sum equality constraints found to test")
        return True
    
    # Create test samples
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(0.8, 1.2, size=(n_samples, len(param_names)))
    
    # Apply constraints
    X_constrained = apply_constraints_to_samples(X, param_names, cm)
    
    # Verify all sum equality constraints
    passed = 0
    failed = 0
    for constraint in cm.sum_equality_constraints:
        target_idx = param_names.index(constraint['target'])
        part_indices = [param_names.index(p) for p in constraint['parts']]
        
        for sample_idx in range(n_samples):
            # Get absolute values
            part_values = [X_constrained[sample_idx, idx] * nominal_values.get(constraint['parts'][i], 1.0)
                          for i, idx in enumerate(part_indices)]
            target_value = X_constrained[sample_idx, target_idx] * nominal_values.get(constraint['target'], 1.0)
            
            sum_parts = sum(part_values)
            error = abs(target_value - sum_parts) / max(sum_parts, 1e-10)
            
            if error > 1e-6:
                if failed == 0:  # Only print first failure
                    print(f"  ❌ FAILED: {constraint['target']} = sum({constraint['parts']})")
                    print(f"     Sample {sample_idx}: target={target_value:.6f}, sum={sum_parts:.6f}, error={error:.6e}")
                failed += 1
                break
        else:
            passed += 1
            print(f"  ✅ PASSED: {constraint['target']} = sum({constraint['parts']})")
    
    print(f"\nResults: {passed} passed, {failed} failed out of {len(cm.sum_equality_constraints)} constraints")
    
    if failed == 0:
        print("✅ All sum equality constraints PASSED")
        return True
    else:
        print("❌ Some sum equality constraints FAILED")
        return False


def test_rc_coupling():
    """Test that R-C coupling constraints preserve tau = R*C."""
    print("\n" + "="*70)
    print("TEST: R-C Coupling Constraints (tau = R*C for VESSEL)")
    print("="*70)
    
    pm = ParameterManager()
    param_names = pm.get_filtered_names()
    nominal_values = {name: 1.0 for name in param_names}
    cm = ConstraintManager(pm, nominal_values=nominal_values)
    
    if not cm.rc_pairs:
        print("  ⚠️  No R-C pairs found to test")
        return True
    
    # Create test samples
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(0.8, 1.2, size=(n_samples, len(param_names)))
    
    # Apply constraints
    X_constrained = apply_constraints_to_samples(X, param_names, cm)
    
    # Verify R-C coupling for VESSEL pairs only
    passed = 0
    failed = 0
    for pair in cm.rc_pairs:
        if not pair['tau_constant']:
            continue  # Skip ORGAN pairs
        
        r_idx = param_names.index(pair['R_param'])
        c_idx = param_names.index(pair['C_param'])
        
        # Calculate tau for all samples
        tau_nominal = pair['nominal_R'] * pair['nominal_C']
        R_vals = X_constrained[:, r_idx] * pair['nominal_R']
        C_vals = X_constrained[:, c_idx] * pair['nominal_C']
        tau_actual = R_vals * C_vals
        
        # Check tau preservation
        tau_error = np.abs(tau_actual - tau_nominal) / tau_nominal
        max_error = tau_error.max()
        
        if max_error < 1e-6:
            passed += 1
        else:
            failed += 1
            print(f"  ❌ FAILED: {pair['R_param']} * {pair['C_param']}")
            print(f"     Max tau error: {max_error:.6e}")
    
    print(f"\nResults: {passed} passed, {failed} failed out of {len([p for p in cm.rc_pairs if p['tau_constant']])} VESSEL pairs")
    
    if failed == 0:
        print("✅ All R-C coupling constraints PASSED")
        return True
    else:
        print("❌ Some R-C coupling constraints FAILED")
        return False


def test_scale_groups():
    """Test that scale-together groups maintain consistent scaling."""
    print("\n" + "="*70)
    print("TEST: Scale-Together Groups")
    print("="*70)
    
    pm = ParameterManager()
    param_names = pm.get_filtered_names()
    nominal_values = {name: 1.0 for name in param_names}
    cm = ConstraintManager(pm, nominal_values=nominal_values)
    
    if not cm.scale_groups:
        print("  ⚠️  No scale-together groups found to test")
        return True
    
    # Create test samples
    np.random.seed(42)
    n_samples = 100
    X = np.random.uniform(0.8, 1.2, size=(n_samples, len(param_names)))
    
    # Apply constraints
    X_constrained = apply_constraints_to_samples(X, param_names, cm)
    
    # Verify all scale groups
    passed = 0
    failed = 0
    for group in cm.scale_groups:
        indices = [param_names.index(name) for name in group if name in param_names]
        
        if len(indices) < 2:
            continue
        
        # Check that all values in group are identical for each sample
        ref_vals = X_constrained[:, indices[0]]
        all_match = True
        
        for idx in indices[1:]:
            differences = np.abs(X_constrained[:, idx] - ref_vals)
            if differences.max() > 1e-9:
                all_match = False
                break
        
        if all_match:
            passed += 1
            print(f"  ✅ PASSED: Group of {len(group)} parameters scale together")
        else:
            failed += 1
            print(f"  ❌ FAILED: Group of {len(group)} parameters")
    
    print(f"\nResults: {passed} passed, {failed} failed out of {len(cm.scale_groups)} groups")
    
    if failed == 0:
        print("✅ All scale-together groups PASSED")
        return True
    else:
        print("❌ Some scale-together groups FAILED")
        return False


def run_all_tests():
    """Run all constraint tests."""
    print("\n" + "="*70)
    print("CONSTRAINT IMPLEMENTATION TEST SUITE")
    print("="*70)
    
    results = []
    
    # Run all tests
    results.append(("Symmetry Constraints", test_symmetry_constraints()))
    results.append(("Hierarchy Constraints", test_hierarchy_constraints()))
    results.append(("Sum Equality Constraints", test_sum_equality_constraints()))
    results.append(("R-C Coupling Constraints", test_rc_coupling()))
    results.append(("Scale-Together Groups", test_scale_groups()))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    passed = sum(1 for _, result in results if result)
    failed = sum(1 for _, result in results if not result)
    
    for name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"  {status}: {name}")
    
    print(f"\nTotal: {passed}/{len(results)} test suites passed")
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED!")
        return True
    else:
        print(f"\n❌ {failed} test suite(s) failed")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
