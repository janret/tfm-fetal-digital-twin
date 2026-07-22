#!/usr/bin/env python3
"""Unit tests for PSS bound-relative [0,1] parameter normalization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from scaling import normalized_to_absolute, _absolute_to_normalized  # noqa: E402
from optimise import _check_parameter_bounds_violation  # noqa: E402


def test_mixed_scale_parameters_roundtrip():
    """R, C, V_wall spanning orders of magnitude map correctly in [0,1] space."""
    param_names = [
        "Parameters.Rua",
        "Parameters.Cua",
        "Parameters.Vwall_rv",
    ]
    nominal_values = {
        "Parameters.Rua": 1.5274,
        "Parameters.Cua": 1.0e-9,
        "Parameters.Vwall_rv": 1.232e-6,
    }
    bounds_mult = {
        "Parameters.Rua": (0.85, 1.15),
        "Parameters.Cua": (0.85, 1.15),
        "Parameters.Vwall_rv": (0.85, 1.15),
    }

    x_norm = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    abs_vals = normalized_to_absolute(x_norm, param_names, nominal_values, bounds_mult)

    for i, pname in enumerate(param_names):
        assert np.isclose(abs_vals[i], nominal_values[pname]), f"{pname} nominal mismatch at x=0.5"

    x_back = _absolute_to_normalized(abs_vals, param_names, nominal_values, bounds_mult)
    assert np.allclose(x_back, 0.5, atol=1e-12)


def test_sigma_mutation_stays_in_bounds_when_x_norm_in_unit_interval():
    """sigma0=0.3 perturbations from x0=0.5 stay in bounds when clipped to [0,1]."""
    param_names = ["Parameters.Rua", "Parameters.Cua"]
    nominal_values = {"Parameters.Rua": 1.5, "Parameters.Cua": 1e-9}
    bounds_mult = {
        "Parameters.Rua": (0.85, 1.15),
        "Parameters.Cua": (0.85, 1.15),
    }

    rng = np.random.default_rng(42)
    x0 = np.full(2, 0.5)
    for _ in range(200):
        x = np.clip(x0 + rng.normal(0, 0.3, size=2), 0.0, 1.0)
        abs_by = dict(
            zip(
                param_names,
                normalized_to_absolute(x, param_names, nominal_values, bounds_mult),
            )
        )
        assert not _check_parameter_bounds_violation(
            abs_by, param_names, nominal_values, bounds_mult
        )


def test_bounds_violation_detected_outside_interval():
    param_names = ["Parameters.Rua"]
    nominal_values = {"Parameters.Rua": 1.5}
    bounds_mult = {"Parameters.Rua": (0.7, 2.0)}

    abs_by = {"Parameters.Rua": 1.5 * 2.5}  # above hi_abs
    assert _check_parameter_bounds_violation(
        abs_by, param_names, nominal_values, bounds_mult
    )


if __name__ == "__main__":
    test_mixed_scale_parameters_roundtrip()
    test_sigma_mutation_stays_in_bounds_when_x_norm_in_unit_interval()
    test_bounds_violation_detected_outside_interval()
    print("All PSS normalization tests passed.")
