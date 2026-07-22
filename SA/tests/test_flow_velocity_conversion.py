import numpy as np
import pytest

from Optimization.flow_velocity_conversion import (
    VesselConfig,
    compute_womersley,
    convert_flow_to_velocity,
    convert_velocity_to_flow,
    resolve_k_factor,
)


def test_compute_womersley_matches_formula():
    diameter = 0.30
    hr_bpm = 120.0
    nu = 0.04
    expected = diameter * np.sqrt((hr_bpm / 60.0) * np.pi / (2.0 * nu))
    assert np.isclose(compute_womersley(diameter, hr_bpm, nu), expected)


def test_resolve_k_factor_static():
    assert resolve_k_factor("static_plug") == 1.0
    assert resolve_k_factor("static_parabolic") == 0.5


def test_dynamic_k_limits():
    assert np.isclose(resolve_k_factor("dynamic_womersley", 0.0), 0.5)
    assert resolve_k_factor("dynamic_womersley", 100.0) > 0.95


def test_roundtrip_conversion_preserves_sign():
    vessel = VesselConfig(
        name="AoI",
        diameter_cm=0.28,
        methodology="static_parabolic",
    )
    q = np.array([0.0, 2.5, -3.0, 1.2])
    v = convert_flow_to_velocity(q, vessel)
    q_back = convert_velocity_to_flow(v, vessel)
    assert np.allclose(q_back, q)
    assert np.sign(v[1]) == np.sign(q[1])
    assert np.sign(v[2]) == np.sign(q[2])


def test_dynamic_requires_hr():
    vessel = VesselConfig(
        name="UA",
        diameter_cm=0.30,
        methodology="dynamic_womersley",
    )
    with pytest.raises(ValueError):
        convert_flow_to_velocity([1.0, -1.0], vessel)
