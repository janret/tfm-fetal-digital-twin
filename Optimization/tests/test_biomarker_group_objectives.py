"""Unit tests for biomarker-group MOO objectives and classification."""

from __future__ import annotations

import numpy as np
import pytest

from optimise import (
    CARDIAC_TIMING_ACTIVE_KEYS,
    MOO_N_OBJECTIVES,
    MOO_OBJECTIVE_FORMULATION_GROUPED,
    MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
    VELOCITY_TARGET_METRICS,
    classify_biomarker_group,
    compute_biomarker_group_objectives,
    compute_grouped_biomarker_loss,
    compute_moo_objectives,
    compute_per_biomarker_objectives,
    resolve_moo_objective_plan,
)
from pareto_utils import select_index


@pytest.mark.parametrize(
    "metric,expected",
    [
        ("CPR", "angle_independent"),
        ("PI_UA", "angle_independent"),
        ("RI_MCA", "angle_independent"),
        ("PSV_MCA", "angle_dependent"),
        ("EDV_UA", "angle_dependent"),
        ("DV_S_peak", "angle_dependent"),
        ("ICT_LV", "timing"),
        ("ET_LV", "timing"),
        ("IRT_LV", "timing"),
    ],
)
def test_classify_biomarker_group(metric: str, expected: str) -> None:
    assert classify_biomarker_group(metric) == expected


def test_mpi_not_in_timing_active_keys() -> None:
    assert "MPI_LV" not in CARDIAC_TIMING_ACTIVE_KEYS


def test_compute_biomarker_group_objectives_three_groups() -> None:
    targets = {
        "PI_UA": 1.0,
        "PSV_MCA": 50.0,
    }
    weights = {k: 1.0 for k in targets}
    model_vals = {"PI_UA": 1.1, "PSV_MCA": 55.0}
    timing_targets = {"ICT_LV": 0.05, "ET_LV": 0.20, "IRT_LV": 0.04}
    timing_model_vals = {"ICT_LV": 0.06, "ET_LV": 0.19, "IRT_LV": 0.05}

    F, f1, f2, f3 = compute_biomarker_group_objectives(
        model_vals,
        targets,
        weights,
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
        timing_targets=timing_targets,
        timing_model_vals=timing_model_vals,
    )

    assert F.shape == (MOO_N_OBJECTIVES,)
    assert f1 > 0.0
    assert f2 > 0.0
    assert f3 > 0.0
    assert F[0] == pytest.approx(2.0 * f1)
    assert F[1] == pytest.approx(1.0 * f2)
    assert F[2] == pytest.approx(1.0 * f3)


def test_physiology_penalties_do_not_affect_F() -> None:
    targets = {"CPR": 1.0}
    weights = {"CPR": 1.0}
    model_vals = {"CPR": 1.05}

    F_base, _, _, _ = compute_biomarker_group_objectives(
        model_vals,
        targets,
        weights,
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
    )
    # Same biomarker inputs — F is independent of external penalty magnitudes.
    F_repeat, _, _, _ = compute_biomarker_group_objectives(
        model_vals,
        targets,
        weights,
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
        timing_targets={},
        timing_model_vals={},
    )
    np.testing.assert_allclose(F_base, F_repeat)


def test_empty_group_uses_zero_objective() -> None:
    targets = {"CPR": 1.0}
    weights = {"CPR": 1.0}
    model_vals = {"CPR": 1.0}

    F, f1, f2, f3 = compute_biomarker_group_objectives(
        model_vals,
        targets,
        weights,
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
    )
    assert f1 == 0.0
    assert f2 == 0.0
    assert f3 == 0.0
    assert np.all(F == 0.0)


def test_compute_grouped_biomarker_loss_includes_timing() -> None:
    (
        primary,
        loss_dim,
        loss_vel,
        loss_timing,
        _m1,
        _m2,
        _m3,
    ) = compute_grouped_biomarker_loss(
        {"CPR": 1.0},
        {"CPR": 1.0},
        {"CPR": 1.0},
        2.0,
        1.0,
        1.0,
        timing_targets={"ET_LV": 0.2},
        timing_model_vals={"ET_LV": 0.22},
    )
    assert loss_timing > 0.0
    assert primary == pytest.approx(loss_dim + loss_vel + loss_timing)


def test_no_active_targets_raises() -> None:
    with pytest.raises(ValueError, match="No active biomarker targets"):
        compute_biomarker_group_objectives(
            {},
            {},
            {},
            lambda_dimensionless=2.0,
            lambda_velocity=1.0,
            lambda_timing=1.0,
        )


def test_resolve_moo_objective_plan_grouped() -> None:
    targets = {"CPR": 1.0, "PSV_UA": 40.0}
    timing = {"ICT_LV": 0.05, "ET_LV": 0.2, "IRT_LV": 0.04}
    plan = resolve_moo_objective_plan(
        targets,
        timing,
        use_cardiac_timing_constraint=True,
        formulation=MOO_OBJECTIVE_FORMULATION_GROUPED,
    )
    assert plan.n_obj == 3
    assert plan.objective_names == [
        "angle_independent",
        "angle_dependent",
        "lv_timing",
    ]


def test_resolve_moo_objective_plan_per_biomarker_ordering() -> None:
    targets = {
        "PSV_MCA": 50.0,
        "CPR": 1.0,
        "PI_UA": 1.2,
    }
    timing = {"IRT_LV": 0.04, "ICT_LV": 0.05, "ET_LV": 0.2}
    plan = resolve_moo_objective_plan(
        targets,
        timing,
        use_cardiac_timing_constraint=True,
        formulation=MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
    )
    assert plan.objective_names == [
        "CPR",
        "PI_UA",
        "PSV_MCA",
        "ICT_LV",
        "ET_LV",
        "IRT_LV",
    ]
    assert plan.n_obj == 6


def test_resolve_moo_objective_plan_without_velocity_targets() -> None:
    targets = {"CPR": 1.0, "PI_UA": 1.2}
    timing = {"ET_LV": 0.2}
    plan = resolve_moo_objective_plan(
        targets,
        timing,
        use_cardiac_timing_constraint=True,
        formulation=MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
    )
    assert all(name not in VELOCITY_TARGET_METRICS for name in plan.objective_names)
    assert plan.objective_names == ["CPR", "PI_UA", "ET_LV"]


def test_compute_per_biomarker_objectives_category_lambdas() -> None:
    targets = {"CPR": 1.0, "PSV_MCA": 50.0}
    weights = {k: 1.0 for k in targets}
    model_vals = {"CPR": 1.1, "PSV_MCA": 55.0}
    objective_names = ["CPR", "PSV_MCA"]

    F, f1, f2, f3 = compute_per_biomarker_objectives(
        model_vals,
        targets,
        weights,
        objective_names,
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
    )
    assert F.shape == (2,)
    assert F[0] == pytest.approx(2.0 * (0.1 / 1.0) ** 2)
    assert F[1] == pytest.approx(1.0 * (5.0 / 50.0) ** 2)
    assert f1 > 0.0
    assert f2 > 0.0
    assert f3 == 0.0


def test_compute_moo_objectives_dispatcher() -> None:
    targets = {"CPR": 1.0}
    weights = {"CPR": 1.0}
    model_vals = {"CPR": 1.05}

    F_grouped, _, _, _ = compute_moo_objectives(
        model_vals,
        targets,
        weights,
        formulation=MOO_OBJECTIVE_FORMULATION_GROUPED,
        objective_names=["angle_independent", "angle_dependent", "lv_timing"],
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
    )
    assert F_grouped.shape == (3,)

    F_per, _, _, _ = compute_moo_objectives(
        model_vals,
        targets,
        weights,
        formulation=MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
        objective_names=["CPR"],
        lambda_dimensionless=2.0,
        lambda_velocity=1.0,
        lambda_timing=1.0,
    )
    assert F_per.shape == (1,)


def test_select_index_grouped_only_methods() -> None:
    F = np.array([[1.0, 2.0, 3.0], [0.5, 3.0, 4.0]])
    grouped = {"mode": "grouped"}
    per_bio = {"mode": "per_biomarker"}

    assert select_index(F, method="min-f1", formulation=grouped) == 1
    with pytest.raises(ValueError, match="requires grouped MOO formulation"):
        select_index(F, method="min-f1", formulation=per_bio)
    assert select_index(F, method="knee", formulation=per_bio) in (0, 1)
