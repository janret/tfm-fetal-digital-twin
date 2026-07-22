#!/usr/bin/env python3
"""Tests for partial clinical data loading and patient-specific PSS parameter selection."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
if str(_SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR.parent))

import optimise as opt
from pss_parameter_selection import select_parameters_for_patient


CLINICAL_XLSX = _SCRIPT_DIR / "excels" / "IMPACT_optimisation_patients.xlsx"


class PartialPatientClinicalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CLINICAL_XLSX.exists():
            raise unittest.SkipTest(f"Workbook not found: {CLINICAL_XLSX}")

    def test_list_optimisable_patient_ids_count(self) -> None:
        patient_ids = opt.list_optimisable_patient_ids(CLINICAL_XLSX)
        self.assertGreaterEqual(len(patient_ids), 60)
        self.assertNotIn(680, patient_ids)

    def test_full_patient_has_many_targets_and_params(self) -> None:
        assessment = opt.assess_patient_clinical_data(952, CLINICAL_XLSX)
        self.assertTrue(assessment["optimizable"])
        self.assertGreaterEqual(len(assessment["active_targets"]), 10)
        self.assertGreaterEqual(assessment["k_parameters"], 10)
        self.assertIn("Parameters.Rdv_fo", assessment["active_opt_parameters"])

    def test_minimal_doppler_patient_small_subset(self) -> None:
        assessment = opt.assess_patient_clinical_data(378, CLINICAL_XLSX)
        self.assertTrue(assessment["optimizable"])
        self.assertEqual(
            sorted(assessment["active_targets"]),
            ["CPR", "PI_DV", "PI_MCA", "PI_UA"],
        )
        self.assertEqual(assessment["k_parameters"], 13)
        self.assertNotIn("Parameters.Rdv_fo", assessment["active_opt_parameters"])

    def test_configure_patient_sets_summary_log(self) -> None:
        opt.configure_patient_from_clinical_data(378, CLINICAL_XLSX)
        self.assertIn("Optimizing with K=13 parameters", opt.PATIENT_OPTIMIZATION_SUMMARY_LOG)
        self.assertIn("PI_UA", opt.PATIENT_OPTIMIZATION_SUMMARY_LOG)
        self.assertEqual(len(opt.PATIENT_OPT_PARAM_NAMES), 13)

    def test_missing_dv_region_drops_dv_params(self) -> None:
        full = set(
            select_parameters_for_patient(
                ["CPR", "PI_MCA", "PI_UA", "PI_DV", "DV_S_peak", "DV_D_peak", "DV_a_wave"],
                opt.DEFAULT_OPT_PARAM_NAMES,
            )["parameters"]
        )
        no_dv = set(
            select_parameters_for_patient(
                ["CPR", "PI_MCA", "PI_UA"],
                opt.DEFAULT_OPT_PARAM_NAMES,
            )["parameters"]
        )
        self.assertIn("Parameters.Rdv_fo", full)
        self.assertNotIn("Parameters.Rdv_fo", no_dv)

    def test_pss_set_override_still_available(self) -> None:
        params = opt._parse_opt_param_names_arg(None, pss_set="C")
        self.assertEqual(len(params), 29)

    def test_five_dimensionless_biomarkers_selects_fourteen_parameters(self) -> None:
        from pss_parameter_selection import (
            resolve_k_for_optimization,
            select_parameters_for_patient,
        )

        metrics = ["CPR", "PI_UA", "PI_MCA", "PI_DV", "PI_AoI"]
        n_pc = opt.count_active_penalties_and_constraints()
        self.assertEqual(n_pc, 9)
        self.assertEqual(
            resolve_k_for_optimization(
                len(metrics), n_pc, len(opt.DEFAULT_OPT_PARAM_NAMES)
            ),
            14,
        )
        meta = select_parameters_for_patient(
            metrics, opt.DEFAULT_OPT_PARAM_NAMES, n_penalties_or_constraints=n_pc
        )
        self.assertEqual(meta["k_requested"], 14)
        self.assertEqual(meta["k"], 14)
        self.assertEqual(len(meta["parameters"]), 14)

    def test_assessment_includes_optimization_summary_log(self) -> None:
        assessment = opt.assess_patient_clinical_data(952, CLINICAL_XLSX)
        self.assertTrue(str(assessment["optimization_summary_log"]).startswith("Optimizing with K="))

    def test_resolve_optimization_exclusions_angle_independent_only(self) -> None:
        opt.configure_patient_from_clinical_data(952, CLINICAL_XLSX)
        excluded = opt.resolve_optimization_exclusions(
            [],
            angle_independent_only=True,
        )
        self.assertTrue(all(m in excluded for m in opt.VELOCITY_TARGET_METRICS if m in opt.TARGETS))

    def test_pss_active_metrics_angle_independent_only(self) -> None:
        opt.configure_patient_from_clinical_data(952, CLINICAL_XLSX)
        excluded = set(
            opt.resolve_optimization_exclusions([], angle_independent_only=True)
        )
        active_targets = {
            k: v for k, v in opt.TARGETS.items() if k not in excluded
        }
        metrics = opt._pss_active_metrics(
            active_targets,
            {},
            angle_independent_only=True,
        )
        self.assertTrue(metrics)
        self.assertTrue(
            all(opt.classify_biomarker_group(m) == "angle_independent" for m in metrics)
        )
        self.assertTrue(all(m not in opt.VELOCITY_TARGET_METRICS for m in metrics))
        self.assertTrue(all(m not in opt.CARDIAC_TIMING_ACTIVE_KEYS for m in metrics))

    def test_angle_independent_only_smaller_k_than_full(self) -> None:
        opt.configure_patient_from_clinical_data(952, CLINICAL_XLSX)
        full_metrics = opt._active_optimization_metrics(
            opt.TARGETS, opt.CARDIAC_TIMING_TARGETS
        )
        excluded = set(
            opt.resolve_optimization_exclusions([], angle_independent_only=True)
        )
        active_targets = {
            k: v for k, v in opt.TARGETS.items() if k not in excluded
        }
        angle_metrics = opt._pss_active_metrics(
            active_targets, {}, angle_independent_only=True
        )
        n_pc = opt.count_active_penalties_and_constraints()
        from pss_parameter_selection import resolve_k_for_optimization

        self.assertLess(len(angle_metrics), len(full_metrics))
        self.assertLess(
            resolve_k_for_optimization(len(angle_metrics), n_pc, len(opt.DEFAULT_OPT_PARAM_NAMES)),
            resolve_k_for_optimization(len(full_metrics), n_pc, len(opt.DEFAULT_OPT_PARAM_NAMES)),
        )

    def test_ri_aoi_and_pi_aoi_loaded_when_present_in_workbook(self) -> None:
        opt.configure_patient_from_clinical_data(952, CLINICAL_XLSX)
        self.assertIn("PI_AoI", opt.TARGETS)
        self.assertIn("RI_AoI", opt.TARGETS)
        angle_metrics = opt._pss_active_metrics(
            opt.TARGETS, {}, angle_independent_only=True
        )
        self.assertIn("PI_AoI", angle_metrics)
        self.assertIn("RI_AoI", angle_metrics)


if __name__ == "__main__":
    unittest.main()
