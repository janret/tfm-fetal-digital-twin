"""
optimise.py
================
Optimization using the same all-constraints workflow as
optimize_with_all_constraints_plus_parameters.py, but with patient-specific
biomarkers and parameter groups.

Notes:
- PSV and EDV biomarkers are loaded from the workbook and included in the
    optimization objective.
- Clinical aortic-isthmus columns map to AI_RCL-derived AoI outputs so the
    optimization compares like-for-like against the model's aortic isthmus.
- Ductus venosus peaks are converted to velocity for reporting (report-only)
    using the same conversion map as SA/convert_flow_to_velocity.py.
"""

import sys
import os
import json
import logging
import argparse
import time
import csv
import math
import re
import signal
import multiprocessing as mp
import queue as queue_mod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Tuple, List, Optional, Union, Sequence
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np

# ---------------------------------------------------------------------------
# Re-use infrastructure from the base optimization script
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from flow_to_velocity import (  # noqa: E402
    build_aorta_config,
    build_ductus_venosus_config,
    build_umbilical_artery_config,
    resolve_kinematic_viscosity_cm2_s,
    VesselConfig,
    convert_flow_to_velocity,
)

from metrics import (  # noqa: E402
    _TeeStream,
    _FdTeeRedirector,
    _extract_output_dir_from_argv,
    _enable_numpy2_copy_false_compat_for_cma,
    _prepend_env_path,
    _compute_pi,
    _last_cycle_mask,
    _peaks,
    _compute_sv_co,
    _compute_ea,
    _compute_psv_edv_ri,
    _compute_ai_integrals,
    _compute_dv_metrics,
    _FLOW_STRUCTURES,
    _TRAPZ,
    extract_model_outputs,
    _CellMLModel,
    SOBOL_ST_FALLBACK,
    NUMERIC_EPS,
    MIN_AMPLITUDE_THRESHOLD,
    SARC_CHAMBERS,
    FALLBACK_DEAD_BAND_FRACTION,
    get_sobol_st,
    extract_mean_lsc,
    compute_lsc_baseline_stats,
    compute_sarcomere_penalty,
    compute_sensitivity_weighted_reg,
    compute_brain_symmetry_penalty,
    compute_ga_scaling_weight,
    compute_ga_param_penalty,
    compute_post_optimization_womersley,
    DEFAULT_BLOOD_DENSITY_KG_M3,
    DEFAULT_BLOOD_VISCOSITY_PA_S,
    _MODEL_PATH,
    _INCLUDE_DIR,
    _LIB_DIR,
)

from constraints import (
    get_last_complete_cycle,
    compute_SV,
    compute_CO,
    extract_cco_from_model,
    compute_cco_penalty,
    extract_stroke_volumes_from_model,
    compute_stroke_volume_penalty,
)

from constraints import (
    extract_coronary_fraction_from_model,
    compute_coronary_penalty,
    CORONARY_FRACTION_TARGET,
    extract_ventricular_pressure_baseline,
    compute_ventricular_pressure_penalty,
    VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG,
    compute_cardiac_timing_penalty,
    CARDIAC_TIMING_ACTIVE_KEYS,
    CARDIAC_TIMING_REPORT_KEYS,
    CARDIAC_TIMING_PENALTY_INVALID,
    SV_PENALTY_INVALID,
    resolve_penalty_exclusion,
    list_ablatable_penalties,
    PENALTY_REGISTRY,
)
from adaptive_stage_utils import AssessmentConfig
from moo_constraints import (
    MOO_CONSTRAINT_NAMES,
    build_constraint_violations,
    failed_constraint_vector,
    is_feasible,
    CONSTRAINT_VIOLATION_LARGE,
)
from scaling import normalized_to_absolute, _absolute_to_normalized
from constraints import _apply_parameter_groups, _build_sa_rc_coupling_map, _apply_sa_rc_coupling, _resolve_sa_param_name, _build_sa_constraint_bundle, _apply_sa_constraints

logger = logging.getLogger("optimise")

# NumPy compatibility: np.trapz was renamed to np.trapezoid in NumPy 2.0
_trapz = getattr(np, "trapezoid", None) or np.trapz



# ---------------------------------------------------------------------------
# Patient clinical data (loaded from IMPACT_optimisation_patients.xlsx)
# ---------------------------------------------------------------------------

DEFAULT_CLINICAL_DATA_PATH = _SCRIPT_DIR / "excels" / "IMPACT_optimisation_patients.xlsx"

_CLINICAL_COLUMN_TO_METRIC = {
    "UA_ecoIMPACT": "PI_UA",
    "RI_UA": "RI_UA",
    "ACM_ecoIMPACT": "PI_MCA",
    "RI_ACM": "RI_MCA",
    "CPR_calc": "CPR",
    "DV_ecoIMPACT": "PI_DV",
    "dominance": "DOMINANCE_RV_LV_AREA_RATIO_ED",
    "PI_AoI": "PI_AoI",
    "RI_AoI": "RI_AoI",
    "EFW_ecoIMPACT": "EFW_ecoIMPACT",
    "S_DV": "DV_S_peak",
    "D_DV": "DV_D_peak",
    "a_DV": "DV_a_wave",
    "A_DV": "DV_a_wave",
    "DV_S_peak": "DV_S_peak",
    "DV_D_peak": "DV_D_peak",
    "DV_a_wave": "DV_a_wave",
    "ACM_PSV": "PSV_MCA",
    "PSV_ACM": "PSV_MCA",
    "PSV_MCA": "PSV_MCA",
    "PSV_AoI": "PSV_AoI",
    "PSV_UA": "PSV_UA",
    "EDV_AoI": "EDV_AoI",
    "EDV_UA": "EDV_UA",
    "ACM_EDV": "EDV_MCA",
    "EDV_ACM": "EDV_MCA",
    "EDV_MCA": "EDV_MCA",
    "BPM_DV": "BPM_DV",
    "BPM_AoI": "BPM_AoI",
    "BPM_UA": "BPM_UA",
    "BPM_ACM": "BPM_MCA",
    "BPM_MCA": "BPM_MCA",
    "ICT": "ICT_LV",
    "ET": "ET_LV",
    "IRT": "IRT_LV",
    "MPI": "MPI_LV",
}

_MANDATORY_COLUMNS = ("Cod", "EG_ecoIMPACT", "UA_ecoIMPACT", "ACM_ecoIMPACT")
_OPTIONAL_COLUMNS = tuple(
    c
    for c in _CLINICAL_COLUMN_TO_METRIC
    if c not in {"UA_ecoIMPACT", "ACM_ecoIMPACT", "CPR_calc"}
)
_MINIMUM_OPTIMIZATION_METRICS = ("PI_UA", "PI_MCA", "CPR")

DEFAULT_PATIENT_ID = 952

PATIENT_ID = DEFAULT_PATIENT_ID
PATIENT_GA = float("nan")
PATIENT_EFW = float("nan")
PATIENT_METRICS: Dict[str, float] = {}
DOMINANCE_RV_LV_TARGET = float("nan")
TARGET_PI_UA = float("nan")
TARGET_PI_MCA = float("nan")
TARGET_CPR = float("nan")
PATIENT_CPR = float("nan")
PATIENT_IS_IUGR = False
TARGETS: Dict[str, float] = {}
OBJECTIVE_WEIGHTS: Dict[str, float] = {}
REPORT_ONLY_TARGETS: Dict[str, float] = {}
CARDIAC_TIMING_TARGETS: Dict[str, float] = {}
CARDIAC_TIMING_REPORT: Dict[str, float] = {}
PSV_BPM_BY_METRIC: Dict[str, float] = {}
PATIENT_OPT_PARAM_NAMES: List[str] = []
PATIENT_PARAM_SELECTION_META: Dict[str, object] = {}
PATIENT_OPTIMIZATION_SUMMARY_LOG: str = ""
VELOCITY_TARGET_METRICS = {
    "PSV_UA",
    "EDV_UA",
    "PSV_MCA",
    "EDV_MCA",
    "PSV_AoI",
    "EDV_AoI",
    "DV_S_peak",
    "DV_D_peak",
    "DV_a_wave",
}

DEFAULT_LAMBDA_DIMENSIONLESS = 2.0
DEFAULT_LAMBDA_VELOCITY = 1.0
DEFAULT_LAMBDA_TIMING = 1.0
# Legacy penalty path for LV timing (disabled when timing is in primary objective).
DEFAULT_LAMBDA_CARDIAC_TIMING = 0.0

CARDIAC_TIMING_ACTIVE_WEIGHTS: Dict[str, float] = {
    "ICT_LV": 1.0,
    "ET_LV": 1.0,
    "IRT_LV": 1.0,
}

# Minimum scale for relative / z-score biomarker errors when |target| ≈ 0.
BIOMARKER_RELATIVE_SCALE_FLOOR = 1.0

# Optional population SD (mmHg, cm/s, or dimensionless) per metric for z-score loss:
#   J = ((model − target) / sigma)².  Empty → relative error vs target only.
BIOMARKER_TARGET_SIGMA: Dict[str, float] = {}

DEFAULT_LAMBDA_SV = 10.0
# Physiological fetal RV stroke-volume share (55–60% of combined forward SV).
FETAL_SV_RV_DOMINANCE_FRAC_MIN = 0.55
FETAL_SV_RV_DOMINANCE_FRAC_MAX = 0.60

UA_REFERENCE_DIAMETER_CM = 0.30
MCA_REFERENCE_DIAMETER_CM = 0.25
AI_REFERENCE_DIAMETER_CM = 0.395
AO_REFERENCE_DIAMETER_CM = 0.722
DV_REFERENCE_DIAMETER_CM = 0.1182916


def _patient_cpr_value(metrics: Dict[str, float]) -> float:
    cpr_value = float(metrics.get("CPR", float("nan")))
    if np.isfinite(cpr_value):
        return cpr_value

    pi_ua = float(metrics.get("PI_UA", float("nan")))
    pi_mca = float(metrics.get("PI_MCA", float("nan")))
    if np.isfinite(pi_ua) and np.isfinite(pi_mca) and pi_ua > 1e-9:
        return float(pi_mca / pi_ua)
    return float("nan")


def _patient_is_iugr(metrics: Dict[str, float]) -> bool:
    cpr_value = _patient_cpr_value(metrics)
    return bool(np.isfinite(cpr_value) and cpr_value < 1.0)


def _drop_deprecated_dv_aliases(outputs: Dict[str, float]) -> Dict[str, float]:
    return dict(outputs)


def _patient_efw_grams() -> Optional[float]:
    if np.isfinite(PATIENT_EFW) and PATIENT_EFW > 0:
        return float(PATIENT_EFW)
    return None


def _ua_vessel_config(name: str = "UA_psv") -> VesselConfig:
    ga_weeks = PATIENT_GA if np.isfinite(PATIENT_GA) else 36.0
    return build_umbilical_artery_config(
        ga_weeks,
        efw_grams=_patient_efw_grams(),
        is_iugr=PATIENT_IS_IUGR,
        name=name,
    )


def _maybe_float(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text == "":
        return None
    text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return text


def _ai_diameter_cm_from_model(interface, final_parameters: Dict[str, float], optimized_parameter_names: List[str]) -> float:
    try:
        womersley = compute_post_optimization_womersley(
            interface=interface,
            final_parameters=final_parameters,
            optimized_parameter_names=optimized_parameter_names,
        )
    except Exception:
        return AI_REFERENCE_DIAMETER_CM

    for compartment in womersley.get("compartments", []):
        if compartment.get("name") != "Aorta_Isthmus":
            continue
        radius_m = compartment.get("radius_effective_m")
        if radius_m is None or not np.isfinite(float(radius_m)) or float(radius_m) <= 0:
            break
        diameter_cm = float(radius_m) * 200.0
        if 0.15 <= diameter_cm <= 0.80:
            return diameter_cm
        return AI_REFERENCE_DIAMETER_CM
    return AI_REFERENCE_DIAMETER_CM


def _model_parameter_value(
    interface,
    final_parameters: Dict[str, float],
    parameter_name: str,
) -> Optional[float]:
    if parameter_name in final_parameters:
        try:
            value = float(final_parameters[parameter_name])
            if np.isfinite(value):
                return value
        except Exception:
            pass

    try:
        component, variable = parameter_name.split(".", 1)
        value = float(interface.model.getConstant(component, variable))
        return value if np.isfinite(value) else None
    except Exception:
        return None


def _diameter_cm_from_model_rl(
    interface,
    final_parameters: Dict[str, float],
    resistance_param: str,
    inductance_param: str,
    fallback_diameter_cm: float,
    min_diameter_cm: float,
    max_diameter_cm: float,
) -> float:
    resistance = _model_parameter_value(interface, final_parameters, resistance_param)
    inductance = _model_parameter_value(interface, final_parameters, inductance_param)
    if (
        resistance is None
        or inductance is None
        or resistance <= 0.0
        or inductance <= 0.0
    ):
        return fallback_diameter_cm

    radius_m = math.sqrt(
        (8.0 * DEFAULT_BLOOD_VISCOSITY_PA_S * inductance)
        / (DEFAULT_BLOOD_DENSITY_KG_M3 * resistance)
    )
    if not np.isfinite(radius_m) or radius_m <= 0.0:
        return fallback_diameter_cm
    diameter_cm = float(radius_m) * 200.0
    if not (min_diameter_cm <= diameter_cm <= max_diameter_cm):
        return fallback_diameter_cm
    return diameter_cm


def _derive_edv_from_psv_ri(psv: object, ri: object) -> Optional[float]:
    psv_value = _maybe_float(psv)
    ri_value = _maybe_float(ri)
    if not (
        isinstance(psv_value, (int, float))
        and isinstance(ri_value, (int, float))
        and np.isfinite(float(psv_value))
        and np.isfinite(float(ri_value))
    ):
        return None
    return float(psv_value) * (1.0 - float(ri_value))


def _last_cycle_flow_minimum(interface, structure_name: str) -> float:
    try:
        comp, var = _FLOW_STRUCTURES[structure_name]
        signal = np.asarray(interface.model.getVariable(comp, var), dtype=np.float64)
        t_arr = np.asarray(interface.model.t, dtype=np.float64)
        T = float(interface.model.getConstant("Parameters", "T"))
    except Exception:
        return float("nan")

    if signal.size < 4 or t_arr.size < 4 or not np.isfinite(T) or T <= 0:
        return float("nan")

    n = min(signal.size, t_arr.size)
    signal = signal[:n]
    t_arr = t_arr[:n]
    mask = _last_cycle_mask(t_arr, T)
    if np.sum(mask) < 4:
        return float("nan")
    return float(np.min(signal[mask]))


def _compute_velocity_overlays(
    interface,
    flow_outputs: Dict[str, float],
    final_parameters: Dict[str, float],
    optimized_parameter_names: List[str],
    bpm_by_metric: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    velocity_outputs: Dict[str, float] = {}
    try:
        T = float(interface.model.getConstant("Parameters", "T"))
        model_hr_bpm = 60.0 / T if T > 1e-12 else float("nan")
    except Exception:
        model_hr_bpm = float("nan")

    def _resolve_bpm(metric_name: str) -> float:
        value = (bpm_by_metric or PSV_BPM_BY_METRIC).get(metric_name, model_hr_bpm)
        try:
            bpm = float(value)
        except Exception:
            bpm = float("nan")
        return bpm if np.isfinite(bpm) and bpm > 0 else model_hr_bpm

    if np.isfinite(model_hr_bpm) and model_hr_bpm > 0:
        # The model outputs total UA flow through both parallel umbilical
        # arteries.  Clinical Doppler measures velocity in a single artery,
        # so halve the flow before converting to velocity.
        ua_flow = float(flow_outputs.get("PSV_UA", float("nan"))) / 2.0
        mca_flow = float(flow_outputs.get("PSV_MCA", float("nan")))
        ai_flow = float(flow_outputs.get("PSV_AoI", float("nan")))
        dv_s_flow = float(flow_outputs.get("DV_S_peak", float("nan")))
        dv_d_flow = float(flow_outputs.get("DV_D_peak", float("nan")))
        dv_a_flow = float(flow_outputs.get("DV_a_wave", float("nan")))
        ua_edv_flow = float(flow_outputs.get("EDV_UA", float("nan"))) / 2.0
        mca_edv_flow = float(flow_outputs.get("EDV_MCA", float("nan")))
        ai_edv_flow = float(flow_outputs.get("EDV_AoI", float("nan")))
        if not np.isfinite(ai_edv_flow):
            ai_edv_flow = _last_cycle_flow_minimum(interface, "AoI")

        ua_vessel = _ua_vessel_config("UA_psv")
        from Optimization.anatomical_radius import resolve_anatomical_ga_weeks

        ga_visc = resolve_anatomical_ga_weeks(
            PATIENT_GA if np.isfinite(PATIENT_GA) else None,
            efw_grams=_patient_efw_grams(),
        )
        nu_ua = resolve_kinematic_viscosity_cm2_s(ga_visc, "ua", is_iugr=PATIENT_IS_IUGR)
        nu_mca = resolve_kinematic_viscosity_cm2_s(ga_visc, "mca", is_iugr=PATIENT_IS_IUGR)
        nu_aoi = resolve_kinematic_viscosity_cm2_s(ga_visc, "aorta", is_iugr=PATIENT_IS_IUGR)
        nu_dv = resolve_kinematic_viscosity_cm2_s(ga_visc, "dv", is_iugr=PATIENT_IS_IUGR)
        # Allometrically scale the MCA diameter based on Gestational Age and IUGR status
        try:
            from Optimization.compute_radius import compute_mca_diameter_cm
            mca_diameter_cm = float(MCA_REFERENCE_DIAMETER_CM)
            if np.isfinite(PATIENT_GA) or _patient_efw_grams() is not None:
                mca_diameter_cm = compute_mca_diameter_cm(
                    PATIENT_GA if np.isfinite(PATIENT_GA) else ga_visc,
                    efw_grams=_patient_efw_grams(),
                    is_iugr=PATIENT_IS_IUGR,
                    model=interface.model,
                )
        except Exception as exc:
            logger.warning("Failed to compute GA-scaled MCA diameter, using fallback: %s", exc)
            mca_diameter_cm = MCA_REFERENCE_DIAMETER_CM

        mca_vessel = VesselConfig(
            name="MCA_psv",
            diameter_cm=mca_diameter_cm,
            methodology="dynamic_womersley",
        )
        try:
            ai_vessel = build_aorta_config(
                "ai",
                ga_weeks=PATIENT_GA if np.isfinite(PATIENT_GA) else ga_visc,
                efw_grams=_patient_efw_grams(),
                is_iugr=PATIENT_IS_IUGR,
                model=interface.model,
                name="AoI_psv",
            )
        except Exception:
            ai_vessel = VesselConfig(name="AoI_psv", diameter_cm=AI_REFERENCE_DIAMETER_CM, methodology="dynamic_womersley")
        try:
            dv_vessel = build_ductus_venosus_config(
                ga_weeks=PATIENT_GA if np.isfinite(PATIENT_GA) else None,
                efw_grams=_patient_efw_grams(),
                is_iugr=PATIENT_IS_IUGR,
                model=interface.model,
                name="DV_psv",
            )
        except Exception as exc:
            logger.warning("Failed to build DV vessel config from model Adv, using fallback diameter: %s", exc)
            dv_vessel = VesselConfig(name="DV_psv", diameter_cm=DV_REFERENCE_DIAMETER_CM, methodology="dynamic_womersley")

        if np.isfinite(ua_flow):
            velocity_outputs["PSV_UA"] = float(
                convert_flow_to_velocity(
                    [ua_flow],
                    ua_vessel,
                    hr_bpm=_resolve_bpm("PSV_UA"),
                    kinematic_viscosity_cm2_s=nu_ua,
                )[0]
            )
        if np.isfinite(ua_edv_flow):
            velocity_outputs["EDV_UA"] = float(
                convert_flow_to_velocity(
                    [ua_edv_flow],
                    ua_vessel,
                    hr_bpm=_resolve_bpm("PSV_UA"),
                    kinematic_viscosity_cm2_s=nu_ua,
                )[0]
            )
        if np.isfinite(mca_flow):
            velocity_outputs["PSV_MCA"] = float(
                convert_flow_to_velocity(
                    [mca_flow],
                    mca_vessel,
                    hr_bpm=_resolve_bpm("PSV_MCA"),
                    kinematic_viscosity_cm2_s=nu_mca,
                )[0]
            )
        if np.isfinite(mca_edv_flow):
            velocity_outputs["EDV_MCA"] = float(
                convert_flow_to_velocity(
                    [mca_edv_flow],
                    mca_vessel,
                    hr_bpm=_resolve_bpm("PSV_MCA"),
                    kinematic_viscosity_cm2_s=nu_mca,
                )[0]
            )
        if np.isfinite(ai_flow):
            velocity_outputs["PSV_AoI"] = float(
                convert_flow_to_velocity(
                    [ai_flow],
                    ai_vessel,
                    hr_bpm=_resolve_bpm("PSV_AoI"),
                    kinematic_viscosity_cm2_s=nu_aoi,
                )[0]
            )
        if np.isfinite(ai_edv_flow):
            velocity_outputs["EDV_AoI"] = float(
                convert_flow_to_velocity(
                    [ai_edv_flow],
                    ai_vessel,
                    hr_bpm=_resolve_bpm("PSV_AoI"),
                    kinematic_viscosity_cm2_s=nu_aoi,
                )[0]
            )
        if np.isfinite(dv_s_flow):
            dv_s_velocity = float(
                convert_flow_to_velocity(
                    [dv_s_flow],
                    dv_vessel,
                    hr_bpm=_resolve_bpm("DV_S_peak"),
                    kinematic_viscosity_cm2_s=nu_dv,
                )[0]
            )
            velocity_outputs["DV_S_peak"] = dv_s_velocity
        if np.isfinite(dv_d_flow):
            velocity_outputs["DV_D_peak"] = float(
                convert_flow_to_velocity(
                    [dv_d_flow],
                    dv_vessel,
                    hr_bpm=_resolve_bpm("DV_D_peak"),
                    kinematic_viscosity_cm2_s=nu_dv,
                )[0]
            )
        if np.isfinite(dv_a_flow):
            velocity_outputs["DV_a_wave"] = float(
                convert_flow_to_velocity(
                    [dv_a_flow],
                    dv_vessel,
                    hr_bpm=_resolve_bpm("DV_a_wave"),
                    kinematic_viscosity_cm2_s=nu_dv,
                )[0]
            )
    return velocity_outputs


def _xlsx_cell_value(cell: ET.Element, shared_strings: List[str], ns_main: str) -> object:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        tnode = cell.find(f"{ns_main}is/{ns_main}t")
        return tnode.text if tnode is not None else None

    v = cell.find(f"{ns_main}v")
    if v is None or v.text is None:
        return None

    raw = v.text
    if cell_type == "s":
        try:
            return shared_strings[int(raw)]
        except Exception:
            return raw
    if cell_type == "b":
        return raw == "1"
    return _maybe_float(raw)


def _read_first_sheet_rows(xlsx_path: Path) -> List[Dict[str, object]]:
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    ns_pkg_rel = "{http://schemas.openxmlformats.org/package/2006/relationships}"

    with ZipFile(xlsx_path) as zf:
        workbook = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = workbook.find(f"{ns_main}sheets")
        if sheets is None or len(sheets) == 0:
            raise ValueError(f"No sheets found in workbook: {xlsx_path}")

        first_sheet = sheets[0]
        rel_id = first_sheet.attrib.get(f"{ns_rel}id")
        if not rel_id:
            raise ValueError(f"Missing relationship id for first sheet in: {xlsx_path}")

        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = None
        for rel in rels.findall(f"{ns_pkg_rel}Relationship"):
            if rel.attrib.get("Id") == rel_id:
                target = rel.attrib.get("Target")
                break
        if not target:
            raise ValueError(f"Cannot resolve first-sheet target in: {xlsx_path}")

        sheet_xml = "xl/" + target.lstrip("/")
        if sheet_xml not in zf.namelist():
            raise ValueError(f"Worksheet xml not found: {sheet_xml}")

        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall(f"{ns_main}si"):
                text = "".join(t.text or "" for t in si.iter(f"{ns_main}t"))
                shared_strings.append(text)

        worksheet = ET.fromstring(zf.read(sheet_xml))
        sheet_data = worksheet.find(f"{ns_main}sheetData")
        if sheet_data is None:
            return []

        rows = sheet_data.findall(f"{ns_main}row")
        if not rows:
            return []

        col_name_to_header: Dict[str, str] = {}
        parsed_rows: List[Dict[str, object]] = []

        for row_idx, row in enumerate(rows):
            values_by_col: Dict[str, object] = {}
            for cell in row.findall(f"{ns_main}c"):
                ref = cell.attrib.get("r", "")
                match = re.match(r"([A-Za-z]+)", ref)
                if not match:
                    continue
                col_name = match.group(1)
                values_by_col[col_name] = _xlsx_cell_value(cell, shared_strings, ns_main)

            if row_idx == 0:
                for col_name, value in values_by_col.items():
                    if value is None:
                        continue
                    header = str(value).strip()
                    if header:
                        col_name_to_header[col_name] = header
                continue

            row_data: Dict[str, object] = {}
            for col_name, header in col_name_to_header.items():
                value = values_by_col.get(col_name)
                if value is not None:
                    row_data[header] = value
            if row_data:
                parsed_rows.append(row_data)

    return parsed_rows


def _load_patient_clinical_metrics(patient_id: int, xlsx_path: Path) -> Tuple[float, Dict[str, float]]:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Clinical data file not found: {xlsx_path}")

    rows = _read_first_sheet_rows(xlsx_path)
    if not rows:
        raise ValueError(f"No data rows found in clinical data file: {xlsx_path}")

    selected_row: Optional[Dict[str, object]] = None
    for row in rows:
        cod = _maybe_float(row.get("Cod"))
        if not isinstance(cod, (int, float)) or not np.isfinite(float(cod)):
            continue
        if int(round(float(cod))) == int(patient_id):
            selected_row = row
            break

    if selected_row is None:
        raise ValueError(f"Patient id {patient_id} not found in {xlsx_path}")

    missing_mandatory = []
    for col in _MANDATORY_COLUMNS:
        value = _maybe_float(selected_row.get(col))
        if not isinstance(value, (int, float)) or not np.isfinite(float(value)):
            missing_mandatory.append(col)
    if missing_mandatory:
        raise ValueError(
            f"Patient {patient_id} missing mandatory clinical columns: {missing_mandatory}"
        )

    # 1. Compute cohort means to detect outliers
    cohort_values: Dict[str, List[float]] = {}
    for r in rows:
        # Check if the row has a valid patient id
        cod_val = _maybe_float(r.get("Cod"))
        if not isinstance(cod_val, (int, float)) or not np.isfinite(float(cod_val)):
            continue
        
        # Mapped columns
        for column, metric_name in _CLINICAL_COLUMN_TO_METRIC.items():
            val = _maybe_float(r.get(column))
            if isinstance(val, (int, float)) and np.isfinite(float(val)):
                cohort_values.setdefault(metric_name, []).append(float(val))

        # Explicit extra columns / derived inputs
        for col in ("EG_ecoIMPACT", "RI_UA", "RI_ACM", "ACM_PSV", "PSV_UA"):
            val = _maybe_float(r.get(col))
            if isinstance(val, (int, float)) and np.isfinite(float(val)):
                cohort_values.setdefault(col, []).append(float(val))

    cohort_means: Dict[str, float] = {}
    for key, vals in cohort_values.items():
        if vals:
            cohort_means[key] = float(np.mean(vals))

    def _clean_outlier(val: object, key_or_col: str, patient_id: int) -> object:
        if isinstance(val, (int, float)) and np.isfinite(float(val)):
            fval = float(val)
            mean_val = cohort_means.get(key_or_col)
            if mean_val is not None and mean_val > 1e-9:
                if fval >= 1.75 * mean_val:
                    logger.warning(
                        "OUTLIER DETECTED: Patient %s column/metric '%s' value %s is >= 1.5x the cohort mean (%s). Replacing with mean.",
                        patient_id,
                        key_or_col,
                        fval,
                        round(mean_val, 2)
                    )
                    return mean_val
        return val

    ga_raw = _maybe_float(selected_row["EG_ecoIMPACT"])
    ga_clean = _clean_outlier(ga_raw, "EG_ecoIMPACT", patient_id)
    ga = float(ga_clean)
    metrics: Dict[str, float] = {}

    for column, metric_name in _CLINICAL_COLUMN_TO_METRIC.items():
        value_raw = _maybe_float(selected_row.get(column))
        value = _clean_outlier(value_raw, metric_name, patient_id)
        if isinstance(value, (int, float)) and np.isfinite(float(value)):
            metrics[metric_name] = float(value)
        elif (
            column in _OPTIONAL_COLUMNS
            and metric_name not in metrics
        ):
            logger.warning(
                "Missing optional clinical value '%s' (%s). Continuing.",
                column,
                metric_name,
            )

    for edv_metric, psv_column, ri_column in (
        ("EDV_UA", "PSV_UA", "RI_UA"),
        ("EDV_MCA", "ACM_PSV", "RI_ACM"),
    ):
        if edv_metric in metrics:
            continue
        psv_raw = selected_row.get(psv_column)
        ri_raw = selected_row.get(ri_column)
        
        psv_clean = _clean_outlier(_maybe_float(psv_raw), psv_column, patient_id)
        ri_clean = _clean_outlier(_maybe_float(ri_raw), ri_column, patient_id)

        edv_value = _derive_edv_from_psv_ri(
            psv_clean,
            ri_clean,
        )
        if edv_value is not None:
            metrics[edv_metric] = edv_value

    if "CPR" not in metrics:
        derived_cpr = _patient_cpr_value(metrics)
        if np.isfinite(derived_cpr):
            metrics["CPR"] = float(derived_cpr)

    return ga, metrics


def _finite_metric_value(metrics: Dict[str, float], key: str) -> Optional[float]:
    value = metrics.get(key)
    if isinstance(value, (int, float)) and np.isfinite(float(value)):
        return float(value)
    return None


def _assemble_patient_targets(
    patient_metrics: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Build TARGETS, timing targets, report-only targets, and PSV BPM map."""
    missing_required = [
        m for m in _MINIMUM_OPTIMIZATION_METRICS if _finite_metric_value(patient_metrics, m) is None
    ]
    if missing_required:
        raise ValueError(
            "Patient missing minimum clinical metrics after mapping: "
            + ", ".join(missing_required)
        )

    targets: Dict[str, float] = {
        "PI_UA": float(patient_metrics["PI_UA"]),
        "PI_MCA": float(patient_metrics["PI_MCA"]),
        "CPR": float(patient_metrics["CPR"]),
    }

    for target_name in (
        "PSV_UA",
        "PSV_MCA",
        "PSV_AoI",
        "EDV_UA",
        "EDV_MCA",
        "EDV_AoI",
        "DV_S_peak",
        "DV_D_peak",
        "DV_a_wave",
        "RI_UA",
        "RI_MCA",
        "RI_AoI",
        "PI_DV",
        "PI_AoI",
    ):
        metric_value = _finite_metric_value(patient_metrics, target_name)
        if metric_value is not None:
            targets[target_name] = metric_value

    psv_bpm_by_metric: Dict[str, float] = {}
    velocity_targets_present: List[str] = []
    velocity_bpm_clinical: List[str] = []
    velocity_bpm_model_hr: List[str] = []
    for metric_name, bpm_metric_name in (
        ("PSV_UA", "BPM_UA"),
        ("PSV_MCA", "BPM_MCA"),
        ("PSV_AoI", "BPM_AoI"),
        ("DV_S_peak", "BPM_DV"),
        ("DV_D_peak", "BPM_DV"),
        ("DV_a_wave", "BPM_DV"),
    ):
        if metric_name not in targets:
            continue
        velocity_targets_present.append(metric_name)
        bpm_value = _finite_metric_value(patient_metrics, bpm_metric_name)
        if bpm_value is not None:
            psv_bpm_by_metric[metric_name] = float(bpm_value)
            if metric_name not in velocity_bpm_clinical:
                velocity_bpm_clinical.append(metric_name)
        elif metric_name not in velocity_bpm_model_hr:
            velocity_bpm_model_hr.append(metric_name)

    cardiac_timing_targets: Dict[str, float] = {}
    for metric_name in CARDIAC_TIMING_ACTIVE_KEYS:
        value = _finite_metric_value(patient_metrics, metric_name)
        if value is not None and value > NUMERIC_EPS:
            cardiac_timing_targets[metric_name] = float(value)

    cardiac_timing_report: Dict[str, float] = {}
    for metric_name in CARDIAC_TIMING_REPORT_KEYS:
        value = _finite_metric_value(patient_metrics, metric_name)
        if value is not None:
            cardiac_timing_report[metric_name] = float(value)

    return targets, cardiac_timing_targets, cardiac_timing_report, psv_bpm_by_metric


def _active_optimization_metrics(
    targets: Dict[str, float],
    cardiac_timing_targets: Dict[str, float],
) -> List[str]:
    return sorted(set(targets.keys()) | set(cardiac_timing_targets.keys()))


def _log_active_target_profile(
    targets: Dict[str, float],
    cardiac_timing_targets: Dict[str, float],
    psv_bpm_by_metric: Dict[str, float],
) -> None:
    angle_independent = sorted(
        k
        for k in targets
        if k == "CPR" or k.startswith("PI_") or k.startswith("RI_")
    )
    angle_dependent = sorted(k for k in targets if k in VELOCITY_TARGET_METRICS)
    timing = sorted(cardiac_timing_targets.keys())
    logger.info(
        "Active targets (%d): angle_independent=%s; angle_dependent=%s; timing=%s",
        len(_active_optimization_metrics(targets, cardiac_timing_targets)),
        angle_independent,
        angle_dependent,
        timing,
    )
    if angle_dependent:
        clinical_bpm = sorted(psv_bpm_by_metric.keys())
        model_hr = sorted(set(angle_dependent) - set(clinical_bpm))
        if clinical_bpm:
            logger.info("Velocity BPM (clinical): %s", clinical_bpm)
        if model_hr:
            logger.info(
                "Velocity BPM (model HR fallback): %s",
                model_hr,
            )


def count_active_penalties_and_constraints(
    *,
    use_cco_constraint: bool = True,
    use_coronary_constraint: bool = True,
    use_dominance_constraint: bool = True,
    use_pressure_constraint: bool = True,
    use_sv_constraint: bool = True,
    use_ventricular_pressure_constraint: bool = True,
    use_sarc_reg: bool = False,
    use_param_reg: bool = True,
    use_brain_symmetry: bool = True,
    use_ga_param_reg: bool = True,
    lambda_cardiac_timing: float = DEFAULT_LAMBDA_CARDIAC_TIMING,
    timing_in_primary: bool = True,
    for_moo: bool = False,
) -> int:
    """
    Count penalty / constraint terms that shape the optimization (excluding biomarkers).

    Scalar CMA-ES: enabled soft-penalty terms from ``PENALTY_REGISTRY``.
    MOO: physiology hard constraints only (regularization is not in F/G).
    """
    flag_by_use_key = {
        "use_cco_constraint": use_cco_constraint,
        "use_coronary_constraint": use_coronary_constraint,
        "use_dominance_constraint": use_dominance_constraint,
        "use_pressure_constraint": use_pressure_constraint,
        "use_sv_constraint": use_sv_constraint,
        "use_ventricular_pressure_constraint": use_ventricular_pressure_constraint,
        "use_sarc_reg": use_sarc_reg,
        "use_param_reg": use_param_reg,
        "use_brain_symmetry": use_brain_symmetry,
        "use_ga_param_reg": use_ga_param_reg,
    }
    soft_only_use_keys = {
        "use_sarc_reg",
        "use_param_reg",
        "use_brain_symmetry",
        "use_ga_param_reg",
    }

    n_terms = 0
    for meta in PENALTY_REGISTRY.values():
        use_key = meta.get("use_key")
        if use_key is None:
            continue
        if for_moo and use_key in soft_only_use_keys:
            continue
        if flag_by_use_key.get(use_key, False):
            n_terms += 1

    if (
        not for_moo
        and float(lambda_cardiac_timing) > 0.0
        and not timing_in_primary
    ):
        n_terms += 1
    return int(n_terms)


def _select_patient_opt_parameters(
    active_metrics: Sequence[str],
    sa_results_dir: Optional[Path] = None,
    *,
    n_penalties_or_constraints: Optional[int] = None,
    for_moo: bool = False,
    penalty_constraint_flags: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, object]]:
    from Optimization.pss_parameter_selection import (
        format_optimization_summary_log,
        select_parameters_for_patient,
    )

    if sa_results_dir is not None:
        sa_path = Path(sa_results_dir).resolve()
    elif _ACTIVE_SA_RESULTS_DIR is not None:
        sa_path = _ACTIVE_SA_RESULTS_DIR
    else:
        sa_path = SA_RESULTS_DIR

    pc_flags = dict(penalty_constraint_flags or {})
    if n_penalties_or_constraints is None:
        n_penalties_or_constraints = count_active_penalties_and_constraints(
            for_moo=for_moo,
            **pc_flags,
        )

    meta = select_parameters_for_patient(
        active_metrics,
        DEFAULT_OPT_PARAM_NAMES,
        sa_dir=sa_path,
        n_penalties_or_constraints=int(n_penalties_or_constraints),
    )
    params = [str(p) for p in meta["parameters"]]
    meta = dict(meta)
    meta["log_line"] = format_optimization_summary_log(len(params), active_metrics)
    if meta.get("missing_sa_metrics"):
        logger.warning(
            "PSS parameter selection: missing SA metrics %s",
            meta["missing_sa_metrics"],
        )
    return params, meta


def assess_patient_clinical_data(
    patient_id: int,
    xlsx_path: Optional[Path] = None,
    *,
    sa_results_dir: Optional[Path] = None,
) -> Dict[str, object]:
    xlsx = Path(xlsx_path or DEFAULT_CLINICAL_DATA_PATH).resolve()
    result: Dict[str, object] = {
        "patient_id": int(patient_id),
        "optimizable": False,
        "missing_required": [],
        "active_targets": [],
        "active_opt_parameters": [],
        "k_parameters": 0,
        "warnings": [],
        "optimization_summary_log": "",
    }
    try:
        patient_ga, patient_metrics = _load_patient_clinical_metrics(patient_id, xlsx)
        targets, timing_targets, _, _ = _assemble_patient_targets(patient_metrics)
        active_metrics = _active_optimization_metrics(targets, timing_targets)
        opt_params, meta = _select_patient_opt_parameters(
            active_metrics,
            sa_results_dir=sa_results_dir,
        )
        result.update(
            {
                "optimizable": True,
                "ga_weeks": float(patient_ga),
                "active_targets": active_metrics,
                "active_opt_parameters": opt_params,
                "k_parameters": len(opt_params),
                "parameter_selection": meta,
                "optimization_summary_log": str(meta.get("log_line", "")),
            }
        )
    except Exception as exc:
        result["missing_required"] = [str(exc)]
        result["warnings"] = [str(exc)]
    return result


def list_optimisable_patient_ids(
    xlsx_path: Optional[Path] = None,
    *,
    sa_results_dir: Optional[Path] = None,
) -> List[int]:
    xlsx = Path(xlsx_path or DEFAULT_CLINICAL_DATA_PATH).resolve()
    rows = _read_first_sheet_rows(xlsx)
    patient_ids: List[int] = []
    for row in rows:
        cod = _maybe_float(row.get("Cod"))
        if not isinstance(cod, (int, float)) or not np.isfinite(float(cod)):
            continue
        patient_id = int(round(float(cod)))
        assessment = assess_patient_clinical_data(
            patient_id,
            xlsx,
            sa_results_dir=sa_results_dir,
        )
        if assessment.get("optimizable"):
            patient_ids.append(patient_id)
    return sorted(set(patient_ids))


def configure_patient_from_clinical_data(patient_id: int, xlsx_path: Path) -> None:
    global PATIENT_ID, PATIENT_GA, PATIENT_METRICS
    global PATIENT_EFW, PATIENT_CPR, PATIENT_IS_IUGR
    global DOMINANCE_RV_LV_TARGET, TARGET_PI_UA, TARGET_PI_MCA, TARGET_CPR
    global TARGETS, OBJECTIVE_WEIGHTS, REPORT_ONLY_TARGETS, PSV_BPM_BY_METRIC
    global CARDIAC_TIMING_TARGETS, CARDIAC_TIMING_REPORT
    global PATIENT_OPT_PARAM_NAMES, PATIENT_PARAM_SELECTION_META, PATIENT_OPTIMIZATION_SUMMARY_LOG

    patient_ga, patient_metrics = _load_patient_clinical_metrics(patient_id, xlsx_path)

    PATIENT_ID = int(patient_id)
    PATIENT_GA = float(patient_ga)
    PATIENT_METRICS = dict(patient_metrics)
    PATIENT_EFW = float(PATIENT_METRICS.get("EFW_ecoIMPACT", float("nan")))
    PATIENT_CPR = _patient_cpr_value(PATIENT_METRICS)
    PATIENT_IS_IUGR = _patient_is_iugr(PATIENT_METRICS)
    DOMINANCE_RV_LV_TARGET = float(
        PATIENT_METRICS.get("DOMINANCE_RV_LV_AREA_RATIO_ED", float("nan"))
    )

    targets, cardiac_timing_targets, cardiac_timing_report, psv_bpm_by_metric = (
        _assemble_patient_targets(PATIENT_METRICS)
    )
    TARGET_PI_UA = float(targets["PI_UA"])
    TARGET_PI_MCA = float(targets["PI_MCA"])
    TARGET_CPR = float(targets["CPR"])
    TARGETS = dict(targets)
    OBJECTIVE_WEIGHTS = {k: 1.0 for k in TARGETS}
    PSV_BPM_BY_METRIC = dict(psv_bpm_by_metric)
    REPORT_ONLY_TARGETS = {}
    CARDIAC_TIMING_TARGETS = dict(cardiac_timing_targets)
    CARDIAC_TIMING_REPORT = dict(cardiac_timing_report)

    active_metrics = _active_optimization_metrics(TARGETS, CARDIAC_TIMING_TARGETS)
    PATIENT_OPT_PARAM_NAMES, PATIENT_PARAM_SELECTION_META = _select_patient_opt_parameters(
        active_metrics
    )
    PATIENT_OPTIMIZATION_SUMMARY_LOG = str(
        PATIENT_PARAM_SELECTION_META.get("log_line", "")
    )

    logger.info("Loaded clinical data from %s", xlsx_path)
    _log_active_target_profile(TARGETS, CARDIAC_TIMING_TARGETS, PSV_BPM_BY_METRIC)
    if PATIENT_OPTIMIZATION_SUMMARY_LOG:
        logger.info("%s", PATIENT_OPTIMIZATION_SUMMARY_LOG)
    if CARDIAC_TIMING_TARGETS:
        logger.info(
            "Cardiac timing active targets: %s",
            ", ".join(f"{k}={v:.4f}s" for k, v in sorted(CARDIAC_TIMING_TARGETS.items())),
        )
    if CARDIAC_TIMING_REPORT:
        logger.info(
            "Cardiac timing report-only: %s",
            ", ".join(f"{k}={v:.4f}" for k, v in sorted(CARDIAC_TIMING_REPORT.items())),
        )
    logger.info(
        "Patient CPR=%.3f (%s)",
        PATIENT_CPR,
        "possible IUGR / brain-sparing" if PATIENT_IS_IUGR else "not suggestive of IUGR",
    )


# ---------------------------------------------------------------------------
# Optimization parameters and groups
# ---------------------------------------------------------------------------

DEFAULT_OPT_PARAM_NAMES = [
    "Parameters.Amref_la",
    "Parameters.Amref_lv",
    "Parameters.Amref_rv",
    "Parameters.Amref_ra",
    "Parameters.BdAoA",
    "Parameters.Bisthm",
    "Parameters.Risthm",
    "Parameters.Cisthm",
    "Parameters.Listhm",
    "Parameters.C_L_br",
    "Parameters.C_R_br",
    "Parameters.Cleg",
    "Parameters.Kdv_fo",
    "Parameters.R_L_br",
    "Parameters.R_R_br",
    "Parameters.Rdv_fo",
    "Parameters.Rfa",
    "Parameters.Rha",
    "Parameters.Rhv",
    "Parameters.Rivc_la",
    "Parameters.Rivc_ra",
    "Parameters.Rlung",
    "Parameters.Rpa",
    "Parameters.Rplac",
    "Parameters.Rplac_prox",
    "Parameters.Rua",
    "Parameters.Vwall_la",
    "Parameters.p_trise_a",
    "Parameters.p_trise_v",
]

PARAMETER_GROUPS = [
    [
        "Parameters.Amref_la",
        "Parameters.Amref_ra",
    ],
    ["Parameters.C_L_br", "Parameters.C_R_br"],
    ["Parameters.R_L_br", "Parameters.R_R_br"],
    ["Parameters.Rivc_la", "Parameters.Rivc_ra"],
]

# ---------------------------------------------------------------------------
# SA configuration
# ---------------------------------------------------------------------------

SA_DIR = _SCRIPT_DIR.parent / "SA"
SA_RESULTS_DIR = SA_DIR / "results_morris_then_sobol"
SA_CONFIG_PATH = SA_DIR / "sa_constraints_config.json"

# Overridable via --sa-results-dir / run_optimization(sa_results_dir=...)
_ACTIVE_SA_RESULTS_DIR: Optional[Path] = None

BOUNDS_VIOLATION_REL_TOL = 1e-9
PENALTY_ACTIVATION_THRESHOLD = 1e-6


# ---------------------------------------------------------------------------
# Bounds and Sobol weights
# ---------------------------------------------------------------------------


def _load_bounds_from_sa_config(param_names: List[str]) -> Dict[str, Tuple[float, float]]:
    if not SA_CONFIG_PATH.exists():
        raise FileNotFoundError(f"SA config not found: {SA_CONFIG_PATH}")

    with open(SA_CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    params_cfg = cfg.get("parameters", {})
    bounds: Dict[str, Tuple[float, float]] = {}
    missing = []

    for pname in param_names:
        meta = params_cfg.get(pname)
        if not meta:
            missing.append(pname)
            continue
        variation = meta.get("variation", {})
        bounds_mult = variation.get("bounds_multiplier")
        if not bounds_mult or len(bounds_mult) != 2:
            missing.append(pname)
            continue
        bounds[pname] = (float(bounds_mult[0]), float(bounds_mult[1]))

    if missing:
        raise KeyError(
            "Missing bounds for parameters in SA config: " + ", ".join(sorted(missing))
        )

    return bounds


def _resolve_sa_results_dir(sa_results_dir: Optional[str] = None) -> Path:
    if sa_results_dir:
        return Path(sa_results_dir).resolve()
    if _ACTIVE_SA_RESULTS_DIR is not None:
        return _ACTIVE_SA_RESULTS_DIR
    return SA_RESULTS_DIR


def _parse_opt_param_names_arg(
    opt_param_names: Optional[str],
    pss_set: Optional[str] = None,
    parameter_sets_json: Optional[str] = None,
) -> List[str]:
    """Resolve active optimization parameters from CLI arguments."""
    if not opt_param_names and not pss_set:
        return list(DEFAULT_OPT_PARAM_NAMES)

    if pss_set:
        sets_path = Path(parameter_sets_json or (_SCRIPT_DIR / "pss_results" / "parameter_sets.json"))
        if not sets_path.exists():
            raise FileNotFoundError(f"Parameter sets file not found: {sets_path}")
        with open(sets_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        set_key = str(pss_set).upper()
        if set_key not in payload.get("sets", {}):
            raise KeyError(f"Unknown PSS set '{pss_set}'. Valid: {list(payload.get('sets', {}))}")
        return list(payload["sets"][set_key]["parameters"])

    assert opt_param_names is not None
    path = Path(opt_param_names)
    if path.suffix.lower() == ".json" and path.exists():
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return [str(p) for p in payload]
        if "sets" in payload and pss_set:
            return _parse_opt_param_names_arg(None, pss_set=pss_set, parameter_sets_json=str(path))
        if "parameters" in payload:
            return [str(p) for p in payload["parameters"]]
        raise ValueError(f"Unrecognized JSON structure in {path}")

    names = [p.strip() for p in opt_param_names.split(",") if p.strip()]
    if not names:
        raise ValueError("--opt-param-names must list at least one parameter")
    for pname in names:
        if not pname.startswith("Parameters."):
            raise ValueError(f"Parameter name must start with 'Parameters.': {pname}")
    return names


def _build_normalization_metadata(
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
) -> Dict[str, object]:
    per_param = {}
    for pname in param_names:
        nom = float(nominal_values[pname])
        lo_m, hi_m = bounds_mult[pname]
        lo_abs = nom * lo_m
        hi_abs = nom * hi_m
        per_param[pname] = {
            "nominal": nom,
            "lo_abs": lo_abs,
            "hi_abs": hi_abs,
            "bounds_multiplier": [lo_m, hi_m],
        }
    return {
        "normalization_scheme": "[0,1]_bound_relative",
        "nominal_x_norm": 0.5,
        "parameters": per_param,
    }


def _check_parameter_bounds_violation(
    abs_by_name: Dict[str, float],
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
    enforce_sa_bounds: bool = True,
) -> bool:
    """Return True when any active parameter is outside SA bounds or non-physical."""
    for pname in param_names:
        val = float(abs_by_name[pname])
        short = pname.replace("Parameters.", "")
        if short.startswith(("R", "C")) or short.startswith("Vwall"):
            if val <= 0.0:
                return True
        if not enforce_sa_bounds:
            continue
        nom = float(nominal_values[pname])
        lo_m, hi_m = bounds_mult[pname]
        lo_abs = nom * lo_m
        hi_abs = nom * hi_m
        span = max(abs(hi_abs - lo_abs), NUMERIC_EPS)
        if val < lo_abs - BOUNDS_VIOLATION_REL_TOL * span:
            return True
        if val > hi_abs + BOUNDS_VIOLATION_REL_TOL * span:
            return True
    return False


def _build_cma_covariance_diagnostics(es) -> Dict[str, object]:
    """Extract condition number, eigenvalues, and covariance matrix from CMA-ES state."""
    C = None
    for attr in ("C",):
        if hasattr(es, attr):
            C = getattr(es, attr)
            break
    if C is None and hasattr(es, "sm") and hasattr(es.sm, "cov"):
        C = es.sm.cov
    if C is None:
        return {
            "covariance_condition_number": None,
            "covariance_eigenvalues": [],
            "covariance_matrix": [],
        }
    C_arr = np.asarray(C, dtype=np.float64)
    if C_arr.ndim != 2 or C_arr.shape[0] != C_arr.shape[1]:
        return {
            "covariance_condition_number": None,
            "covariance_eigenvalues": [],
            "covariance_matrix": [],
        }
    try:
        eigvals = np.linalg.eigvalsh(C_arr)
        eigvals_sorted = np.sort(eigvals)[::-1]
        cond = float(np.linalg.cond(C_arr))
    except Exception:
        return {
            "covariance_condition_number": None,
            "covariance_eigenvalues": [],
            "covariance_matrix": C_arr.tolist(),
        }
    return {
        "covariance_condition_number": cond,
        "covariance_eigenvalues": [float(v) for v in eigvals_sorted],
        "covariance_matrix": C_arr.tolist(),
    }


def _summarize_invalid_rates(eval_log: List[Dict]) -> Dict[str, float]:
    n_evals = len(eval_log)
    if n_evals == 0:
        return {
            "n_invalid_bounds": 0,
            "n_invalid_solver": 0,
            "invalid_rate_bounds": 0.0,
            "invalid_rate_solver": 0.0,
            "penalty_activation_rate": 0.0,
        }
    n_bounds = sum(1 for r in eval_log if r.get("invalid_reason") == "bounds")
    n_solver = sum(1 for r in eval_log if r.get("invalid_reason") == "solver")
    n_penalty = 0
    for rec in eval_log:
        if float(rec.get("objective", 0.0)) >= MOO_OBJECTIVE_FAIL:
            continue
        for field in _PENALTY_SNAPSHOT_FIELDS:
            val = rec.get(field)
            if val is not None and np.isfinite(float(val)) and float(val) > PENALTY_ACTIVATION_THRESHOLD:
                n_penalty += 1
                break
    return {
        "n_invalid_bounds": n_bounds,
        "n_invalid_solver": n_solver,
        "invalid_rate_bounds": float(n_bounds) / float(n_evals),
        "invalid_rate_solver": float(n_solver) / float(n_evals),
        "penalty_activation_rate": float(n_penalty) / float(n_evals),
    }


def _build_sobol_max_st(
    metrics: List[str],
    param_names: List[str],
    sa_results_dir: Optional[Path] = None,
) -> Dict[str, float]:
    sobol = {p: float(SOBOL_ST_FALLBACK) for p in param_names}
    results_dir = sa_results_dir or _resolve_sa_results_dir()

    for metric in metrics:
        csv_path = results_dir / f"sobol_hier_{metric}" / "level1_parameters.csv"
        if not csv_path.exists():
            flat_path = results_dir / f"sobol_stats_{metric}.csv"
            if flat_path.exists():
                try:
                    with open(flat_path, "r", newline="") as f:
                        reader = csv.reader(f)
                        header = next(reader, None)
                        st_col = 3
                        if header and "ST" in header:
                            st_col = header.index("ST")
                        for row in reader:
                            if len(row) <= st_col:
                                continue
                            pname = row[0].strip()
                            if not pname:
                                continue
                            if not pname.startswith("Parameters."):
                                pname = f"Parameters.{pname}"
                            if pname not in sobol:
                                continue
                            try:
                                st_val = float(row[st_col])
                            except Exception:
                                continue
                            if np.isfinite(st_val) and st_val > sobol[pname]:
                                sobol[pname] = st_val
                except Exception as exc:
                    logger.warning("Failed to parse %s: %s", flat_path, exc)
                continue
            logger.warning("Sobol file not found for metric %s: %s", metric, csv_path)
            continue

        try:
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    pname = row.get("Parameter")
                    if pname not in sobol:
                        continue
                    try:
                        st_val = float(row.get("ST", "nan"))
                    except Exception:
                        continue
                    if np.isfinite(st_val) and st_val > sobol[pname]:
                        sobol[pname] = st_val
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", csv_path, exc)

    return sobol


def get_optimization_parameter_setup(
    param_names: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, Tuple[float, float]]]:
    names = list(param_names) if param_names else list(DEFAULT_OPT_PARAM_NAMES)
    bounds = _load_bounds_from_sa_config(names)
    return names, bounds


# ---------------------------------------------------------------------------
# Parameter grouping helpers
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# SA constraint helpers (same as optimize_with_all_constraints_plus_parameters)
# ---------------------------------------------------------------------------

_SA_MARGIN_FACTOR = 0.95
_SA_MARGIN_INVERSE = 1.0 / _SA_MARGIN_FACTOR

SA_RC_COUPLING_PAIRS = (
    ("Parameters.Rplac", "Parameters.Cplac"),
    ("Parameters.Rplac_prox", "Parameters.Cfoo"),
    ("Parameters.Rua", "Parameters.Cua"),
    ("Parameters.Rpa", "Parameters.Cpa"),
)












# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


def _candidate_worker_loop(worker_cfg: Dict, task_q: mp.Queue, result_q: mp.Queue) -> None:
    logging.getLogger("optimise").setLevel(logging.WARNING)
    logging.getLogger("optimize_patient").setLevel(logging.WARNING)
    logging.getLogger("optimize_cco").setLevel(logging.WARNING)
    logging.getLogger("optimize_coronary").setLevel(logging.WARNING)

    interface = _CellMLModel(
        _MODEL_PATH,
        _INCLUDE_DIR,
        _LIB_DIR,
        suppress_solver_stderr=worker_cfg["suppress_solver_stderr"],
    )
    interface.load_model()

    while True:
        task = task_q.get()
        if task is None:
            return

        candidate_idx, x_norm_list = task
        local_eval_log: list = []

        try:
            moo_cfg = worker_cfg.get("moo_assessment_config")
            assessment_config = (
                AssessmentConfig(**moo_cfg) if isinstance(moo_cfg, dict) else None
            )
            evaluation = evaluate_candidate(
                np.asarray(x_norm_list, dtype=np.float64),
                interface,
                worker_cfg["param_names"],
                worker_cfg["nominal_values"],
                worker_cfg["bounds_mult"],
                worker_cfg["targets"],
                worker_cfg["weights"],
                worker_cfg["lambda_dimensionless"],
                worker_cfg["lambda_velocity"],
                worker_cfg["lambda_timing"],
                worker_cfg["t_final"],
                worker_cfg["sim_timeout_s"],
                np.asarray(worker_cfg["x_center_norm"], dtype=np.float64),
                worker_cfg["lambda_cco"],
                worker_cfg["use_cco_constraint"],
                worker_cfg["cco_target"],
                worker_cfg["lambda_cor"],
                worker_cfg["use_coronary_constraint"],
                worker_cfg["coronary_target_fraction"],
                worker_cfg["lambda_dom"],
                worker_cfg["use_dominance_constraint"],
                worker_cfg["dominance_target"],
                worker_cfg["lambda_pressure"],
                worker_cfg["use_pressure_constraint"],
                worker_cfg["lambda_sv"],
                worker_cfg["use_sv_constraint"],
                worker_cfg["sv_lv_target"],
                worker_cfg["sv_rv_target"],
                worker_cfg["hr_target"],
                worker_cfg["lambda_ventricular_pressure"],
                worker_cfg["use_ventricular_pressure_constraint"],
                worker_cfg["ventricular_peak_target_mmhg"],
                worker_cfg["baseline_ventricular_pressure"],
                worker_cfg["baseline_lsc_stats"],
                worker_cfg["Lscini_nominal"],
                worker_cfg["lambda_sarc"],
                worker_cfg["lambda_reg"],
                worker_cfg["lambda_brain"],
                worker_cfg["sarc_band_factor"],
                worker_cfg["use_sarc_reg"],
                worker_cfg["use_param_reg"],
                worker_cfg["use_brain_symmetry"],
                worker_cfg["lambda_ga"],
                worker_cfg["ga_weight"],
                worker_cfg["use_ga_param_reg"],
                worker_cfg["sa_constraint_bundle"],
                worker_cfg["param_groups"],
                worker_cfg["sobol_max_st"],
                worker_cfg["psv_bpm_by_metric"],
                local_eval_log,
                worker_cfg["lambda_cardiac_timing"],
                worker_cfg["use_cardiac_timing_constraint"],
                worker_cfg["cardiac_timing_targets"],
                worker_cfg["cardiac_timing_weights"],
                worker_cfg.get("enforce_parameter_bounds", True),
                assessment_config=assessment_config,
                moo_objective_formulation=worker_cfg.get(
                    "moo_objective_formulation", MOO_OBJECTIVE_FORMULATION_GROUPED
                ),
                moo_objective_names=worker_cfg.get("moo_objective_names"),
                n_obj=worker_cfg.get("n_obj"),
            )

            record = evaluation.record
            result_q.put(
                {
                    "candidate_idx": int(candidate_idx),
                    "ok": True,
                    "loss": float(evaluation.scalar_loss),
                    "record": record,
                    "F": evaluation.F.tolist(),
                    "G": evaluation.G.tolist(),
                    "feasible": bool(evaluation.feasible),
                }
            )
        except Exception as exc:
            result_q.put(
                {
                    "candidate_idx": int(candidate_idx),
                    "ok": False,
                    "error": str(exc),
                }
            )


def _resolve_n_workers(n_workers: Optional[int]) -> int:
    if n_workers is not None and int(n_workers) > 0:
        return max(1, int(n_workers))
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        try:
            return max(1, int(slurm_cpus))
        except (TypeError, ValueError):
            pass
    return 1


def cma_es_default_popsize(n_params: int) -> int:
    """
    CMA-ES theoretical default offspring population size (λ):

        λ = 4 + floor(3 * ln(n))

    where n is the search-space dimension (number of optimized parameters).
    """
    n = max(1, int(n_params))
    return int(4 + math.floor(3 * math.log(n)))


def _resolve_popsize(
    popsize: Optional[int],
    n_workers: int,
    n_params: int,
) -> int:
    """
    CMA-ES candidates per generation.

    Default: ``cma_es_default_popsize(n_params)``.  Allocate ``n_workers`` ≥
    popsize on the cluster so each generation fits in one parallel batch.
    """
    if popsize is not None and int(popsize) > 0:
        return max(1, int(popsize))
    return cma_es_default_popsize(n_params)


def _configure_blas_thread_limits() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")


def _start_worker_pool(
    worker_cfg: Dict, n_workers: int
) -> Tuple[List[mp.Process], mp.Queue, mp.Queue]:
    task_q: mp.Queue = mp.Queue()
    result_q: mp.Queue = mp.Queue()
    procs: List[mp.Process] = []
    for _ in range(n_workers):
        proc = mp.Process(
            target=_candidate_worker_loop,
            args=(worker_cfg, task_q, result_q),
            daemon=True,
        )
        proc.start()
        procs.append(proc)
    return procs, task_q, result_q


def _stop_worker_pool(
    procs: Optional[List[mp.Process]],
    task_q: Optional[mp.Queue],
    n_workers: int,
) -> None:
    if task_q is not None:
        for _ in range(max(0, n_workers)):
            try:
                task_q.put_nowait(None)
            except Exception:
                pass

    for proc in procs or []:
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=3.0)
        if proc.is_alive() and hasattr(proc, "kill"):
            proc.kill()
            proc.join(timeout=1.0)


def _evaluate_generation_candidates(
    solutions: List,
    generation_num: int,
    worker_cfg: Dict,
    n_workers: int,
    hard_eval_timeout_s: int,
    make_failed_record,
    eval_log: list,
    pool_procs: Optional[List[mp.Process]],
    task_q: Optional[mp.Queue],
    result_q: Optional[mp.Queue],
) -> Tuple[List[float], List[mp.Process], mp.Queue, mp.Queue, List[Dict]]:
    n_candidates = len(solutions)
    if pool_procs is None or task_q is None or result_q is None or not all(
        p.is_alive() for p in pool_procs
    ):
        _stop_worker_pool(pool_procs, task_q, len(pool_procs or []))
        pool_procs, task_q, result_q = _start_worker_pool(worker_cfg, n_workers)

    fitnesses = [1e6] * n_candidates
    ordered_records: List[Dict] = [{} for _ in range(n_candidates)]
    completed = [False] * n_candidates

    logger.info(
        "Gen %s: evaluating %s candidates with %s workers...",
        generation_num,
        n_candidates,
        n_workers,
    )

    for i, sol in enumerate(solutions, start=1):
        try:
            task_q.put(
                (i, np.asarray(sol, dtype=np.float64).tolist()),
                timeout=5.0,
            )
        except Exception as exc:
            logger.warning("Could not queue candidate %s: %s", i, exc)
            failed = make_failed_record(sol, {})
            ordered_records[i - 1] = failed
            completed[i - 1] = True

    received = sum(completed)
    while received < n_candidates:
        try:
            result = result_q.get(timeout=hard_eval_timeout_s)
        except queue_mod.Empty:
            logger.warning(
                "Gen %s: parallel eval timed out after %ss (%s/%s results). "
                "Restarting worker pool.",
                generation_num,
                hard_eval_timeout_s,
                received,
                n_candidates,
            )
            for idx, done in enumerate(completed):
                if not done:
                    failed = make_failed_record(solutions[idx], {})
                    ordered_records[idx] = failed
                    fitnesses[idx] = 1e6
                    completed[idx] = True
            _stop_worker_pool(pool_procs, task_q, n_workers)
            pool_procs, task_q, result_q = _start_worker_pool(worker_cfg, n_workers)
            break

        cidx = int(result.get("candidate_idx", -1))
        if cidx < 1 or cidx > n_candidates or completed[cidx - 1]:
            continue

        pos = cidx - 1
        completed[pos] = True
        received += 1
        logger.info(
            "Gen %s: candidate %s/%s done",
            generation_num,
            cidx,
            n_candidates,
        )

        if not result.get("ok", False):
            logger.warning(
                "Candidate %s evaluation failed in worker: %s.",
                cidx,
                result.get("error", "unknown error"),
            )
            ordered_records[pos] = make_failed_record(solutions[pos], {})
            fitnesses[pos] = 1e6
        else:
            fitnesses[pos] = float(result["loss"])
            rec = result.get("record")
            if isinstance(rec, dict):
                ordered_records[pos] = rec

    for rec in ordered_records:
        eval_log.append(rec)

    return fitnesses, pool_procs, task_q, result_q, ordered_records


def _evaluate_generation_batch(
    solutions: np.ndarray,
    generation_num: int,
    worker_cfg: Dict,
    n_workers: int,
    hard_eval_timeout_s: int,
    make_failed_record,
    eval_log: list,
    pool_procs: Optional[List[mp.Process]],
    task_q: Optional[mp.Queue],
    result_q: Optional[mp.Queue],
    *,
    n_obj: int,
    n_constr: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[mp.Process], mp.Queue, mp.Queue]:
    """
    Parallel batch evaluation for pymoo NSGA-II (single worker pool, no nesting).
    """
    X = np.asarray(solutions, dtype=np.float64)
    if X.ndim == 0:
        raise ValueError("Batch evaluation received an empty candidate matrix.")
    if X.ndim == 1:
        n_var = len(worker_cfg.get("param_names") or [])
        if n_var > 0 and X.shape[0] == n_var:
            X = X.reshape(1, n_var)
        else:
            X = X.reshape(1, -1)
    n_candidates = int(X.shape[0])

    (
        _fitnesses,
        pool_procs,
        task_q,
        result_q,
        ordered_records,
    ) = _evaluate_generation_candidates(
        [X[i] for i in range(n_candidates)],
        generation_num,
        worker_cfg,
        n_workers,
        hard_eval_timeout_s,
        make_failed_record,
        eval_log,
        pool_procs,
        task_q,
        result_q,
    )

    F = np.full((n_candidates, n_obj), MOO_OBJECTIVE_FAIL, dtype=np.float64)
    G = np.full((n_candidates, n_constr), CONSTRAINT_VIOLATION_LARGE, dtype=np.float64)
    records: List[Dict] = []

    for i, rec in enumerate(ordered_records):
        if isinstance(rec, dict) and rec.get("moo_F") is not None:
            F[i] = np.asarray(rec["moo_F"], dtype=np.float64)
            G[i] = np.asarray(rec["moo_G"], dtype=np.float64)
        records.append(rec if isinstance(rec, dict) else {})

    if F.ndim == 1:
        F = F.reshape(1, -1)
    if G.ndim == 1:
        G = G.reshape(1, -1)

    return F, G, records, pool_procs, task_q, result_q


def _safe_model_array(model, component: str, variable: str) -> Optional[np.ndarray]:
    try:
        return np.asarray(model.getVariable(component, variable), dtype=np.float64)
    except Exception:
        return None


def _compute_last_cycle_pressure_and_ventricular_metrics(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
) -> Dict[str, float]:
    metrics = {
        "mean_p_la": float("nan"),
        "mean_p_ra": float("nan"),
        "lv_edv": float("nan"),
        "lv_esv": float("nan"),
        "lv_ef": float("nan"),
        "rv_edv": float("nan"),
        "rv_esv": float("nan"),
        "rv_ef": float("nan"),
    }

    if t_arr.size < 4 or not np.isfinite(T_cardiac) or T_cardiac <= 0:
        return metrics

    mask = _last_cycle_mask(t_arr, T_cardiac)
    if np.sum(mask) < 4:
        return metrics

    la_pi = _safe_model_array(model, "LA", "Pi")
    ra_pi = _safe_model_array(model, "RA", "Pi")
    lv_v = _safe_model_array(model, "LV", "Vcav")
    rv_v = _safe_model_array(model, "RV", "Vcav")

    def _cycle_slice(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        n = min(arr.size, t_arr.size)
        if n < 4:
            return None
        arr_n = arr[:n]
        mask_n = mask[:n]
        if np.sum(mask_n) < 4:
            return None
        return arr_n[mask_n]

    la_cycle = _cycle_slice(la_pi)
    ra_cycle = _cycle_slice(ra_pi)
    lv_cycle = _cycle_slice(lv_v)
    rv_cycle = _cycle_slice(rv_v)

    if la_cycle is not None:
        metrics["mean_p_la"] = float(np.mean(la_cycle))
    if ra_cycle is not None:
        metrics["mean_p_ra"] = float(np.mean(ra_cycle))

    for prefix, cyc in (("lv", lv_cycle), ("rv", rv_cycle)):
        if cyc is None:
            continue
        edv = float(np.max(cyc))
        esv = float(np.min(cyc))
        if np.isfinite(edv) and edv > NUMERIC_EPS and np.isfinite(esv):
            ef = (edv - esv) / edv
        else:
            ef = float("nan")
        metrics[f"{prefix}_edv"] = edv
        metrics[f"{prefix}_esv"] = esv
        metrics[f"{prefix}_ef"] = float(ef)

    return metrics


def classify_biomarker_category(metric_name: str) -> str:
    """
    Classify a clinical target for category-based loss weighting.

    Returns ``dimensionless`` (PI, RI, CPR, and other ratio-style indices) or
    ``velocity`` (PSV, EDV, TAMXV, ductus venosus waveform peaks).
    """
    name = str(metric_name)
    if name == "CPR" or name.startswith("PI_") or name.startswith("RI_"):
        return "dimensionless"
    if (
        name.startswith("PSV_")
        or name.startswith("EDV_")
        or name.startswith("TAMXV")
        or name in VELOCITY_TARGET_METRICS
    ):
        return "velocity"
    logger.warning(
        "Unknown biomarker category for '%s'; treating as dimensionless.", name
    )
    return "dimensionless"


def classify_biomarker_group(metric_name: str) -> str:
    """
    Classify a clinical target into one of three calibration groups.

    Returns ``angle_independent`` (CPR, PI, RI), ``angle_dependent`` (PSV, EDV,
    DV peaks), or ``timing`` (ICT_LV, ET_LV, IRT_LV).
    """
    name = str(metric_name)
    if name in CARDIAC_TIMING_ACTIVE_KEYS:
        return "timing"
    if classify_biomarker_category(name) == "velocity":
        return "angle_dependent"
    return "angle_independent"


def resolve_optimization_exclusions(
    exclude_targets: Optional[List[str]] = None,
    *,
    angle_independent_only: bool = False,
) -> List[str]:
    """Merge manual target exclusions with velocity metrics when requested."""
    excluded = list(dict.fromkeys(exclude_targets or []))
    if angle_independent_only:
        for metric in sorted(VELOCITY_TARGET_METRICS):
            if metric in TARGETS and metric not in excluded:
                excluded.append(metric)
    return excluded


def _pss_active_metrics(
    active_targets: Dict[str, float],
    cardiac_timing_targets: Dict[str, float],
    *,
    angle_independent_only: bool,
) -> List[str]:
    """Biomarkers used for PSS parameter ranking and K = n_biomarkers + n_penalties."""
    if angle_independent_only:
        return sorted(
            k
            for k in active_targets
            if classify_biomarker_group(k) == "angle_independent"
        )
    return _active_optimization_metrics(active_targets, cardiac_timing_targets)


def partition_targets_by_category(
    targets: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Split active targets into dimensionless vs velocity groups."""
    dimensionless: Dict[str, float] = {}
    velocity: Dict[str, float] = {}
    for name, value in targets.items():
        if classify_biomarker_category(name) == "velocity":
            velocity[name] = value
        else:
            dimensionless[name] = value
    return dimensionless, velocity


def partition_targets_by_group(
    targets: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Split active Doppler targets into angle-independent, angle-dependent, timing."""
    angle_independent: Dict[str, float] = {}
    angle_dependent: Dict[str, float] = {}
    timing: Dict[str, float] = {}
    for name, value in targets.items():
        group = classify_biomarker_group(name)
        if group == "angle_dependent":
            angle_dependent[name] = value
        elif group == "timing":
            timing[name] = value
        else:
            angle_independent[name] = value
    return angle_independent, angle_dependent, timing


def _biomarker_error_scale(target_val: float) -> float:
    """
    Normalization scale for relative biomarker loss: max(|target|, floor).
    """
    scale = abs(float(target_val))
    if scale > NUMERIC_EPS:
        return scale
    return BIOMARKER_RELATIVE_SCALE_FLOOR


def _single_biomarker_squared_error(
    metric: str,
    model_val: float,
    target_val: float,
) -> float:
    """
    Per-metric squared error, always scale-invariant.

    Prefer z-score form when ``BIOMARKER_TARGET_SIGMA[metric]`` is set:
        J = ((model − target) / sigma)²

    Otherwise relative (normalized) squared error:
        J = ((model − target) / scale)²
    with ``scale = max(|target|, floor)``.
    """
    residual = float(model_val) - float(target_val)
    sigma = BIOMARKER_TARGET_SIGMA.get(metric)
    if sigma is not None and np.isfinite(float(sigma)) and float(sigma) > NUMERIC_EPS:
        z = residual / float(sigma)
        return z * z

    scale = _biomarker_error_scale(target_val)
    rel = residual / scale
    return rel * rel


def _collect_group_squared_errors(
    model_vals: Dict[str, float],
    targets: Dict[str, float],
    weights: Dict[str, float],
    *,
    group: Optional[str] = None,
) -> List[float]:
    """Per-metric weighted squared errors for metrics in ``targets``."""
    terms: List[float] = []
    for metric, target_val in targets.items():
        if group is not None and classify_biomarker_group(metric) != group:
            continue
        if metric not in model_vals:
            continue
        model_val = model_vals[metric]
        if not np.isfinite(float(model_val)):
            continue
        per_target_weight = weights.get(metric, 1.0)
        err = _single_biomarker_squared_error(metric, model_val, target_val)
        terms.append(float(per_target_weight) * err)
    return terms


def _mean_squared_error_terms(terms: List[float]) -> float:
    return float(np.mean(terms)) if terms else 0.0


def compute_grouped_biomarker_loss(
    model_vals: Dict[str, float],
    targets: Dict[str, float],
    weights: Dict[str, float],
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
    *,
    timing_targets: Optional[Dict[str, float]] = None,
    timing_model_vals: Optional[Dict[str, float]] = None,
    timing_weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Assemble the primary biomarker loss across three calibration groups.

    L_biomarkers = λ_dim · mean(J_dim) + λ_vel · mean(J_vel) + λ_timing · mean(J_timing)

    Group means use only active patient targets. Empty groups contribute 0.

    Returns
    -------
    primary_loss, loss_dimensionless, loss_velocity, loss_timing,
    mean_angle_independent, mean_angle_dependent, mean_timing
    """
    f1_terms = _collect_group_squared_errors(
        model_vals, targets, weights, group="angle_independent"
    )
    f2_terms = _collect_group_squared_errors(
        model_vals, targets, weights, group="angle_dependent"
    )
    f3_terms: List[float] = []
    timing_targets = timing_targets or {}
    timing_model_vals = timing_model_vals or {}
    tw = timing_weights or {}
    for metric, target_val in timing_targets.items():
        sim_val = timing_model_vals.get(metric, float("nan"))
        if not np.isfinite(float(sim_val)):
            continue
        err = _single_biomarker_squared_error(metric, float(sim_val), target_val)
        f3_terms.append(float(tw.get(metric, 1.0)) * err)

    mean_angle_independent = _mean_squared_error_terms(f1_terms)
    mean_angle_dependent = _mean_squared_error_terms(f2_terms)
    mean_timing = _mean_squared_error_terms(f3_terms)

    loss_dimensionless = float(lambda_dimensionless) * mean_angle_independent
    loss_velocity = float(lambda_velocity) * mean_angle_dependent
    loss_timing = float(lambda_timing) * mean_timing
    primary_loss = loss_dimensionless + loss_velocity + loss_timing
    return (
        primary_loss,
        loss_dimensionless,
        loss_velocity,
        loss_timing,
        mean_angle_independent,
        mean_angle_dependent,
        mean_timing,
    )


def compute_categorized_biomarker_loss(
    model_vals: Dict[str, float],
    targets: Dict[str, float],
    weights: Dict[str, float],
    lambda_dimensionless: float,
    lambda_velocity: float,
) -> Tuple[float, float, float, float, float]:
    """Backward-compatible wrapper (timing group omitted; uses per-group sums)."""
    f1_terms = _collect_group_squared_errors(
        model_vals, targets, weights, group="angle_independent"
    )
    f2_terms = _collect_group_squared_errors(
        model_vals, targets, weights, group="angle_dependent"
    )
    sum_dimensionless = float(sum(f1_terms))
    sum_velocity = float(sum(f2_terms))
    loss_dimensionless = float(lambda_dimensionless) * sum_dimensionless
    loss_velocity = float(lambda_velocity) * sum_velocity
    primary_loss = loss_dimensionless + loss_velocity
    return (
        primary_loss,
        loss_dimensionless,
        loss_velocity,
        sum_dimensionless,
        sum_velocity,
    )


# ---------------------------------------------------------------------------
# Shared candidate evaluation (CMA-ES scalar + MOO F/G)
# ---------------------------------------------------------------------------

MOO_OBJECTIVE_FAIL = 1e6
MOO_N_OBJECTIVES = 3
MOO_OBJECTIVE_FORMULATION_GROUPED = "grouped"
MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER = "per_biomarker"
MOO_GROUPED_OBJECTIVE_NAMES = ("angle_independent", "angle_dependent", "lv_timing")


@dataclass
class MooObjectivePlan:
    formulation: str
    objective_names: List[str]
    n_obj: int


def _lambda_for_biomarker_group(
    group: str,
    *,
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
) -> float:
    if group == "angle_dependent":
        return float(lambda_velocity)
    if group == "timing":
        return float(lambda_timing)
    return float(lambda_dimensionless)


def _ordered_per_biomarker_metrics(
    targets: Dict[str, float],
    timing_targets: Dict[str, float],
) -> List[str]:
    angle_independent = sorted(
        k for k in targets if classify_biomarker_group(k) == "angle_independent"
    )
    angle_dependent = sorted(
        k for k in targets if classify_biomarker_group(k) == "angle_dependent"
    )
    timing_order = [k for k in CARDIAC_TIMING_ACTIVE_KEYS if k in timing_targets]
    return angle_independent + angle_dependent + timing_order


def resolve_moo_objective_plan(
    targets: Dict[str, float],
    cardiac_timing_targets: Dict[str, float],
    *,
    use_cardiac_timing_constraint: bool,
    formulation: str = MOO_OBJECTIVE_FORMULATION_GROUPED,
) -> MooObjectivePlan:
    """Build stable MOO objective names and dimension from active patient targets."""
    mode = str(formulation).strip().lower()
    if mode not in (
        MOO_OBJECTIVE_FORMULATION_GROUPED,
        MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
    ):
        raise ValueError(
            f"Unsupported MOO objective formulation '{formulation}'. "
            f"Use '{MOO_OBJECTIVE_FORMULATION_GROUPED}' or "
            f"'{MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER}'."
        )

    timing_targets = (
        dict(cardiac_timing_targets)
        if use_cardiac_timing_constraint and cardiac_timing_targets
        else {}
    )
    if mode == MOO_OBJECTIVE_FORMULATION_GROUPED:
        objective_names = list(MOO_GROUPED_OBJECTIVE_NAMES)
    else:
        objective_names = _ordered_per_biomarker_metrics(targets, timing_targets)
        if not objective_names:
            raise ValueError("No active biomarker targets for per-biomarker MOO objectives")

    return MooObjectivePlan(
        formulation=mode,
        objective_names=objective_names,
        n_obj=len(objective_names),
    )


def compute_per_biomarker_objectives(
    model_vals: Dict[str, float],
    targets: Dict[str, float],
    weights: Dict[str, float],
    objective_names: Sequence[str],
    *,
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
    timing_targets: Optional[Dict[str, float]] = None,
    timing_model_vals: Optional[Dict[str, float]] = None,
    timing_weights: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """
    One MOO objective per active biomarker (category lambda applied per metric).

    Returns F plus unweighted group means for logging compatibility.
    """
    timing_targets = timing_targets or {}
    timing_model_vals = timing_model_vals or {}
    tw = timing_weights or {}
    all_targets = dict(targets)
    all_targets.update(timing_targets)
    all_model_vals = dict(model_vals)
    all_model_vals.update(
        {
            k: float(timing_model_vals.get(k, float("nan")))
            for k in timing_targets
        }
    )
    all_weights = dict(weights)
    all_weights.update({k: float(tw.get(k, 1.0)) for k in timing_targets})

    f_values: List[float] = []
    f1_terms: List[float] = []
    f2_terms: List[float] = []
    f3_terms: List[float] = []

    for metric in objective_names:
        target_val = all_targets.get(metric)
        if target_val is None:
            raise ValueError(f"Objective metric '{metric}' has no active patient target")
        model_val = all_model_vals.get(metric, float("nan"))
        if not np.isfinite(float(model_val)):
            raise ValueError(f"Non-finite model value for objective metric '{metric}'")
        group = classify_biomarker_group(metric)
        lam = _lambda_for_biomarker_group(
            group,
            lambda_dimensionless=lambda_dimensionless,
            lambda_velocity=lambda_velocity,
            lambda_timing=lambda_timing,
        )
        err = _single_biomarker_squared_error(metric, float(model_val), float(target_val))
        weighted_err = float(all_weights.get(metric, 1.0)) * err
        f_values.append(float(lam) * weighted_err)
        if group == "angle_independent":
            f1_terms.append(weighted_err)
        elif group == "angle_dependent":
            f2_terms.append(weighted_err)
        else:
            f3_terms.append(weighted_err)

    F = np.asarray(f_values, dtype=np.float64)
    return (
        F,
        _mean_squared_error_terms(f1_terms),
        _mean_squared_error_terms(f2_terms),
        _mean_squared_error_terms(f3_terms),
    )


def compute_moo_objectives(
    model_vals: Dict[str, float],
    targets: Dict[str, float],
    weights: Dict[str, float],
    *,
    formulation: str,
    objective_names: Sequence[str],
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
    timing_targets: Optional[Dict[str, float]] = None,
    timing_model_vals: Optional[Dict[str, float]] = None,
    timing_weights: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """Dispatch MOO objective computation for grouped or per-biomarker formulation."""
    mode = str(formulation).strip().lower()
    if mode == MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER:
        return compute_per_biomarker_objectives(
            model_vals,
            targets,
            weights,
            objective_names,
            lambda_dimensionless=lambda_dimensionless,
            lambda_velocity=lambda_velocity,
            lambda_timing=lambda_timing,
            timing_targets=timing_targets,
            timing_model_vals=timing_model_vals,
            timing_weights=timing_weights,
        )
    return compute_biomarker_group_objectives(
        model_vals,
        targets,
        weights,
        lambda_dimensionless=lambda_dimensionless,
        lambda_velocity=lambda_velocity,
        lambda_timing=lambda_timing,
        timing_targets=timing_targets,
        timing_model_vals=timing_model_vals,
        timing_weights=timing_weights,
    )


@dataclass
class CandidateEvaluation:
    scalar_loss: float
    F: np.ndarray
    G: np.ndarray
    record: Dict[str, Any]
    feasible: bool
    f_angle_independent: float
    f_angle_dependent: float
    f_timing: float


def _default_moo_assessment_config(
    *,
    use_cco_constraint: bool,
    use_coronary_constraint: bool,
    use_dominance_constraint: bool,
    use_pressure_constraint: bool,
    use_sv_constraint: bool,
    use_ventricular_pressure_constraint: bool,
    ventricular_peak_target_mmhg: float,
    peak_tolerance_mmhg: float = 5.0,
) -> AssessmentConfig:
    return AssessmentConfig(
        peak_target_mmhg=ventricular_peak_target_mmhg,
        peak_tolerance_mmhg=peak_tolerance_mmhg,
        use_cco_constraint=use_cco_constraint,
        use_coronary_constraint=use_coronary_constraint,
        use_dominance_constraint=use_dominance_constraint,
        use_pressure_constraint=use_pressure_constraint,
        use_sv_constraint=use_sv_constraint,
        use_ventricular_pressure_constraint=use_ventricular_pressure_constraint,
    )


def compute_biomarker_group_objectives(
    model_vals: Dict[str, float],
    targets: Dict[str, float],
    weights: Dict[str, float],
    *,
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
    timing_targets: Optional[Dict[str, float]] = None,
    timing_model_vals: Optional[Dict[str, float]] = None,
    timing_weights: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Three MOO objectives: angle-independent Doppler, angle-dependent Doppler, LV timing.

    Physiology penalties are excluded from F. MPI_LV is never included.
    """
    f1_terms = _collect_group_squared_errors(
        model_vals, targets, weights, group="angle_independent"
    )
    f2_terms = _collect_group_squared_errors(
        model_vals, targets, weights, group="angle_dependent"
    )
    f3_terms: List[float] = []
    timing_targets = timing_targets or {}
    timing_model_vals = timing_model_vals or {}
    tw = timing_weights or {}
    for metric, target_val in timing_targets.items():
        sim_val = timing_model_vals.get(metric, float("nan"))
        if not np.isfinite(float(sim_val)):
            continue
        err = _single_biomarker_squared_error(metric, float(sim_val), target_val)
        f3_terms.append(float(tw.get(metric, 1.0)) * err)

    if not f1_terms and not f2_terms and not f3_terms:
        raise ValueError("No active biomarker targets for MOO objectives")

    f_angle_independent = _mean_squared_error_terms(f1_terms)
    f_angle_dependent = _mean_squared_error_terms(f2_terms)
    f_timing = _mean_squared_error_terms(f3_terms)

    F = np.array(
        [
            float(lambda_dimensionless) * f_angle_independent,
            float(lambda_velocity) * f_angle_dependent,
            float(lambda_timing) * f_timing,
        ],
        dtype=np.float64,
    )
    return F, f_angle_independent, f_angle_dependent, f_timing


def _failed_candidate_evaluation(
    record: Dict[str, Any],
    assessment_config: AssessmentConfig,
    *,
    n_obj: int = MOO_N_OBJECTIVES,
    invalid_reason: Optional[str] = None,
) -> CandidateEvaluation:
    G = failed_constraint_vector()
    F = np.full(n_obj, MOO_OBJECTIVE_FAIL, dtype=np.float64)
    record = dict(record)
    record["objective"] = float(MOO_OBJECTIVE_FAIL)
    if invalid_reason:
        record["invalid_reason"] = str(invalid_reason)
    record["feasible"] = False
    record["moo_F"] = F.tolist()
    record["moo_G"] = G.tolist()
    return CandidateEvaluation(
        scalar_loss=float(MOO_OBJECTIVE_FAIL),
        F=F,
        G=G,
        record=record,
        feasible=False,
        f_angle_independent=float(MOO_OBJECTIVE_FAIL),
        f_angle_dependent=float(MOO_OBJECTIVE_FAIL),
        f_timing=float(MOO_OBJECTIVE_FAIL),
    )


def evaluate_candidate(
    x_norm: np.ndarray,
    interface,
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
    targets: Dict[str, float],
    weights: Dict[str, float],
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
    t_final: float,
    sim_timeout_s: int,
    x_center_norm: np.ndarray,
    # CCO constraint
    lambda_cco: float,
    use_cco_constraint: bool,
    cco_target: float,
    # Coronary constraint
    lambda_cor: float,
    use_coronary_constraint: bool,
    coronary_target_fraction: float,
    # Dominance constraint
    lambda_dom: float,
    use_dominance_constraint: bool,
    dominance_target: float,
    # Atrial pressure ordering constraint
    lambda_pressure: float,
    use_pressure_constraint: bool,
    # Stroke volume constraints
    lambda_sv: float,
    use_sv_constraint: bool,
    sv_lv_target: float,
    sv_rv_target: float,
    hr_target: float,
    # Ventricular pressure constraints
    lambda_ventricular_pressure: float,
    use_ventricular_pressure_constraint: bool,
    ventricular_peak_target_mmhg: float,
    baseline_ventricular_pressure: Dict[str, object],
    # Regularization
    baseline_lsc_stats: Dict[str, Dict[str, float]],
    Lscini_nominal: float,
    lambda_sarc: float,
    lambda_reg: float,
    lambda_brain: float,
    sarc_band_factor: float,
    use_sarc_reg: bool,
    use_param_reg: bool,
    use_brain_symmetry: bool,
    # GA-scaled parameter penalty
    lambda_ga: float,
    ga_weight: float,
    use_ga_param_reg: bool,
    sa_constraint_bundle: Dict[str, object],
    # Grouping and Sobol
    param_groups: List[List[str]],
    sobol_max_st: Dict[str, float],
    psv_bpm_by_metric: Dict[str, float],
    eval_log: list,
    # Cardiac timing (ICT / ET / IRT active; MPI report-only)
    lambda_cardiac_timing: float,
    use_cardiac_timing_constraint: bool,
    cardiac_timing_targets: Dict[str, float],
    cardiac_timing_weights: Dict[str, float],
    # When False, SA bounds_multiplier limits are not enforced; only R/C/Vwall > 0.
    # bounds_mult still defines the [0,1] normalization scale (x=0.5 at nominal).
    enforce_parameter_bounds: bool = True,
    # MOO (computed for all paths; used by NSGA-II when enabled)
    assessment_config: Optional[AssessmentConfig] = None,
    moo_objective_formulation: str = MOO_OBJECTIVE_FORMULATION_GROUPED,
    moo_objective_names: Optional[Sequence[str]] = None,
    n_obj: Optional[int] = None,
) -> CandidateEvaluation:
    if assessment_config is None:
        assessment_config = _default_moo_assessment_config(
            use_cco_constraint=use_cco_constraint,
            use_coronary_constraint=use_coronary_constraint,
            use_dominance_constraint=use_dominance_constraint,
            use_pressure_constraint=use_pressure_constraint,
            use_sv_constraint=use_sv_constraint,
            use_ventricular_pressure_constraint=use_ventricular_pressure_constraint,
            ventricular_peak_target_mmhg=ventricular_peak_target_mmhg,
        )
    if moo_objective_names is None:
        moo_plan = resolve_moo_objective_plan(
            targets,
            cardiac_timing_targets,
            use_cardiac_timing_constraint=use_cardiac_timing_constraint,
            formulation=moo_objective_formulation,
        )
        moo_objective_names = moo_plan.objective_names
        resolved_n_obj = moo_plan.n_obj
    else:
        resolved_n_obj = len(moo_objective_names)
    if n_obj is None:
        n_obj = resolved_n_obj
    elif n_obj != resolved_n_obj:
        raise ValueError(
            f"MOO objective count mismatch: n_obj={n_obj} but plan has {resolved_n_obj} objectives"
        )
    timing_in_primary = bool(
        use_cardiac_timing_constraint and cardiac_timing_targets and lambda_timing > 0.0
    )

    abs_by_name, grouped_x_norm = _apply_parameter_groups(
        x_norm,
        param_names,
        nominal_values,
        bounds_mult,
        param_groups,
    )

    try:
        if _check_parameter_bounds_violation(
            abs_by_name,
            param_names,
            nominal_values,
            bounds_mult,
            enforce_sa_bounds=enforce_parameter_bounds,
        ):
            fail_rec = {p: float(abs_by_name[p]) for p in param_names}
            fail_rec["objective"] = float(MOO_OBJECTIVE_FAIL)
            return _failed_candidate_evaluation(
                fail_rec, assessment_config, n_obj=n_obj, invalid_reason="bounds"
            )

        interface.model.resetStatesAndConstants()
        candidate_params, sa_meta = _apply_sa_constraints(abs_by_name, sa_constraint_bundle)
        rc_coupled_params = sa_meta.get("rc_coupled_params", {})

        effective_by_name = {p: float(candidate_params.get(p, abs_by_name[p])) for p in param_names}
        if _check_parameter_bounds_violation(
            effective_by_name,
            param_names,
            nominal_values,
            bounds_mult,
            enforce_sa_bounds=enforce_parameter_bounds,
        ):
            fail_rec = {p: float(effective_by_name[p]) for p in param_names}
            fail_rec["objective"] = float(MOO_OBJECTIVE_FAIL)
            return _failed_candidate_evaluation(
                fail_rec, assessment_config, n_obj=n_obj, invalid_reason="bounds"
            )

        interface.set_parameters(candidate_params)

        abs_values_effective = np.asarray(
            [candidate_params[p] for p in param_names], dtype=np.float64
        )
        x_norm_effective = _absolute_to_normalized(
            abs_values_effective, param_names, nominal_values, bounds_mult
        )

        success = interface.run_simulation(t_final=t_final, timeout_s=sim_timeout_s)
        if not success:
            fail_rec = {p: float(abs_by_name[p]) for p in param_names}
            fail_rec["objective"] = float(MOO_OBJECTIVE_FAIL)
            return _failed_candidate_evaluation(
                fail_rec, assessment_config, n_obj=n_obj, invalid_reason="solver"
            )

        outputs_raw = _drop_deprecated_dv_aliases(interface.extract_outputs())
        outputs = dict(outputs_raw)
        if any(k in VELOCITY_TARGET_METRICS for k in targets):
            outputs.update(
                _compute_velocity_overlays(
                    interface,
                    outputs_raw,
                    candidate_params,
                    param_names,
                    psv_bpm_by_metric,
                )
            )

        t_arr = np.asarray(interface.model.t)
        T_cardiac = float(interface.model.getConstant("Parameters", "T"))

        # Primary objective
        model_vals = {}
        for metric in targets:
            val = outputs.get(metric, float("nan"))
            if np.isnan(val):
                fail_rec = {p: float(abs_by_name[p]) for p in param_names}
                fail_rec["objective"] = float(MOO_OBJECTIVE_FAIL)
                return _failed_candidate_evaluation(
                    fail_rec, assessment_config, n_obj=n_obj, invalid_reason="solver"
                )
            model_vals[metric] = val

        cardiac_timing_penalty = 0.0
        cardiac_timing_sim: Dict[str, float] = {}
        cardiac_timing_report: Dict[str, float] = {}
        if use_cardiac_timing_constraint and cardiac_timing_targets:
            (
                cardiac_timing_penalty,
                cardiac_timing_sim,
                cardiac_timing_report,
            ) = compute_cardiac_timing_penalty(
                interface.model,
                t_arr,
                T_cardiac,
                cardiac_timing_targets,
                cardiac_timing_weights,
            )

        timing_model_vals = {
            k: float(cardiac_timing_sim.get(k, float("nan")))
            for k in CARDIAC_TIMING_ACTIVE_KEYS
        }
        timing_targets_for_loss = (
            dict(cardiac_timing_targets) if timing_in_primary else {}
        )
        try:
            (
                primary_loss,
                loss_dimensionless,
                loss_velocity,
                loss_timing,
                mean_angle_independent,
                mean_angle_dependent,
                mean_timing,
            ) = compute_grouped_biomarker_loss(
                model_vals,
                targets,
                weights,
                lambda_dimensionless,
                lambda_velocity,
                lambda_timing,
                timing_targets=timing_targets_for_loss,
                timing_model_vals=timing_model_vals,
                timing_weights=cardiac_timing_weights,
            )
        except ValueError:
            fail_rec = {p: float(abs_by_name[p]) for p in param_names}
            fail_rec["objective"] = float(MOO_OBJECTIVE_FAIL)
            return _failed_candidate_evaluation(
                fail_rec, assessment_config, n_obj=n_obj, invalid_reason="solver"
            )

        # CCO stability constraint
        cco_penalty = 0.0
        cco_sim_val = co_lv_val = co_rv_val = float("nan")
        if use_cco_constraint:
            cco_penalty, cco_sim_val, co_lv_val, co_rv_val = compute_cco_penalty(
                interface.model, t_arr, T_cardiac, cco_target
            )

        # Coronary flow fraction constraint
        cor_penalty = 0.0
        fraction_sim = q_cor_val = q_lvo_val = q_rvo_val = float("nan")
        if use_coronary_constraint:
            cor_penalty, fraction_sim, q_cor_val, q_lvo_val, q_rvo_val = compute_coronary_penalty(
                interface.model, t_arr, T_cardiac, coronary_target_fraction
            )

        # RV/LV dominance constraint
        dominance_penalty = 0.0
        dominance_ratio = float("nan")
        co_lv_metric = co_lv_val
        co_rv_metric = co_rv_val
        if not np.isfinite(co_lv_metric):
            co_lv_metric = float(outputs_raw.get("CO_LV", float("nan")))
        if not np.isfinite(co_rv_metric):
            co_rv_metric = float(outputs_raw.get("CO_RV", float("nan")))
        if use_dominance_constraint:
            if not np.isfinite(co_lv_metric) or not np.isfinite(co_rv_metric) or co_lv_metric <= 0.0:
                fail_rec = {p: float(abs_by_name[p]) for p in param_names}
                fail_rec["objective"] = float(MOO_OBJECTIVE_FAIL)
                return _failed_candidate_evaluation(
                    fail_rec, assessment_config, n_obj=n_obj, invalid_reason="solver"
                )
            dominance_ratio = co_rv_metric / co_lv_metric
            dominance_penalty = ((dominance_ratio - dominance_target) / dominance_target) ** 2

        pressure_metrics = _compute_last_cycle_pressure_and_ventricular_metrics(
            interface.model,
            t_arr,
            T_cardiac,
        )

        # Heavy penalty when mean left atrial pressure is not below mean right atrial pressure.
        pressure_penalty = 0.0
        mean_p_la = float(pressure_metrics["mean_p_la"])
        mean_p_ra = float(pressure_metrics["mean_p_ra"])
        if use_pressure_constraint:
            if not np.isfinite(mean_p_la) or not np.isfinite(mean_p_ra):
                pressure_penalty = 1e3
            elif mean_p_la >= mean_p_ra:
                denom = max(abs(mean_p_ra), 1.0)
                pressure_penalty = ((mean_p_la - mean_p_ra) / denom) ** 2

        lv_edv = float(pressure_metrics["lv_edv"])
        rv_edv = float(pressure_metrics["rv_edv"])
        lv_ef = float(pressure_metrics["lv_ef"])
        rv_ef = float(pressure_metrics["rv_ef"])

        sv_penalty = 0.0
        sv_lv_sim = sv_rv_sim = float("nan")
        sv_lv_penalty_term = sv_rv_penalty_term = float("nan")
        sv_rv_dominance_fraction = float("nan")
        cco_sim_from_sv = float("nan")
        if use_sv_constraint:
            (
                sv_penalty,
                sv_lv_sim,
                sv_rv_sim,
                sv_lv_penalty_term,
                sv_rv_penalty_term,
                sv_rv_dominance_fraction,
                cco_sim_from_sv,
            ) = compute_stroke_volume_penalty(
                interface.model,
                t_arr,
                T_cardiac,
                sv_lv_target,
                sv_rv_target,
            )

        ventricular_pressure_penalty = 0.0
        ventricular_peak_penalty = ventricular_baseline_wave_penalty = float("nan")
        lv_p_max = rv_p_max = float("nan")
        lv_pressure_wave_penalty = rv_pressure_wave_penalty = float("nan")
        if use_ventricular_pressure_constraint:
            bl = baseline_ventricular_pressure or {}
            (
                ventricular_pressure_penalty,
                ventricular_peak_penalty,
                ventricular_baseline_wave_penalty,
                lv_p_max,
                rv_p_max,
                lv_pressure_wave_penalty,
                rv_pressure_wave_penalty,
            ) = compute_ventricular_pressure_penalty(
                interface.model,
                t_arr,
                T_cardiac,
                np.asarray(bl.get("lv_pi", []), dtype=np.float64),
                np.asarray(bl.get("rv_pi", []), dtype=np.float64),
                np.asarray(bl.get("t_cycle", []), dtype=np.float64),
                peak_target_mmhg=ventricular_peak_target_mmhg,
            )

        # Sarcomere drift penalty
        sarc_penalty = 0.0
        if use_sarc_reg and baseline_lsc_stats:
            if not (use_cco_constraint or use_coronary_constraint):
                t_arr = np.asarray(interface.model.t)
                T_cardiac = float(interface.model.getConstant("Parameters", "T"))
            sarc_penalty = compute_sarcomere_penalty(
                interface,
                t_arr,
                T_cardiac,
                baseline_lsc_stats,
                Lscini_nominal,
                sarc_band_factor,
            )

        # Sensitivity-weighted L2
        reg_penalty = 0.0
        if use_param_reg:
            reg_penalty = compute_sensitivity_weighted_reg(
                x_norm_effective, x_center_norm, param_names, sobol_max_st
            )

        # Brain symmetry
        brain_penalty = 0.0
        if use_brain_symmetry:
            brain_penalty = compute_brain_symmetry_penalty(abs_values_effective, param_names)

        # GA-scaled parameter penalty
        ga_param_penalty = 0.0
        if use_ga_param_reg:
            ga_param_penalty = compute_ga_param_penalty(x_norm_effective, x_center_norm)

        timing_penalty_term = 0.0
        if (
            use_cardiac_timing_constraint
            and cardiac_timing_targets
            and not timing_in_primary
            and lambda_cardiac_timing > 0.0
        ):
            timing_penalty_term = float(lambda_cardiac_timing) * float(cardiac_timing_penalty)

        loss = (
            primary_loss
            + lambda_cco * cco_penalty
            + lambda_cor * cor_penalty
            + lambda_dom * dominance_penalty
            + lambda_pressure * pressure_penalty
            + lambda_sv * sv_penalty
            + lambda_ventricular_pressure * ventricular_pressure_penalty
            + lambda_sarc * sarc_penalty
            + lambda_reg * reg_penalty
            + lambda_brain * brain_penalty
            + lambda_ga * ga_weight * ga_param_penalty
            + timing_penalty_term
        )

        record = {p: float(v) for p, v in zip(param_names, abs_values_effective)}
        record.update(model_vals)
        record.update(
            {
                "primary_loss": float(primary_loss),
                "loss_dimensionless": float(loss_dimensionless),
                "loss_velocity": float(loss_velocity),
                "loss_timing": float(loss_timing),
                "mean_angle_independent": float(mean_angle_independent),
                "mean_angle_dependent": float(mean_angle_dependent),
                "mean_timing": float(mean_timing),
                "lambda_dimensionless": float(lambda_dimensionless),
                "lambda_velocity": float(lambda_velocity),
                "lambda_timing": float(lambda_timing),
                "timing_in_primary": bool(timing_in_primary),
                "cco_penalty": float(cco_penalty),
                "cco_sim": float(cco_sim_val),
                "co_lv": float(co_lv_val),
                "co_rv": float(co_rv_val),
                "cco_target": float(cco_target),
                "cor_penalty": float(cor_penalty),
                "coronary_fraction_sim": float(fraction_sim),
                "coronary_target": float(coronary_target_fraction),
                "q_cor_mean_ml_s": float(q_cor_val),
                "q_lvo_mean_ml_s": float(q_lvo_val),
                "q_rvo_mean_ml_s": float(q_rvo_val),
                "dominance_penalty": float(dominance_penalty),
                "co_rv_lv_ratio": float(dominance_ratio),
                "dominance_target": float(dominance_target),
                "pressure_penalty": float(pressure_penalty),
                "mean_p_la_mmHg": float(mean_p_la),
                "mean_p_ra_mmHg": float(mean_p_ra),
                "sv_penalty": float(sv_penalty),
                "sv_lv_sim_ml": float(sv_lv_sim),
                "sv_rv_sim_ml": float(sv_rv_sim),
                "sv_lv_target_ml": float(sv_lv_target),
                "sv_rv_target_ml": float(sv_rv_target),
                "hr_target_bpm": float(hr_target),
                "sv_lv_penalty_term": float(sv_lv_penalty_term),
                "sv_rv_penalty_term": float(sv_rv_penalty_term),
                "sv_rv_dominance_fraction": float(sv_rv_dominance_fraction),
                "cco_sim_from_sv_ml_min": float(cco_sim_from_sv),
                "cco_target_from_sv_ml_min": float((sv_lv_target + sv_rv_target) * hr_target)
                if np.isfinite(sv_lv_target)
                and np.isfinite(sv_rv_target)
                and np.isfinite(hr_target)
                else float("nan"),
                "lv_edv_ml": float(lv_edv),
                "rv_edv_ml": float(rv_edv),
                "lv_ef": float(lv_ef),
                "rv_ef": float(rv_ef),
                "ventricular_pressure_penalty": float(ventricular_pressure_penalty),
                "ventricular_peak_pressure_penalty": float(ventricular_peak_penalty),
                "ventricular_baseline_pressure_penalty": float(ventricular_baseline_wave_penalty),
                "lv_p_max_mmHg": float(lv_p_max),
                "rv_p_max_mmHg": float(rv_p_max),
                "lv_pressure_wave_penalty": float(lv_pressure_wave_penalty),
                "rv_pressure_wave_penalty": float(rv_pressure_wave_penalty),
                "ventricular_peak_target_mmHg": float(ventricular_peak_target_mmhg),
                "sarc_penalty": float(sarc_penalty),
                "reg_penalty": float(reg_penalty),
                "brain_penalty": float(brain_penalty),
                "ga_param_penalty": float(ga_param_penalty),
                "ga_weight": float(ga_weight),
                "cardiac_timing_penalty": float(cardiac_timing_penalty),
                "lambda_cardiac_timing": float(lambda_cardiac_timing),
                "ict_lv_sim_s": float(cardiac_timing_sim.get("ICT_LV", float("nan"))),
                "et_lv_sim_s": float(cardiac_timing_sim.get("ET_LV", float("nan"))),
                "irt_lv_sim_s": float(cardiac_timing_sim.get("IRT_LV", float("nan"))),
                "mpi_lv_sim": float(cardiac_timing_sim.get("MPI_LV", float("nan"))),
                "cardiac_timing_method_lv": cardiac_timing_sim.get("cardiac_timing_method_LV"),
                "mpi_consistency_residual": float(
                    cardiac_timing_report.get("mpi_consistency_residual", float("nan"))
                ),
                "sa_rc_coupling_count": float(len(rc_coupled_params)),
                "sa_scale_group_count": float(sa_meta["counts"]["scale_together"]),
                "sa_symmetry_count": float(sa_meta["counts"]["symmetry"]),
                "sa_temporal_count": float(sa_meta["counts"]["temporal"]),
                "sa_hierarchy_count": float(sa_meta["counts"]["hierarchy"]),
                "sa_sum_eq_count": float(sa_meta["counts"]["sum_equality"]),
                "sa_approx_count": float(sa_meta["counts"]["approximation"]),
                "objective": float(loss),
                "invalid_reason": None,
            }
        )
        for c_param, c_val in sorted(rc_coupled_params.items()):
            c_key = f"sa_rc_{c_param.replace('.', '_')}"
            record[c_key] = float(c_val)

        F, f_angle_independent, f_angle_dependent, f_timing = compute_moo_objectives(
            model_vals,
            targets,
            weights,
            formulation=moo_objective_formulation,
            objective_names=moo_objective_names,
            lambda_dimensionless=lambda_dimensionless,
            lambda_velocity=lambda_velocity,
            lambda_timing=lambda_timing,
            timing_targets=cardiac_timing_targets if use_cardiac_timing_constraint else {},
            timing_model_vals=timing_model_vals,
            timing_weights=cardiac_timing_weights,
        )
        G = build_constraint_violations(record, assessment_config, sim_ok=True)
        feasible = is_feasible(G)
        record["moo_F"] = F.tolist()
        record["moo_G"] = G.tolist()
        record["moo_objective_formulation"] = str(moo_objective_formulation)
        record["moo_objective_names"] = list(moo_objective_names)
        record["moo_f_angle_independent"] = float(f_angle_independent)
        record["moo_f_angle_dependent"] = float(f_angle_dependent)
        record["moo_f_timing"] = float(f_timing)
        record["feasible"] = bool(feasible)
        eval_log.append(record)

        logger.debug(
            "loss=%.6f (primary=%.4f, dim=%.4f, vel=%.4f, cco=%.4f, cor=%.6f, dom=%.6f, p=%.6f, vent=%.6f, vent_p=%.6f, "
            "sarc=%.4f, reg=%.4f, brain=%.4f, ga=%.4f)",
            loss,
            primary_loss,
            loss_dimensionless,
            loss_velocity,
            cco_penalty,
            cor_penalty,
            dominance_penalty,
            pressure_penalty,
            sv_penalty,
            ventricular_pressure_penalty,
            sarc_penalty,
            reg_penalty,
            brain_penalty,
            ga_param_penalty,
        )
        return CandidateEvaluation(
            scalar_loss=float(loss),
            F=F,
            G=G,
            record=record,
            feasible=feasible,
            f_angle_independent=f_angle_independent,
            f_angle_dependent=f_angle_dependent,
            f_timing=f_timing,
        )

    except Exception as exc:
        logger.warning("Evaluation error: %s", exc)
        fail_rec = {p: float(abs_by_name.get(p, float("nan"))) for p in param_names}
        return _failed_candidate_evaluation(
            fail_rec, assessment_config, n_obj=n_obj, invalid_reason="solver"
        )


def objective_function(
    x_norm: np.ndarray,
    interface,
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
    targets: Dict[str, float],
    weights: Dict[str, float],
    lambda_dimensionless: float,
    lambda_velocity: float,
    lambda_timing: float,
    t_final: float,
    sim_timeout_s: int,
    x_center_norm: np.ndarray,
    lambda_cco: float,
    use_cco_constraint: bool,
    cco_target: float,
    lambda_cor: float,
    use_coronary_constraint: bool,
    coronary_target_fraction: float,
    lambda_dom: float,
    use_dominance_constraint: bool,
    dominance_target: float,
    lambda_pressure: float,
    use_pressure_constraint: bool,
    lambda_sv: float,
    use_sv_constraint: bool,
    sv_lv_target: float,
    sv_rv_target: float,
    hr_target: float,
    lambda_ventricular_pressure: float,
    use_ventricular_pressure_constraint: bool,
    ventricular_peak_target_mmhg: float,
    baseline_ventricular_pressure: Dict[str, object],
    baseline_lsc_stats: Dict[str, Dict[str, float]],
    Lscini_nominal: float,
    lambda_sarc: float,
    lambda_reg: float,
    lambda_brain: float,
    sarc_band_factor: float,
    use_sarc_reg: bool,
    use_param_reg: bool,
    use_brain_symmetry: bool,
    lambda_ga: float,
    ga_weight: float,
    use_ga_param_reg: bool,
    sa_constraint_bundle: Dict[str, object],
    param_groups: List[List[str]],
    sobol_max_st: Dict[str, float],
    psv_bpm_by_metric: Dict[str, float],
    eval_log: list,
    lambda_cardiac_timing: float,
    use_cardiac_timing_constraint: bool,
    cardiac_timing_targets: Dict[str, float],
    cardiac_timing_weights: Dict[str, float],
    enforce_parameter_bounds: bool = True,
    assessment_config: Optional[AssessmentConfig] = None,
) -> float:
    """CMA-ES scalar objective; delegates to evaluate_candidate for regression parity."""
    return evaluate_candidate(
        x_norm,
        interface,
        param_names,
        nominal_values,
        bounds_mult,
        targets,
        weights,
        lambda_dimensionless,
        lambda_velocity,
        lambda_timing,
        t_final,
        sim_timeout_s,
        x_center_norm,
        lambda_cco,
        use_cco_constraint,
        cco_target,
        lambda_cor,
        use_coronary_constraint,
        coronary_target_fraction,
        lambda_dom,
        use_dominance_constraint,
        dominance_target,
        lambda_pressure,
        use_pressure_constraint,
        lambda_sv,
        use_sv_constraint,
        sv_lv_target,
        sv_rv_target,
        hr_target,
        lambda_ventricular_pressure,
        use_ventricular_pressure_constraint,
        ventricular_peak_target_mmhg,
        baseline_ventricular_pressure,
        baseline_lsc_stats,
        Lscini_nominal,
        lambda_sarc,
        lambda_reg,
        lambda_brain,
        sarc_band_factor,
        use_sarc_reg,
        use_param_reg,
        use_brain_symmetry,
        lambda_ga,
        ga_weight,
        use_ga_param_reg,
        sa_constraint_bundle,
        param_groups,
        sobol_max_st,
        psv_bpm_by_metric,
        eval_log,
        lambda_cardiac_timing,
        use_cardiac_timing_constraint,
        cardiac_timing_targets,
        cardiac_timing_weights,
        enforce_parameter_bounds=enforce_parameter_bounds,
        assessment_config=assessment_config,
    ).scalar_loss


GENERATION_STATES_SUBDIR = "generation_states"
PARETO_STATES_SUBDIR = "pareto_states"

_LOSS_SNAPSHOT_FIELDS = (
    "objective",
    "primary_loss",
    "loss_dimensionless",
    "loss_velocity",
    "loss_timing",
    "mean_angle_independent",
    "mean_angle_dependent",
    "mean_timing",
    "lambda_dimensionless",
    "lambda_velocity",
    "lambda_timing",
)

_PENALTY_SNAPSHOT_FIELDS = (
    "cco_penalty",
    "cor_penalty",
    "dominance_penalty",
    "pressure_penalty",
    "sv_penalty",
    "ventricular_pressure_penalty",
    "sarc_penalty",
    "reg_penalty",
    "brain_penalty",
    "ga_param_penalty",
    "cardiac_timing_penalty",
)

_PENALTY_LAMBDA_KEYS = (
    ("cco_penalty", "lambda_cco"),
    ("cor_penalty", "lambda_cor"),
    ("dominance_penalty", "lambda_dom"),
    ("pressure_penalty", "lambda_pressure"),
    ("sv_penalty", "lambda_sv"),
    ("ventricular_pressure_penalty", "lambda_ventricular_pressure"),
    ("sarc_penalty", "lambda_sarc"),
    ("reg_penalty", "lambda_reg"),
    ("brain_penalty", "lambda_brain"),
    ("ga_param_penalty", "lambda_ga"),
    ("cardiac_timing_penalty", "lambda_cardiac_timing"),
)


def _json_ready_value(value):
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, dict):
        return {str(k): _json_ready_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready_value(v) for v in value]
    return value


def _snapshot_float(record: Dict, key: str) -> float:
    try:
        return float(record.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def _build_generation_snapshot(
    generation: int,
    n_evaluations: int,
    n_candidates: int,
    generation_best_objective: float,
    global_best_objective: float,
    best_generation_number: int,
    best_candidate_record: Dict,
    best_solution_normalized: np.ndarray,
    opt_param_names: List[str],
    active_targets: Dict[str, float],
    report_only_targets: Dict[str, float],
    penalty_lambdas: Dict[str, float],
    ga_weight: float,
) -> Dict:
    record = best_candidate_record
    biomarker_names = list(
        dict.fromkeys(
            list(active_targets.keys())
            + list(report_only_targets.keys())
            + [k for k in record if k.startswith(("PSV_", "EDV_", "DV_"))]
        )
    )

    parameters_absolute = {
        p: _snapshot_float(record, p) for p in opt_param_names
    }
    parameters_normalized = {
        p: float(best_solution_normalized[i])
        for i, p in enumerate(opt_param_names)
        if i < len(best_solution_normalized)
    }
    derived_rc = {
        k: _snapshot_float(record, k)
        for k in sorted(record)
        if k.startswith("sa_rc_")
    }

    penalties = {
        name: _snapshot_float(record, name) for name in _PENALTY_SNAPSHOT_FIELDS
    }
    weighted_penalties = {}
    for penalty_key, lambda_key in _PENALTY_LAMBDA_KEYS:
        penalty_val = penalties.get(penalty_key, float("nan"))
        lambda_val = float(penalty_lambdas.get(lambda_key, 0.0))
        if penalty_key == "ga_param_penalty":
            weighted_penalties[penalty_key] = (
                lambda_val * ga_weight * penalty_val
                if np.isfinite(penalty_val)
                else None
            )
        else:
            weighted_penalties[penalty_key] = (
                lambda_val * penalty_val if np.isfinite(penalty_val) else None
            )

    loss = {
        name: _snapshot_float(record, name) for name in _LOSS_SNAPSHOT_FIELDS
    }

    return {
        "generation": int(generation),
        "n_evaluations": int(n_evaluations),
        "n_candidates_this_generation": int(n_candidates),
        "generation_best_objective": float(generation_best_objective),
        "global_best_objective": float(global_best_objective),
        "best_generation_number": int(best_generation_number),
        "parameters": {
            "optimized_names": list(opt_param_names),
            "normalized": parameters_normalized,
            "absolute": parameters_absolute,
            "derived_rc_coupled": derived_rc,
        },
        "biomarkers": {
            name: _snapshot_float(record, name) for name in biomarker_names
        },
        "targets": {k: float(v) for k, v in active_targets.items()},
        "loss": loss,
        "penalties": penalties,
        "penalty_lambdas": {k: float(v) for k, v in penalty_lambdas.items()},
        "ga_weight": float(ga_weight),
        "weighted_penalties": weighted_penalties,
        "best_candidate_record": record,
    }


def _save_generation_snapshot(
    output_dir: str,
    generation: int,
    snapshot: Dict,
    best_generation_number: int,
) -> None:
    states_dir = Path(output_dir) / GENERATION_STATES_SUBDIR
    states_dir.mkdir(parents=True, exist_ok=True)

    payload = _json_ready_value(snapshot)
    is_best_generation = int(generation) == int(best_generation_number)

    last_payload = dict(payload)
    last_payload["is_last_generation"] = True
    last_payload["is_best_generation"] = is_best_generation

    numbered_path = states_dir / f"generation_{generation:04d}.json"
    last_path = states_dir / "last.json"

    with open(numbered_path, "w", encoding="utf-8") as fh:
        json.dump(last_payload, fh, indent=2)
    with open(last_path, "w", encoding="utf-8") as fh:
        json.dump(last_payload, fh, indent=2)

    if is_best_generation:
        best_payload = dict(payload)
        best_payload["is_last_generation"] = False
        best_payload["is_best_generation"] = True
        best_path = states_dir / "best.json"
        with open(best_path, "w", encoding="utf-8") as fh:
            json.dump(best_payload, fh, indent=2)

    for path in states_dir.glob("generation_*.json"):
        try:
            gen_num = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if gen_num not in {int(generation), int(best_generation_number)}:
            path.unlink(missing_ok=True)

    logger.info(
        "Generation snapshot saved -> %s (kept gens: last=%s, best=%s)",
        states_dir,
        generation,
        best_generation_number,
    )


# ---------------------------------------------------------------------------
# SLURM / HPC graceful shutdown (ablation study)
# ---------------------------------------------------------------------------


class _SlurmShutdown:
    requested = False
    signal_name: Optional[str] = None


def _install_slurm_signal_handlers() -> None:
    def _handler(signum: int, _frame) -> None:
        _SlurmShutdown.requested = True
        try:
            _SlurmShutdown.signal_name = signal.Signals(signum).name
        except (ValueError, AttributeError):
            _SlurmShutdown.signal_name = str(signum)
        logger.warning(
            "Received %s — finishing current generation then dumping state",
            _SlurmShutdown.signal_name,
        )

    signal.signal(signal.SIGTERM, _handler)
    if hasattr(signal, "SIGXCPU"):
        signal.signal(signal.SIGXCPU, _handler)


def _append_ablation_inspection_log(
    output_dir: str,
    *,
    signal_name: str,
    generation: int,
    best_loss: float,
) -> None:
    log_path = os.path.join(output_dir, "ablation_inspection.log")
    line = (
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} "
        f"signal={signal_name} generation={generation} best_loss={best_loss:.6f}\n"
    )
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line)


def write_optimization_status(
    output_dir: str,
    *,
    patient_id: Union[str, int],
    excluded_penalty: Optional[str],
    termination_reason: str,
    elapsed_seconds: float,
    final_total_loss: float,
    eval_log: List[Dict],
) -> Dict[str, Any]:
    best_rec = (
        min(eval_log, key=lambda r: r.get("objective", 1e9)) if eval_log else {}
    )
    primary_loss = float(best_rec.get("primary_loss", float("nan")))
    if np.isfinite(primary_loss) and primary_loss >= 0.0:
        data_misfit_rmse = float(math.sqrt(primary_loss))
    else:
        data_misfit_rmse = None

    requires_inspection = termination_reason in ("sigterm", "sigxcpu")
    converged_via_patience = termination_reason == "patience"

    payload: Dict[str, Any] = {
        "patient_id": str(patient_id),
        "excluded_penalty": excluded_penalty,
        "converged_via_patience": converged_via_patience,
        "wall_time_hours": round(float(elapsed_seconds) / 3600.0, 4),
        "final_total_loss": float(final_total_loss)
        if np.isfinite(final_total_loss)
        else None,
        "data_misfit_rmse": data_misfit_rmse,
        "requires_inspection": requires_inspection,
        "termination_reason": termination_reason,
    }
    status_path = os.path.join(output_dir, "optimization_status.json")
    with open(status_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    logger.info("Optimization status -> %s", status_path)
    return payload


def apply_penalty_exclusion_overrides(
    kwargs: Dict[str, Any], exclude_penalty: Optional[str]
) -> Dict[str, Any]:
    """Merge ``resolve_penalty_exclusion`` overrides into run_optimization kwargs."""
    overrides = resolve_penalty_exclusion(exclude_penalty)
    excluded_name = overrides.pop("excluded_penalty", None)
    kwargs.update(overrides)
    kwargs["excluded_penalty"] = excluded_name
    if excluded_name:
        logger.info("Ablation: excluding penalty term '%s'", excluded_name)
    return kwargs


# ---------------------------------------------------------------------------
# Optimization runner
# ---------------------------------------------------------------------------


def run_optimization(
    t_final: float = 20.0,
    sim_timeout_s: int = 40,
    seed: int = 42,
    output_dir: Optional[str] = None,
    sigma0: float = 0.3,
    popsize: Optional[int] = None,
    hard_eval_timeout_s: Optional[int] = None,
    suppress_solver_stderr: bool = True,
    n_workers: Optional[int] = None,
    # CCO constraint
    lambda_cco: float = 1.0,
    use_cco_constraint: bool = True,
    # Coronary constraint
    lambda_cor: float = 5.0,
    use_coronary_constraint: bool = True,
    coronary_target_fraction: float = CORONARY_FRACTION_TARGET,
    # Dominance constraint
    lambda_dom: float = 5.0,
    use_dominance_constraint: bool = True,
    dominance_target: float = DOMINANCE_RV_LV_TARGET,
    # Pressure ordering constraint
    lambda_pressure: float = 20.0,
    use_pressure_constraint: bool = True,
    # Stroke volume constraints
    lambda_sv: float = DEFAULT_LAMBDA_SV,
    use_sv_constraint: bool = True,
    sv_lv_target: Optional[float] = None,
    sv_rv_target: Optional[float] = None,
    hr_target: Optional[float] = None,
    # Ventricular pressure constraints
    lambda_ventricular_pressure: float = 5.0,
    use_ventricular_pressure_constraint: bool = True,
    ventricular_peak_target_mmhg: float = VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG,
    # Regularization
    lambda_sarc: float = 0.5,
    lambda_reg: float = 0.1,
    lambda_brain: float = 0.2,
    sarc_band_factor: float = 2.0,
    use_sarc_reg: bool = False,
    use_param_reg: bool = True,
    use_brain_symmetry: bool = True,
    # GA-scaled parameter penalty
    lambda_ga: float = 0.5,
    sigma_ga: float = 5.0,
    use_ga_param_reg: bool = True,
    exclude_targets: Optional[List[str]] = None,
    early_stop_patience: int = 24,
    # Biomarker category weights (primary objective)
    lambda_dimensionless: float = DEFAULT_LAMBDA_DIMENSIONLESS,
    lambda_velocity: float = DEFAULT_LAMBDA_VELOCITY,
    lambda_timing: float = DEFAULT_LAMBDA_TIMING,
    # Legacy cardiac timing penalty (when timing not in primary objective)
    lambda_cardiac_timing: float = DEFAULT_LAMBDA_CARDIAC_TIMING,
    use_cardiac_timing_constraint: bool = True,
    # Warm-start (inter-stage continuation)
    initial_x_norm: Optional[np.ndarray] = None,
    warm_start_json: Optional[str] = None,
    # PSS experiment: custom parameter subset
    opt_param_names: Optional[List[str]] = None,
    sa_results_dir: Optional[str] = None,
    pss_set_label: Optional[str] = None,
    enforce_parameter_bounds: bool = True,
    excluded_penalty: Optional[str] = None,
    angle_independent_only: bool = False,
) -> Dict:
    _enable_numpy2_copy_false_compat_for_cma()
    import cma

    _SlurmShutdown.requested = False
    _SlurmShutdown.signal_name = None
    _install_slurm_signal_handlers()

    global _ACTIVE_SA_RESULTS_DIR
    if sa_results_dir:
        _ACTIVE_SA_RESULTS_DIR = Path(sa_results_dir).resolve()
        logger.info("Using SA results directory: %s", _ACTIVE_SA_RESULTS_DIR)

    if output_dir is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = str(_SCRIPT_DIR / "results" / f"results_{ts}")
    os.makedirs(output_dir, exist_ok=True)

    if hard_eval_timeout_s is None:
        hard_eval_timeout_s = max(int(sim_timeout_s * 2), int(sim_timeout_s + 30))

    manual_excluded = list(dict.fromkeys(exclude_targets or []))
    invalid = [n for n in manual_excluded if n not in TARGETS]
    if invalid:
        raise ValueError(
            "Unknown target(s) to exclude: %s. Valid: %s"
            % (invalid, list(TARGETS.keys()))
        )
    excluded_targets = resolve_optimization_exclusions(
        manual_excluded,
        angle_independent_only=angle_independent_only,
    )

    active_targets = {k: v for k, v in TARGETS.items() if k not in set(excluded_targets)}
    active_weights = {k: v for k, v in OBJECTIVE_WEIGHTS.items() if k in active_targets}
    if not active_targets:
        raise ValueError("No active optimization targets remain after exclusions.")

    active_timing_targets = (
        {}
        if angle_independent_only
        else (dict(CARDIAC_TIMING_TARGETS) if use_cardiac_timing_constraint else {})
    )
    timing_in_primary = bool(active_timing_targets and lambda_timing > 0.0)
    active_biomarkers_for_selection = _pss_active_metrics(
        active_targets,
        active_timing_targets,
        angle_independent_only=angle_independent_only,
    )
    if not active_biomarkers_for_selection:
        raise ValueError(
            "No angle-independent biomarker targets remain for optimization."
        )

    n_penalties_or_constraints = count_active_penalties_and_constraints(
        use_cco_constraint=use_cco_constraint,
        use_coronary_constraint=use_coronary_constraint,
        use_dominance_constraint=use_dominance_constraint,
        use_pressure_constraint=use_pressure_constraint,
        use_sv_constraint=use_sv_constraint,
        use_ventricular_pressure_constraint=use_ventricular_pressure_constraint,
        use_sarc_reg=use_sarc_reg,
        use_param_reg=use_param_reg,
        use_brain_symmetry=use_brain_symmetry,
        use_ga_param_reg=use_ga_param_reg,
        lambda_cardiac_timing=lambda_cardiac_timing,
        timing_in_primary=timing_in_primary,
        for_moo=False,
    )

    resolved_opt_param_names = opt_param_names
    selection_meta: Dict[str, object] = {}
    if resolved_opt_param_names is None:
        resolved_opt_param_names, selection_meta = _select_patient_opt_parameters(
            active_biomarkers_for_selection,
            sa_results_dir=Path(sa_results_dir).resolve() if sa_results_dir else None,
            n_penalties_or_constraints=n_penalties_or_constraints,
        )

    active_dimensionless_targets, active_velocity_targets = partition_targets_by_category(
        active_targets
    )

    # Pre-compute the GA-based weight for the parameter penalty.
    ga_weight = compute_ga_scaling_weight(PATIENT_GA, ga_ref=36.0, sigma_ga=sigma_ga)

    logger.info("=" * 65)
    logger.info("PATIENT-SPECIFIC OPTIMIZATION - ALL CONSTRAINTS COMBINED")
    logger.info("=" * 65)
    if angle_independent_only:
        logger.info(
            "Angle-independent-only mode: velocity and LV timing excluded from objective; "
            "PSS biomarkers=%s",
            active_biomarkers_for_selection,
        )
    if excluded_penalty:
        logger.info("Ablation excluded penalty: %s", excluded_penalty)
    logger.info("Patient clinical profile loaded (GA=%.1f weeks)", PATIENT_GA)
    logger.info(
        "Patient CPR=%.3f (%s)",
        PATIENT_CPR,
        "possible IUGR / brain-sparing" if PATIENT_IS_IUGR else "not suggestive of IUGR",
    )
    if PSV_BPM_BY_METRIC:
        logger.info(
            "Clinical PSV BPMs: %s",
            ", ".join(
                f"{metric}={bpm:.1f}"
                for metric, bpm in sorted(PSV_BPM_BY_METRIC.items())
            ),
        )
    logger.info(
        "CCO constraint: enabled=%s target_mode=baseline lambda=%.3f",
        use_cco_constraint,
        lambda_cco,
    )
    logger.info(
        "Coronary constraint: enabled=%s target=%.3f (%.1f%% of CCO) lambda=%.3f",
        use_coronary_constraint,
        coronary_target_fraction,
        coronary_target_fraction * 100.0,
        lambda_cor,
    )
    logger.info(
        "Dominance constraint: enabled=%s target=%.4f lambda=%.3f",
        use_dominance_constraint,
        dominance_target,
        lambda_dom,
    )
    logger.info(
        "Pressure constraint (mean LA < mean RA): enabled=%s lambda=%.3f",
        use_pressure_constraint,
        lambda_pressure,
    )
    logger.info(
        "Stroke volume constraint: enabled=%s lambda_sv=%.3f "
        "(targets set after baseline: SV_LV, SV_RV, HR)",
        use_sv_constraint,
        lambda_sv,
    )
    logger.info(
        "Ventricular pressure constraint: enabled=%s lambda=%.3f peak_target=%.1f mmHg (baseline waveform tracking)",
        use_ventricular_pressure_constraint,
        lambda_ventricular_pressure,
        ventricular_peak_target_mmhg,
    )
    logger.info(
        "Regularization: sarc=%s (lambda=%.3f) | param=%s (lambda=%.3f) | brain=%s (lambda=%.3f)",
        use_sarc_reg,
        lambda_sarc,
        use_param_reg,
        lambda_reg,
        use_brain_symmetry,
        lambda_brain,
    )
    logger.info(
        "GA param penalty: enabled=%s lambda_ga=%.3f sigma_ga=%.1f weeks GA=%.1f -> w_ga=%.4f", 
        use_ga_param_reg,
        lambda_ga,
        sigma_ga,
        PATIENT_GA,
        ga_weight,
    )
    logger.info(
        "Biomarker group weights: lambda_dimensionless=%.3f (%d targets) | "
        "lambda_velocity=%.3f (%d targets) | lambda_timing=%.3f (%d targets)",
        lambda_dimensionless,
        len(active_dimensionless_targets),
        lambda_velocity,
        len(active_velocity_targets),
        lambda_timing,
        len(active_timing_targets),
    )
    if active_dimensionless_targets:
        logger.info(
            "  Dimensionless/ratio: %s",
            ", ".join(sorted(active_dimensionless_targets.keys())),
        )
    if active_velocity_targets:
        logger.info(
            "  Absolute velocity: %s",
            ", ".join(sorted(active_velocity_targets.keys())),
        )
    logger.info(
        "Cardiac timing: enabled=%s in_primary=%s lambda_timing=%.3f legacy_penalty_lambda=%.3f targets=%s",
        bool(active_timing_targets),
        timing_in_primary,
        lambda_timing,
        lambda_cardiac_timing,
        sorted(active_timing_targets.keys()) if active_timing_targets else "none",
    )
    logger.info("Active targets: %d metrics", len(active_targets))
    for k, v in active_targets.items():
        logger.info("  %s: %s", k, v)
    resolved_n_workers = _resolve_n_workers(n_workers)
    logger.info(
        "t_final=%s s | sim_timeout=%s s | seed=%s | hard_eval_timeout=%s s | n_workers=%s",
        t_final,
        sim_timeout_s,
        seed,
        hard_eval_timeout_s,
        resolved_n_workers,
    )

    opt_param_names, opt_param_bounds_mult = get_optimization_parameter_setup(
        resolved_opt_param_names
    )
    active_biomarkers_for_log = active_biomarkers_for_selection
    from Optimization.pss_parameter_selection import format_optimization_summary_log

    optimization_summary_log = (
        selection_meta.get("log_line")
        if selection_meta
        else (PATIENT_OPTIMIZATION_SUMMARY_LOG or format_optimization_summary_log(
            len(opt_param_names), active_biomarkers_for_log
        ))
    )
    logger.info("%s", optimization_summary_log)
    logger.info(
        "Optimization parameter subset: K=%d (= %d biomarkers + %d penalties/constraints)%s",
        len(opt_param_names),
        len(active_biomarkers_for_log),
        n_penalties_or_constraints,
        f" (PSS set {pss_set_label})" if pss_set_label else "",
    )
    logger.info(
        "Parameter bounds: enforce_sa_bounds=%s (regularization anchors at nominal x_norm=0.5)",
        enforce_parameter_bounds,
    )

    # Sobol max-ST weights across active targets (+ MPI_LV for cardiac param regularization)
    sobol_metrics = list(active_targets.keys())
    if "MPI_LV" not in sobol_metrics:
        sobol_metrics.append("MPI_LV")
    sobol_max_st = _build_sobol_max_st(
        sobol_metrics,
        opt_param_names,
        sa_results_dir=_resolve_sa_results_dir(sa_results_dir),
    )

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    interface = _CellMLModel(
        _MODEL_PATH,
        _INCLUDE_DIR,
        _LIB_DIR,
        suppress_solver_stderr=suppress_solver_stderr,
    )
    logger.info("Loading CellML model...")
    try:
        interface.load_model()
    except Exception as exc:
        logger.error("Model loading failed: %s", exc)
        raise SystemExit(1) from exc
    logger.info("Model loaded.")

    # ------------------------------------------------------------------
    # Baseline simulation
    # ------------------------------------------------------------------
    logger.info("Running baseline simulation...")
    interface.model.resetStatesAndConstants()
    if not interface.run_simulation(t_final=t_final, timeout_s=sim_timeout_s):
        raise RuntimeError("Baseline simulation failed.")

    nominal_values = interface.get_nominal_values(opt_param_names)
    baseline_outputs_raw = interface.extract_outputs()
    baseline_outputs = dict(baseline_outputs_raw)
    baseline_outputs.update(
        _compute_velocity_overlays(
            interface,
            baseline_outputs_raw,
            nominal_values,
            opt_param_names,
            PSV_BPM_BY_METRIC,
        )
    )

    Lscini_nominal = float(interface.model.getConstant("Parameters", "Lscini"))
    T_baseline = float(interface.model.getConstant("Parameters", "T"))
    t_baseline = np.asarray(interface.model.t)
    sa_constraint_bundle = _build_sa_constraint_bundle(
        interface, nominal_values, opt_param_names
    )
    rc_coupling_map = sa_constraint_bundle.get("rc_coupling_map", {}) or {}

    if rc_coupling_map:
        logger.info("SA R-C coupling constraints enabled for optimized resistances:")
        for r_param, info in sorted(rc_coupling_map.items()):
            logger.info(
                "  %s <-> %s (R_nom=%.4g, C_nom=%.4g, tau_nom=%.4g)",
                r_param,
                info["C_param"],
                info["nominal_R"],
                info["nominal_C"],
                info["tau_nominal"],
            )
    else:
        logger.info("SA R-C coupling constraints: no active R/C pairs for current optimization set.")

    logger.info(
        "Additional SA constraints active in optimization: scale_together=%s, symmetry=%s, temporal=%s, hierarchy=%s, sum_equality=%s, approximation=%s",
        len(sa_constraint_bundle.get("scale_groups", []) or []),
        len(sa_constraint_bundle.get("symmetry_constraints", []) or []),
        len(sa_constraint_bundle.get("temporal_constraints", []) or []),
        len(sa_constraint_bundle.get("hierarchy_constraints", []) or []),
        len(sa_constraint_bundle.get("sum_equality_constraints", []) or []),
        len(sa_constraint_bundle.get("approximation_constraints", []) or []),
    )

    baseline_lsc_stats: Dict = {}
    if use_sarc_reg:
        baseline_lsc_stats = compute_lsc_baseline_stats(interface, t_baseline, T_baseline)

    # Baseline CCO
    cco_bl, co_lv_bl, co_rv_bl = extract_cco_from_model(
        interface.model, t_baseline, T_baseline
    )
    if not (np.isfinite(cco_bl) and cco_bl > NUMERIC_EPS):
        raise RuntimeError("Baseline CCO extraction failed; cannot define CCO target.")

    cco_target = float(cco_bl)
    cco_target_source = "baseline"

    cco_pen_bl = ((cco_bl - cco_target) / cco_target) ** 2 if cco_target > NUMERIC_EPS else float("nan")
    logger.info(
        "Baseline CCO: %.1f mL/min (LV=%.1f, RV=%.1f) target=%.1f (%s) J_CO=%.4f",
        cco_bl,
        co_lv_bl,
        co_rv_bl,
        cco_target,
        cco_target_source,
        cco_pen_bl,
    )

    sv_baseline: Dict[str, float] = {}
    sv_lv_target_eff = sv_rv_target_eff = hr_target_eff = float("nan")
    cco_target_from_sv = sv_pen_bl = float("nan")
    if use_sv_constraint:
        sv_baseline = extract_stroke_volumes_from_model(interface.model, t_baseline, T_baseline)
        sv_lv_target_eff = (
            float(sv_lv_target)
            if sv_lv_target is not None and np.isfinite(sv_lv_target) and sv_lv_target > 0
            else float(sv_baseline["sv_lv"])
        )
        sv_rv_target_eff = (
            float(sv_rv_target)
            if sv_rv_target is not None and np.isfinite(sv_rv_target) and sv_rv_target > 0
            else float(sv_baseline["sv_rv"])
        )
        hr_target_eff = (
            float(hr_target)
            if hr_target is not None and np.isfinite(hr_target) and hr_target > 0
            else float(sv_baseline["hr_bpm"])
        )
        if not (
            np.isfinite(sv_lv_target_eff)
            and sv_lv_target_eff > 0
            and np.isfinite(sv_rv_target_eff)
            and sv_rv_target_eff > 0
            and np.isfinite(hr_target_eff)
            and hr_target_eff > 0
        ):
            raise RuntimeError(
                "Stroke volume targets could not be resolved from baseline or CLI overrides."
            )
        cco_target_from_sv = (sv_lv_target_eff + sv_rv_target_eff) * hr_target_eff
        sv_pen_bl, _, _, _, _, sv_dom_bl, cco_sv_bl = compute_stroke_volume_penalty(
            interface.model,
            t_baseline,
            T_baseline,
            sv_lv_target_eff,
            sv_rv_target_eff,
        )
        logger.info(
            "Stroke volume targets: SV_LV=%.3f mL SV_RV=%.3f mL HR=%.1f bpm "
            "-> CCO_target=(SV_LV+SV_RV)*HR=%.1f mL/min",
            sv_lv_target_eff,
            sv_rv_target_eff,
            hr_target_eff,
            cco_target_from_sv,
        )
        logger.info(
            "Baseline forward SV: LV=%.3f mL RV=%.3f mL | dominance RV/(LV+RV)=%.1f%% "
            "(fetal ref %.0f–%.0f%%) | J_SV=%.4f | CCO_from_SV=%.1f mL/min",
            sv_baseline["sv_lv"],
            sv_baseline["sv_rv"],
            sv_dom_bl * 100.0 if np.isfinite(sv_dom_bl) else float("nan"),
            FETAL_SV_RV_DOMINANCE_FRAC_MIN * 100.0,
            FETAL_SV_RV_DOMINANCE_FRAC_MAX * 100.0,
            sv_pen_bl,
            cco_sv_bl,
        )
        if np.isfinite(sv_dom_bl) and (
            sv_dom_bl < FETAL_SV_RV_DOMINANCE_FRAC_MIN
            or sv_dom_bl > FETAL_SV_RV_DOMINANCE_FRAC_MAX
        ):
            logger.warning(
                "Baseline RV SV dominance %.1f%% is outside typical fetal range %.0f–%.0f%%.",
                sv_dom_bl * 100.0,
                FETAL_SV_RV_DOMINANCE_FRAC_MIN * 100.0,
                FETAL_SV_RV_DOMINANCE_FRAC_MAX * 100.0,
            )

    # Baseline coronary fraction
    frac_bl, q_cor_bl, q_lvo_bl, q_rvo_bl = extract_coronary_fraction_from_model(
        interface.model, t_baseline, T_baseline
    )
    logger.info(
        "Baseline coronary fraction: %.4f (%.2f%% of CCO) [Q_cor=%.4f, Q_LVO_eff=%.4f, Q_RVO_eff=%.4f mL/s] target=%.3f (%.1f%%)",
        frac_bl,
        frac_bl * 100.0,
        q_cor_bl,
        q_lvo_bl,
        q_rvo_bl,
        coronary_target_fraction,
        coronary_target_fraction * 100.0,
    )
    if np.isnan(frac_bl):
        logger.warning(
            "Baseline coronary fraction could not be computed; constraint will still be applied."
        )

    ventricular_pressure_baseline = extract_ventricular_pressure_baseline(
        interface.model, t_baseline, T_baseline
    )
    baseline_ventricular_pressure_worker = {
        "t_cycle": ventricular_pressure_baseline["t_cycle"].tolist(),
        "lv_pi": ventricular_pressure_baseline["lv_pi"].tolist(),
        "rv_pi": ventricular_pressure_baseline["rv_pi"].tolist(),
    }
    if ventricular_pressure_baseline["lv_pi"].size >= 4:
        lv_p_bl_max = float(np.max(ventricular_pressure_baseline["lv_pi"]))
        rv_p_bl_max = float(np.max(ventricular_pressure_baseline["rv_pi"]))
        lv_p_bl_min = float(np.min(ventricular_pressure_baseline["lv_pi"]))
        rv_p_bl_min = float(np.min(ventricular_pressure_baseline["rv_pi"]))
        logger.info(
            "Baseline ventricular pressure (last cycle): LV max=%.2f min=%.2f mmHg | "
            "RV max=%.2f min=%.2f mmHg | peak target=%.1f mmHg",
            lv_p_bl_max,
            lv_p_bl_min,
            rv_p_bl_max,
            rv_p_bl_min,
            ventricular_peak_target_mmhg,
        )
        ventricular_pressure_pen_bl, peak_pen_bl, wave_pen_bl, _, _, _, _ = (
            compute_ventricular_pressure_penalty(
                interface.model,
                t_baseline,
                T_baseline,
                ventricular_pressure_baseline["lv_pi"],
                ventricular_pressure_baseline["rv_pi"],
                ventricular_pressure_baseline["t_cycle"],
                peak_target_mmhg=ventricular_peak_target_mmhg,
            )
        )
        logger.info(
            "Baseline ventricular pressure penalty: total=%.4f (peak=%.4f, waveform=%.4f)",
            ventricular_pressure_pen_bl,
            peak_pen_bl,
            wave_pen_bl,
        )
    else:
        logger.warning(
            "Baseline ventricular pressure traces could not be extracted; "
            "ventricular pressure constraint will return zero penalty when enabled."
        )

    # Baseline RV/LV dominance ratio
    if np.isfinite(co_lv_bl) and co_lv_bl > 0:
        dominance_ratio_bl = co_rv_bl / co_lv_bl
        logger.info(
            "Baseline RV/LV dominance ratio: %.4f (CO_RV=%.1f, CO_LV=%.1f) target=%.4f",
            dominance_ratio_bl,
            co_rv_bl,
            co_lv_bl,
            dominance_target,
        )
    else:
        dominance_ratio_bl = float("nan")
        logger.warning("Baseline RV/LV dominance ratio could not be computed.")

    logger.info("Baseline active-target outputs:")
    for k, tgt in active_targets.items():
        v = baseline_outputs.get(k, float("nan"))
        logger.info("  %s: model=%.4f target=%.4f", k, v, tgt)

    baseline_biomarker_vals: Optional[Dict[str, float]] = {}
    for k in active_targets:
        v = baseline_outputs.get(k, float("nan"))
        if not np.isfinite(v):
            baseline_biomarker_vals = None
            break
        baseline_biomarker_vals[k] = float(v)
    if baseline_biomarker_vals is not None:
        (
            _,
            baseline_loss_dimensionless,
            baseline_loss_velocity,
            baseline_biomarker_sum_dim,
            baseline_biomarker_sum_vel,
        ) = compute_categorized_biomarker_loss(
            baseline_biomarker_vals,
            active_targets,
            active_weights,
            lambda_dimensionless,
            lambda_velocity,
        )
        logger.info(
            "Baseline categorized biomarker loss: total=%.4f "
            "(dimensionless=%.4f, velocity=%.4f; raw sums %.4f / %.4f)",
            baseline_loss_dimensionless + baseline_loss_velocity,
            baseline_loss_dimensionless,
            baseline_loss_velocity,
            baseline_biomarker_sum_dim,
            baseline_biomarker_sum_vel,
        )
    else:
        baseline_loss_dimensionless = baseline_loss_velocity = float("nan")
        baseline_biomarker_sum_dim = baseline_biomarker_sum_vel = float("nan")
        logger.warning(
            "Baseline biomarker categorized loss skipped (missing/non-finite active targets)."
        )

    logger.info("Report-only velocity targets:")
    for k, tgt in REPORT_ONLY_TARGETS.items():
        v = baseline_outputs.get(k, float("nan"))
        logger.info("  %s: model=%.4f target=%.4f", k, v, tgt)

    # Save baseline
    baseline_bundle = {
        "raw": {k: _json_ready_value(v) for k, v in baseline_outputs_raw.items()},
        "with_velocity": {k: _json_ready_value(v) for k, v in baseline_outputs.items()},
    }
    with open(os.path.join(output_dir, "baseline_outputs.json"), "w") as f:
        json.dump(baseline_bundle, f, indent=2)
    with open(os.path.join(output_dir, "nominal_parameter_values.json"), "w") as f:
        json.dump({k: float(v) for k, v in nominal_values.items()}, f, indent=2)

    # ------------------------------------------------------------------
    # CMA-ES
    # ------------------------------------------------------------------
    nominal_vector = np.asarray([nominal_values[p] for p in opt_param_names], dtype=np.float64)
    x0 = _absolute_to_normalized(
        nominal_vector,
        opt_param_names,
        nominal_values,
        opt_param_bounds_mult,
    )
    if warm_start_json is not None:
        from adaptive_stage_utils import load_warm_start_from_json

        x0 = load_warm_start_from_json(
            Path(warm_start_json),
            expected_n_params=len(opt_param_names),
        )
        logger.info(
            "CMA warm-start from %s (dim=%d, ||x||=%.4f)",
            warm_start_json,
            x0.size,
            float(np.linalg.norm(x0)),
        )
    elif initial_x_norm is not None:
        x0 = np.asarray(initial_x_norm, dtype=np.float64)
        if x0.shape != (len(opt_param_names),):
            raise ValueError(
                f"initial_x_norm shape {x0.shape} != ({len(opt_param_names)},)"
            )
        if not np.all(np.isfinite(x0)):
            raise ValueError("initial_x_norm contains non-finite values")
        logger.info(
            "CMA warm-start from provided vector (dim=%d, ||x||=%.4f)",
            x0.size,
            float(np.linalg.norm(x0)),
        )
    n_workers = _resolve_n_workers(n_workers)
    resolved_popsize = _resolve_popsize(popsize, n_workers, len(opt_param_names))

    options = cma.CMAOptions()
    options["seed"] = seed
    options["popsize"] = int(resolved_popsize)
    options["verbose"] = 1
    options["tolx"] = 1e-5
    options["tolfun"] = 1e-6

    eval_log: list = []
    logger.info(
        "Starting CMA-ES: popsize=%s candidates/generation, n_workers=%s parallel evaluators",
        resolved_popsize,
        n_workers,
    )
    t0 = time.time()

    worker_cfg = {
        "suppress_solver_stderr": suppress_solver_stderr,
        "param_names": opt_param_names,
        "nominal_values": nominal_values,
        "bounds_mult": opt_param_bounds_mult,
        "targets": active_targets,
        "weights": active_weights,
        "lambda_dimensionless": lambda_dimensionless,
        "lambda_velocity": lambda_velocity,
        "lambda_timing": lambda_timing,
        "t_final": t_final,
        "sim_timeout_s": sim_timeout_s,
        "x_center_norm": x0.tolist(),
        # CCO constraint
        "lambda_cco": lambda_cco,
        "use_cco_constraint": use_cco_constraint,
        "cco_target": cco_target,
        # Coronary constraint
        "lambda_cor": lambda_cor,
        "use_coronary_constraint": use_coronary_constraint,
        "coronary_target_fraction": coronary_target_fraction,
        # Dominance constraint
        "lambda_dom": lambda_dom,
        "use_dominance_constraint": use_dominance_constraint,
        "dominance_target": dominance_target,
        # Pressure ordering constraint
        "lambda_pressure": lambda_pressure,
        "use_pressure_constraint": use_pressure_constraint,
        # Ventricular EDV/EF constraints
        "lambda_sv": lambda_sv,
        "use_sv_constraint": use_sv_constraint,
        "sv_lv_target": sv_lv_target_eff,
        "sv_rv_target": sv_rv_target_eff,
        "hr_target": hr_target_eff,
        # Ventricular pressure constraint
        "lambda_ventricular_pressure": lambda_ventricular_pressure,
        "use_ventricular_pressure_constraint": use_ventricular_pressure_constraint,
        "ventricular_peak_target_mmhg": ventricular_peak_target_mmhg,
        "baseline_ventricular_pressure": baseline_ventricular_pressure_worker,
        # Regularization
        "baseline_lsc_stats": baseline_lsc_stats,
        "Lscini_nominal": Lscini_nominal,
        "lambda_sarc": lambda_sarc,
        "lambda_reg": lambda_reg,
        "lambda_brain": lambda_brain,
        "sarc_band_factor": sarc_band_factor,
        "use_sarc_reg": use_sarc_reg,
        "use_param_reg": use_param_reg,
        "use_brain_symmetry": use_brain_symmetry,
        # GA-scaled parameter penalty
        "lambda_ga": lambda_ga,
        "ga_weight": ga_weight,
        "use_ga_param_reg": use_ga_param_reg,
        "sa_constraint_bundle": sa_constraint_bundle,
        # Grouping and Sobol
        "param_groups": PARAMETER_GROUPS,
        "sobol_max_st": sobol_max_st,
        "psv_bpm_by_metric": PSV_BPM_BY_METRIC,
        "lambda_cardiac_timing": lambda_cardiac_timing,
        "use_cardiac_timing_constraint": use_cardiac_timing_constraint,
        "cardiac_timing_targets": dict(active_timing_targets),
        "cardiac_timing_weights": dict(CARDIAC_TIMING_ACTIVE_WEIGHTS),
        "enforce_parameter_bounds": enforce_parameter_bounds,
        "moo_assessment_config": asdict(
            _default_moo_assessment_config(
                use_cco_constraint=use_cco_constraint,
                use_coronary_constraint=use_coronary_constraint,
                use_dominance_constraint=use_dominance_constraint,
                use_pressure_constraint=use_pressure_constraint,
                use_sv_constraint=use_sv_constraint,
                use_ventricular_pressure_constraint=use_ventricular_pressure_constraint,
                ventricular_peak_target_mmhg=ventricular_peak_target_mmhg,
            )
        ),
    }

    _configure_blas_thread_limits()
    logger.info(
        "Parallel candidate evaluation workers: %s (popsize=%s)",
        n_workers,
        resolved_popsize,
    )

    worker_pool_procs: Optional[List[mp.Process]] = None
    task_q: Optional[mp.Queue] = None
    result_q: Optional[mp.Queue] = None

    es = cma.CMAEvolutionStrategy(x0, sigma0, options)
    best_loss = float("inf")
    best_x_norm = None
    generation = 0
    best_generation_number = 0
    generations_without_improvement = 0
    termination_reason = "incomplete"
    penalty_lambdas = {
        "lambda_cco": float(lambda_cco),
        "lambda_cor": float(lambda_cor),
        "lambda_dom": float(lambda_dom),
        "lambda_pressure": float(lambda_pressure),
        "lambda_sv": float(lambda_sv),
        "lambda_ventricular_pressure": float(lambda_ventricular_pressure),
        "lambda_sarc": float(lambda_sarc),
        "lambda_reg": float(lambda_reg),
        "lambda_brain": float(lambda_brain),
        "lambda_ga": float(lambda_ga),
        "lambda_dimensionless": float(lambda_dimensionless),
        "lambda_velocity": float(lambda_velocity),
        "lambda_timing": float(lambda_timing),
        "lambda_cardiac_timing": float(lambda_cardiac_timing),
    }

    def _make_failed_record(sol_arr, extra: Dict) -> Dict:
        abs_by_name, _ = _apply_parameter_groups(
            np.asarray(sol_arr, dtype=np.float64),
            opt_param_names,
            nominal_values,
            opt_param_bounds_mult,
            PARAMETER_GROUPS,
        )
        rec = {p: float(abs_by_name[p]) for p in opt_param_names}
        rec.update(
            {
                "primary_loss": float("nan"),
                "loss_dimensionless": float("nan"),
                "loss_velocity": float("nan"),
                "biomarker_loss_dimensionless_sum": float("nan"),
                "biomarker_loss_velocity_sum": float("nan"),
                "lambda_dimensionless": float(lambda_dimensionless),
                "lambda_velocity": float(lambda_velocity),
                "cco_penalty": float("nan"),
                "cco_sim": float("nan"),
                "co_lv": float("nan"),
                "co_rv": float("nan"),
                "cco_target": float(cco_target),
                "cor_penalty": float("nan"),
                "coronary_fraction_sim": float("nan"),
                "coronary_target": float(coronary_target_fraction),
                "q_cor_mean_ml_s": float("nan"),
                "q_lvo_mean_ml_s": float("nan"),
                "q_rvo_mean_ml_s": float("nan"),
                "dominance_penalty": float("nan"),
                "co_rv_lv_ratio": float("nan"),
                "dominance_target": float(dominance_target),
                "pressure_penalty": float("nan"),
                "mean_p_la_mmHg": float("nan"),
                "mean_p_ra_mmHg": float("nan"),
                "sv_penalty": float("nan"),
                "sv_lv_sim_ml": float("nan"),
                "sv_rv_sim_ml": float("nan"),
                "sv_lv_target_ml": float(sv_lv_target_eff),
                "sv_rv_target_ml": float(sv_rv_target_eff),
                "hr_target_bpm": float(hr_target_eff),
                "sv_lv_penalty_term": float("nan"),
                "sv_rv_penalty_term": float("nan"),
                "sv_rv_dominance_fraction": float("nan"),
                "cco_sim_from_sv_ml_min": float("nan"),
                "cco_target_from_sv_ml_min": float(cco_target_from_sv),
                "lv_edv_ml": float("nan"),
                "rv_edv_ml": float("nan"),
                "lv_ef": float("nan"),
                "rv_ef": float("nan"),
                "ventricular_pressure_penalty": float("nan"),
                "ventricular_peak_pressure_penalty": float("nan"),
                "ventricular_baseline_pressure_penalty": float("nan"),
                "lv_p_max_mmHg": float("nan"),
                "rv_p_max_mmHg": float("nan"),
                "lv_pressure_wave_penalty": float("nan"),
                "rv_pressure_wave_penalty": float("nan"),
                "ventricular_peak_target_mmHg": float(ventricular_peak_target_mmhg),
                "sarc_penalty": float("nan"),
                "reg_penalty": float("nan"),
                "brain_penalty": float("nan"),
                "ga_param_penalty": float("nan"),
                "ga_weight": float(ga_weight),
                "sa_rc_coupling_count": float(len(rc_coupling_map)),
                "sa_scale_group_count": float(len(sa_constraint_bundle.get("scale_groups", []) or [])),
                "sa_symmetry_count": float(len(sa_constraint_bundle.get("symmetry_constraints", []) or [])),
                "sa_temporal_count": float(len(sa_constraint_bundle.get("temporal_constraints", []) or [])),
                "sa_hierarchy_count": float(len(sa_constraint_bundle.get("hierarchy_constraints", []) or [])),
                "sa_sum_eq_count": float(len(sa_constraint_bundle.get("sum_equality_constraints", []) or [])),
                "sa_approx_count": float(len(sa_constraint_bundle.get("approximation_constraints", []) or [])),
                "objective": 1e6,
                "invalid_reason": "solver",
            }
        )
        for r_param, info in sorted(rc_coupling_map.items()):
            c_key = f"sa_rc_{info['C_param'].replace('.', '_')}"
            rec[c_key] = float("nan")
        rec.update(extra)
        return rec

    try:
        while True:
            if _SlurmShutdown.requested:
                termination_reason = (
                    "sigxcpu"
                    if _SlurmShutdown.signal_name == "SIGXCPU"
                    else "sigterm"
                )
                logger.warning(
                    "SLURM termination (%s) after generation %s; dumping best state",
                    _SlurmShutdown.signal_name,
                    generation,
                )
                _append_ablation_inspection_log(
                    output_dir,
                    signal_name=str(_SlurmShutdown.signal_name or "SIGTERM"),
                    generation=generation,
                    best_loss=best_loss,
                )
                break

            solutions = es.ask()
            (
                fitnesses,
                worker_pool_procs,
                task_q,
                result_q,
                _ordered_records,
            ) = _evaluate_generation_candidates(
                solutions,
                generation + 1,
                worker_cfg,
                n_workers,
                hard_eval_timeout_s,
                _make_failed_record,
                eval_log,
                worker_pool_procs,
                task_q,
                result_q,
            )

            es.tell(solutions, fitnesses)
            es.disp()

            gen_best = min(fitnesses)
            gen_best_idx = fitnesses.index(gen_best)
            improved_global_best = gen_best < best_loss
            if improved_global_best:
                best_x_norm = solutions[gen_best_idx].copy()
                # Only reset patience when the improvement is meaningful
                # (at least 0.01, i.e. a change in the second decimal place).
                if best_loss - gen_best >= 0.01:
                    generations_without_improvement = 0
                    logger.debug(
                        "Meaningful improvement: %.4f -> %.4f (delta=%.4f)",
                        best_loss, gen_best, best_loss - gen_best,
                    )
                best_loss = gen_best
            else:
                generations_without_improvement += 1

            generation += 1
            if improved_global_best:
                best_generation_number = generation

            logger.info(
                "Gen %s: best_loss=%.6f (patience %s/%s) evals=%s",
                generation, best_loss, generations_without_improvement,
                early_stop_patience, len(eval_log),
            )

            gen_records = eval_log[-len(fitnesses) :] if eval_log else []
            if gen_records:
                n_invalid_bounds = sum(
                    1 for r in gen_records if r.get("invalid_reason") == "bounds"
                )
                n_invalid_solver = sum(
                    1 for r in gen_records if r.get("invalid_reason") == "solver"
                )
                best_gen_rec = min(
                    gen_records, key=lambda r: r.get("objective", 1e9)
                )
                gen_snapshot = _build_generation_snapshot(
                    generation=generation,
                    n_evaluations=len(eval_log),
                    n_candidates=len(fitnesses),
                    generation_best_objective=float(gen_best),
                    global_best_objective=float(best_loss),
                    best_generation_number=best_generation_number,
                    best_candidate_record=best_gen_rec,
                    best_solution_normalized=np.asarray(
                        solutions[gen_best_idx], dtype=np.float64
                    ),
                    opt_param_names=opt_param_names,
                    active_targets=active_targets,
                    report_only_targets=REPORT_ONLY_TARGETS,
                    penalty_lambdas=penalty_lambdas,
                    ga_weight=ga_weight,
                )
                gen_snapshot["n_invalid_bounds"] = int(n_invalid_bounds)
                gen_snapshot["n_invalid_solver"] = int(n_invalid_solver)
                _save_generation_snapshot(
                    output_dir,
                    generation,
                    gen_snapshot,
                    best_generation_number,
                )

            if use_sv_constraint and eval_log:
                gen_records = eval_log[-len(fitnesses) :]
                if gen_records:
                    best_gen_rec = min(
                        gen_records, key=lambda r: r.get("objective", 1e9)
                    )
                    logger.info(
                        "Gen %s SV (best candidate): LV %.3f/%.3f mL | RV %.3f/%.3f mL | "
                        "CCO(SV*HR) %.1f/%.1f mL/min | RV dominance %.1f%% | J_SV=%.4f",
                        generation,
                        best_gen_rec.get("sv_lv_sim_ml", float("nan")),
                        best_gen_rec.get("sv_lv_target_ml", float("nan")),
                        best_gen_rec.get("sv_rv_sim_ml", float("nan")),
                        best_gen_rec.get("sv_rv_target_ml", float("nan")),
                        best_gen_rec.get("cco_sim_from_sv_ml_min", float("nan")),
                        best_gen_rec.get("cco_target_from_sv_ml_min", float("nan")),
                        (
                            float(best_gen_rec.get("sv_rv_dominance_fraction", float("nan")))
                            * 100.0
                            if np.isfinite(
                                best_gen_rec.get("sv_rv_dominance_fraction", float("nan"))
                            )
                            else float("nan")
                        ),
                        best_gen_rec.get("sv_penalty", float("nan")),
                    )

            if generations_without_improvement >= early_stop_patience:
                logger.info(
                    "Early stopping triggered: no meaningful improvement (>=0.01) "
                    "for %s generations.",
                    early_stop_patience,
                )
                termination_reason = "patience"
                break
    finally:
        _stop_worker_pool(worker_pool_procs, task_q, n_workers)

    elapsed = time.time() - t0
    logger.info("Finished in %.1f s (%s gens, %s evals).", elapsed, generation, len(eval_log))

    # ------------------------------------------------------------------
    # Final simulation
    # ------------------------------------------------------------------
    if best_x_norm is None:
        best_x_norm = np.array(x0)

    best_params_abs, _ = _apply_parameter_groups(
        np.asarray(best_x_norm, dtype=np.float64),
        opt_param_names,
        nominal_values,
        opt_param_bounds_mult,
        PARAMETER_GROUPS,
    )

    interface.model.resetStatesAndConstants()
    best_params_effective, best_sa_meta = _apply_sa_constraints(best_params_abs, sa_constraint_bundle)
    best_rc_coupled_params = best_sa_meta.get("rc_coupled_params", {})
    interface.set_parameters(best_params_effective)
    final_ok = interface.run_simulation(t_final=t_final, timeout_s=sim_timeout_s)

    if final_ok:
        final_outputs_raw = interface.extract_outputs()
        final_outputs = dict(final_outputs_raw)
        final_outputs.update(
            _compute_velocity_overlays(
                interface,
                final_outputs_raw,
                best_params_effective,
                opt_param_names,
                PSV_BPM_BY_METRIC,
            )
        )
        T_final_sim = float(interface.model.getConstant("Parameters", "T"))
        t_final_arr = np.asarray(interface.model.t)
        final_lsc_means = extract_mean_lsc(interface, t_final_arr, T_final_sim)
        cco_final, co_lv_f, co_rv_f = extract_cco_from_model(
            interface.model, t_final_arr, T_final_sim
        )
        frac_final, q_cor_f, q_lvo_f, q_rvo_f = extract_coronary_fraction_from_model(
            interface.model, t_final_arr, T_final_sim
        )
        sv_final_bundle = extract_stroke_volumes_from_model(
            interface.model, t_final_arr, T_final_sim
        )
    else:
        logger.warning("Final simulation failed; using best logged eval.")
        best_rec = min(eval_log, key=lambda r: r.get("objective", 1e9))
        final_outputs_raw = {k: best_rec.get(k, float("nan")) for k in active_targets}
        final_outputs = dict(final_outputs_raw)
        final_lsc_means = {}
        cco_final = co_lv_f = co_rv_f = float("nan")
        frac_final = q_cor_f = q_lvo_f = q_rvo_f = float("nan")
        sv_final_bundle = {}

    sv_f_lv = sv_f_rv = sv_f_dom = cco_f_sv = float("nan")
    if use_sv_constraint:
        if final_ok and sv_final_bundle:
            sv_f_lv = sv_final_bundle.get("sv_lv", float("nan"))
            sv_f_rv = sv_final_bundle.get("sv_rv", float("nan"))
            sv_f_dom = sv_final_bundle.get("sv_rv_dominance_fraction", float("nan"))
            cco_f_sv = sv_final_bundle.get("cco_forward", float("nan"))
        else:
            best_rec_sv = min(eval_log, key=lambda r: r.get("objective", 1e9)) if eval_log else {}
            sv_f_lv = float(best_rec_sv.get("sv_lv_sim_ml", float("nan")))
            sv_f_rv = float(best_rec_sv.get("sv_rv_sim_ml", float("nan")))
            sv_f_dom = float(best_rec_sv.get("sv_rv_dominance_fraction", float("nan")))
            cco_f_sv = float(best_rec_sv.get("cco_sim_from_sv_ml_min", float("nan")))
        logger.info(
            "Final stroke volumes: LV %.3f/%.3f mL | RV %.3f/%.3f mL | "
            "CCO(SV*HR) %.1f/%.1f mL/min | RV dominance %.1f%% (fetal ref %.0f–%.0f%%)",
            sv_f_lv,
            sv_lv_target_eff,
            sv_f_rv,
            sv_rv_target_eff,
            cco_f_sv,
            cco_target_from_sv,
            sv_f_dom * 100.0 if np.isfinite(sv_f_dom) else float("nan"),
            FETAL_SV_RV_DOMINANCE_FRAC_MIN * 100.0,
            FETAL_SV_RV_DOMINANCE_FRAC_MAX * 100.0,
        )

    logger.info("Final outputs vs active targets:")
    for k, tgt in active_targets.items():
        v_opt = final_outputs.get(k, float("nan"))
        v_base = baseline_outputs.get(k, float("nan"))
        logger.info("  %s: baseline=%.4f optimized=%.4f target=%.4f", k, v_base, v_opt, tgt)

    logger.info("Final report-only velocity comparison:")
    for k, tgt in REPORT_ONLY_TARGETS.items():
        v_opt = final_outputs.get(k, float("nan"))
        v_base = baseline_outputs.get(k, float("nan"))
        logger.info("  %s: baseline=%.4f optimized=%.4f target=%.4f", k, v_base, v_opt, tgt)

    logger.info(
        "Final CCO: %.1f mL/min (LV=%.1f, RV=%.1f) target=%.1f mL/min",
        cco_final,
        co_lv_f,
        co_rv_f,
        cco_target,
    )
    logger.info(
        "Final coronary fraction: %.4f (%.2f%%) target=%.3f (%.1f%%)",
        frac_final,
        frac_final * 100.0,
        coronary_target_fraction,
        coronary_target_fraction * 100.0,
    )

    # Final dominance ratio
    if final_ok and np.isfinite(co_lv_f) and co_lv_f > 0:
        dominance_ratio_final = co_rv_f / co_lv_f
        logger.info(
            "Final RV/LV dominance ratio: %.4f (CO_RV=%.1f, CO_LV=%.1f) target=%.4f",
            dominance_ratio_final,
            co_rv_f,
            co_lv_f,
            dominance_target,
        )
    else:
        logger.warning("Final RV/LV dominance ratio could not be computed.")

    optimized_biomarker_vals: Optional[Dict[str, float]] = {}
    for k in active_targets:
        v = final_outputs.get(k, float("nan"))
        if not np.isfinite(v):
            optimized_biomarker_vals = None
            break
        optimized_biomarker_vals[k] = float(v)
    if optimized_biomarker_vals is not None:
        (
            _,
            optimized_loss_dimensionless,
            optimized_loss_velocity,
            optimized_biomarker_sum_dim,
            optimized_biomarker_sum_vel,
        ) = compute_categorized_biomarker_loss(
            optimized_biomarker_vals,
            active_targets,
            active_weights,
            lambda_dimensionless,
            lambda_velocity,
        )
        logger.info(
            "Final categorized biomarker loss: total=%.4f "
            "(dimensionless=%.4f, velocity=%.4f; raw sums %.4f / %.4f)",
            optimized_loss_dimensionless + optimized_loss_velocity,
            optimized_loss_dimensionless,
            optimized_loss_velocity,
            optimized_biomarker_sum_dim,
            optimized_biomarker_sum_vel,
        )
    elif eval_log:
        best_rec = min(eval_log, key=lambda r: r.get("objective", 1e9))
        optimized_loss_dimensionless = float(best_rec.get("loss_dimensionless", float("nan")))
        optimized_loss_velocity = float(best_rec.get("loss_velocity", float("nan")))
        optimized_biomarker_sum_dim = float(
            best_rec.get("biomarker_loss_dimensionless_sum", float("nan"))
        )
        optimized_biomarker_sum_vel = float(
            best_rec.get("biomarker_loss_velocity_sum", float("nan"))
        )
        logger.info(
            "Final categorized biomarker loss from best eval log: dimensionless=%.4f velocity=%.4f",
            optimized_loss_dimensionless,
            optimized_loss_velocity,
        )
    else:
        optimized_loss_dimensionless = optimized_loss_velocity = float("nan")
        optimized_biomarker_sum_dim = optimized_biomarker_sum_vel = float("nan")

    womersley = compute_post_optimization_womersley(
        interface=interface,
        final_parameters=best_params_effective,
        optimized_parameter_names=opt_param_names,
    )
    logger.info("Post-optimization Womersley numbers:")
    for comp in womersley.get("compartments", []):
        alpha = comp.get("alpha")
        alpha_str = f"{alpha:.3f}" if alpha is not None else "n/a"
        logger.info("  %s: alpha=%s", comp.get("name"), alpha_str)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    def _safe(v):
        if v is None:
            return None
        if isinstance(v, str):
            return v
        if isinstance(v, (int, float, np.floating, np.integer)):
            fv = float(v)
            if np.isnan(fv) or np.isinf(fv):
                return None
            return fv
        return _json_ready_value(v)

    results = {
        "patient": {
            "study_id": PATIENT_ID,
            "GA_weeks": PATIENT_GA,
            "CPR": PATIENT_CPR,
            "is_iugr": PATIENT_IS_IUGR,
            "psv_bpm_by_metric": PSV_BPM_BY_METRIC,
        },
        "targets": active_targets,
        **(
            {
                "stroke_volume_targets": {
                    "SV_LV_target_ml": float(sv_lv_target_eff),
                    "SV_RV_target_ml": float(sv_rv_target_eff),
                    "HR_target_bpm": float(hr_target_eff),
                    "CCO_target_from_sv_ml_min": float(cco_target_from_sv),
                    "fetal_sv_rv_dominance_fraction_range": [
                        FETAL_SV_RV_DOMINANCE_FRAC_MIN,
                        FETAL_SV_RV_DOMINANCE_FRAC_MAX,
                    ],
                },
            }
            if use_sv_constraint
            else {}
        ),
        "biomarker_objective": {
            "lambda_dimensionless": float(lambda_dimensionless),
            "lambda_velocity": float(lambda_velocity),
            "lambda_timing": float(lambda_timing),
            "dimensionless_targets": active_dimensionless_targets,
            "velocity_targets": active_velocity_targets,
            "timing_targets": active_timing_targets,
            "baseline": {
                "primary_loss": _safe(
                    baseline_loss_dimensionless + baseline_loss_velocity
                    if np.isfinite(baseline_loss_dimensionless)
                    and np.isfinite(baseline_loss_velocity)
                    else float("nan")
                ),
                "loss_dimensionless": _safe(baseline_loss_dimensionless),
                "loss_velocity": _safe(baseline_loss_velocity),
                "biomarker_loss_dimensionless_sum": _safe(baseline_biomarker_sum_dim),
                "biomarker_loss_velocity_sum": _safe(baseline_biomarker_sum_vel),
            },
            "optimized": {
                "primary_loss": _safe(
                    optimized_loss_dimensionless + optimized_loss_velocity
                    if np.isfinite(optimized_loss_dimensionless)
                    and np.isfinite(optimized_loss_velocity)
                    else float("nan")
                ),
                "loss_dimensionless": _safe(optimized_loss_dimensionless),
                "loss_velocity": _safe(optimized_loss_velocity),
                "biomarker_loss_dimensionless_sum": _safe(optimized_biomarker_sum_dim),
                "biomarker_loss_velocity_sum": _safe(optimized_biomarker_sum_vel),
            },
        },
        "report_only_targets": REPORT_ONLY_TARGETS,
        "cardiac_timing": {
            "lambda_timing": float(lambda_timing),
            "legacy_penalty_lambda": float(lambda_cardiac_timing),
            "enabled": bool(use_cardiac_timing_constraint and CARDIAC_TIMING_TARGETS),
            "in_primary": bool(
                use_cardiac_timing_constraint
                and CARDIAC_TIMING_TARGETS
                and lambda_timing > 0.0
            ),
            "active_targets": dict(CARDIAC_TIMING_TARGETS),
            "report_only": dict(CARDIAC_TIMING_REPORT),
            "baseline": {
                "ICT_LV_s": _safe(baseline_outputs_raw.get("ICT_LV")),
                "ET_LV_s": _safe(baseline_outputs_raw.get("ET_LV")),
                "IRT_LV_s": _safe(baseline_outputs_raw.get("IRT_LV")),
                "MPI_LV": _safe(baseline_outputs_raw.get("MPI_LV")),
                "method": baseline_outputs_raw.get("cardiac_timing_method_LV"),
            },
            "optimized": {
                "ICT_LV_s": _safe(final_outputs_raw.get("ICT_LV")),
                "ET_LV_s": _safe(final_outputs_raw.get("ET_LV")),
                "IRT_LV_s": _safe(final_outputs_raw.get("IRT_LV")),
                "MPI_LV": _safe(final_outputs_raw.get("MPI_LV")),
                "method": final_outputs_raw.get("cardiac_timing_method_LV"),
            },
        },
        "patient_metrics": PATIENT_METRICS,
        "excluded_from_optimization": excluded_targets,
        "angle_independent_only": bool(angle_independent_only),
        "pss_active_biomarkers": list(active_biomarkers_for_selection),
        "n_penalties_or_constraints": int(n_penalties_or_constraints),
        **(
            {"parameter_selection": selection_meta}
            if selection_meta
            else {}
        ),
        "baseline": {
            "parameters": {p: float(nominal_values[p]) for p in opt_param_names},
            "outputs_raw": {k: _safe(v) for k, v in baseline_outputs_raw.items()},
            "outputs_with_velocity": {k: _safe(v) for k, v in baseline_outputs.items()},
            "cco": {
                "cco_sim_ml_min": _safe(cco_bl),
                "co_lv_ml_min": _safe(co_lv_bl),
                "co_rv_ml_min": _safe(co_rv_bl),
                "cco_target_ml_min": float(cco_target),
                "cco_target_source": cco_target_source,
            },
            "coronary": {
                "fraction_sim": _safe(frac_bl),
                "fraction_pct": _safe(frac_bl * 100.0) if not np.isnan(frac_bl) else None,
                "q_cor_mean_ml_s": _safe(q_cor_bl),
                "q_lvo_mean_ml_s": _safe(q_lvo_bl),
                "q_rvo_mean_ml_s": _safe(q_rvo_bl),
                "target_fraction": float(coronary_target_fraction),
            },
            "dominance": {
                "rv_lv_ratio": _safe(co_rv_bl / co_lv_bl) if (np.isfinite(co_lv_bl) and co_lv_bl > 0) else None,
                "co_lv_ml_min": _safe(co_lv_bl),
                "co_rv_ml_min": _safe(co_rv_bl),
                "target_ratio": float(dominance_target),
            },
            **(
                {
                    "stroke_volume": {
                        "sv_lv_ml": _safe(sv_baseline.get("sv_lv")),
                        "sv_rv_ml": _safe(sv_baseline.get("sv_rv")),
                        "sv_lv_net_ml": _safe(sv_baseline.get("sv_lv_net")),
                        "sv_rv_net_ml": _safe(sv_baseline.get("sv_rv_net")),
                        "hr_bpm": _safe(sv_baseline.get("hr_bpm")),
                        "cco_from_sv_ml_min": _safe(sv_baseline.get("cco_forward")),
                        "sv_rv_dominance_fraction": _safe(
                            sv_baseline.get("sv_rv_dominance_fraction")
                        ),
                        "sv_penalty": _safe(sv_pen_bl),
                    },
                }
                if use_sv_constraint
                else {}
            ),
        },
        "optimized": {
            "parameters": {p: float(v) for p, v in best_params_abs.items()},
            "parameters_effective_for_simulation": {
                p: float(best_params_effective[p]) for p in opt_param_names
            },
            "derived_rc_coupled_parameters": {
                p: float(v) for p, v in best_rc_coupled_params.items()
            },
            "parameter_ratios": {
                p: float(best_params_abs[p] / nominal_values[p]) for p in opt_param_names
            },
            "outputs_raw": {k: _safe(v) for k, v in final_outputs_raw.items()},
            "outputs_with_velocity": {k: _safe(v) for k, v in final_outputs.items()},
            "final_loss": float(best_loss),
            "cco": {
                "cco_sim_ml_min": _safe(cco_final),
                "co_lv_ml_min": _safe(co_lv_f),
                "co_rv_ml_min": _safe(co_rv_f),
                "cco_target_ml_min": float(cco_target),
                "cco_target_source": cco_target_source,
            },
            "coronary": {
                "fraction_sim": _safe(frac_final),
                "fraction_pct": _safe(frac_final * 100.0) if not np.isnan(frac_final) else None,
                "q_cor_mean_ml_s": _safe(q_cor_f),
                "q_lvo_mean_ml_s": _safe(q_lvo_f),
                "q_rvo_mean_ml_s": _safe(q_rvo_f),
                "target_fraction": float(coronary_target_fraction),
            },
            "dominance": {
                "rv_lv_ratio": _safe(co_rv_f / co_lv_f) if (final_ok and np.isfinite(co_lv_f) and co_lv_f > 0) else None,
                "co_lv_ml_min": _safe(co_lv_f),
                "co_rv_ml_min": _safe(co_rv_f),
                "target_ratio": float(dominance_target),
            },
            "stroke_volume": {
                "sv_lv_ml": _safe(sv_final_bundle.get("sv_lv") if final_ok else sv_f_lv),
                "sv_rv_ml": _safe(sv_final_bundle.get("sv_rv") if final_ok else sv_f_rv),
                "cco_from_sv_ml_min": _safe(
                    sv_final_bundle.get("cco_forward") if final_ok else cco_f_sv
                ),
                "sv_rv_dominance_fraction": _safe(
                    sv_final_bundle.get("sv_rv_dominance_fraction")
                    if final_ok
                    else sv_f_dom
                ),
                "targets": {
                    "SV_LV_target_ml": float(sv_lv_target_eff),
                    "SV_RV_target_ml": float(sv_rv_target_eff),
                    "HR_target_bpm": float(hr_target_eff),
                },
            },
            "womersley": womersley,
        },
        "constraints": {
            "cco": {
                "type": "cco_stability",
                "use_cco_constraint": use_cco_constraint,
                "lambda_cco": lambda_cco,
                "target_mode": "baseline",
                "cco_target_source": cco_target_source,
                "ga_weeks": PATIENT_GA,
                "cco_target_ml_min": float(cco_target),
                "cco_baseline_ml_min": _safe(cco_bl),
            },
            "coronary": {
                "type": "coronary_flow_fraction",
                "use_coronary_constraint": use_coronary_constraint,
                "lambda_cor": lambda_cor,
                "coronary_target_fraction": float(coronary_target_fraction),
                "coronary_target_pct": float(coronary_target_fraction * 100.0),
            },
            "dominance": {
                "type": "rv_lv_dominance",
                "use_dominance_constraint": use_dominance_constraint,
                "lambda_dom": lambda_dom,
                "dominance_target": float(dominance_target),
                "baseline_rv_lv_ratio": _safe(co_rv_bl / co_lv_bl) if (np.isfinite(co_lv_bl) and co_lv_bl > 0) else None,
            },
            "pressure": {
                "type": "mean_atrial_pressure_ordering",
                "use_pressure_constraint": use_pressure_constraint,
                "lambda_pressure": lambda_pressure,
                "rule": "mean_LA_pressure_mmHg < mean_RA_pressure_mmHg",
            },
            "stroke_volume": {
                "type": "ventricular_stroke_volume",
                "use_sv_constraint": use_sv_constraint,
                "lambda_sv": float(lambda_sv),
                "SV_LV_target_ml": float(sv_lv_target_eff),
                "SV_RV_target_ml": float(sv_rv_target_eff),
                "HR_target_bpm": float(hr_target_eff),
                "CCO_target_from_sv_ml_min": float(cco_target_from_sv),
                "integration": "forward_flow_clamped (max(Q,0) trapezoid over last cycle)",
                "flow_signals": {
                    "aov": "Bif_LVin_AA1out_Coronary_2out.Qo1",
                    "pv": "RV.Qo or Bif_PAin_LUNG1out_DA2out.Qo1",
                },
                "fetal_sv_rv_dominance_fraction_range": [
                    FETAL_SV_RV_DOMINANCE_FRAC_MIN,
                    FETAL_SV_RV_DOMINANCE_FRAC_MAX,
                ],
                "baseline_sv_rv_dominance_fraction": _safe(
                    sv_baseline.get("sv_rv_dominance_fraction")
                ),
            },
            "ventricular_pressure": {
                "type": "ventricular_pressure_physiology",
                "use_ventricular_pressure_constraint": use_ventricular_pressure_constraint,
                "lambda_ventricular_pressure": lambda_ventricular_pressure,
                "peak_target_mmHg": float(ventricular_peak_target_mmhg),
                "baseline_lv_p_max_mmHg": _safe(
                    float(np.max(ventricular_pressure_baseline["lv_pi"]))
                    if ventricular_pressure_baseline["lv_pi"].size >= 4
                    else float("nan")
                ),
                "baseline_rv_p_max_mmHg": _safe(
                    float(np.max(ventricular_pressure_baseline["rv_pi"]))
                    if ventricular_pressure_baseline["rv_pi"].size >= 4
                    else float("nan")
                ),
            },
            "ga_param": {
                "type": "ga_scaled_parameter_anchor",
                "use_ga_param_reg": use_ga_param_reg,
                "lambda_ga": lambda_ga,
                "sigma_ga_weeks": sigma_ga,
                "ga_weeks": PATIENT_GA,
                "ga_ref_weeks": 36.0,
                "ga_weight": float(ga_weight),
                "effective_lambda": float(lambda_ga * ga_weight),
            },
            "sa_rc_coupling": {
                "type": "rc_tau_preservation",
                "enabled": bool(rc_coupling_map),
                "pairs": [
                    {
                        "R_param": r_param,
                        "C_param": info["C_param"],
                        "nominal_R": float(info["nominal_R"]),
                        "nominal_C": float(info["nominal_C"]),
                        "tau_nominal": float(info["tau_nominal"]),
                    }
                    for r_param, info in sorted(rc_coupling_map.items())
                ],
            },
            "sa_other_constraints": {
                "scale_together_groups": sa_constraint_bundle.get("scale_groups", []) or [],
                "symmetry_constraints": sa_constraint_bundle.get("symmetry_constraints", []) or [],
                "temporal_constraints": sa_constraint_bundle.get("temporal_constraints", []) or [],
                "hierarchy_constraints": sa_constraint_bundle.get("hierarchy_constraints", []) or [],
                "sum_equality_constraints": sa_constraint_bundle.get("sum_equality_constraints", []) or [],
                "approximation_constraints": sa_constraint_bundle.get("approximation_constraints", []) or [],
            },
        },
        "regularization": {
            "use_sarcomere_reg": use_sarc_reg,
            "lambda_sarc": lambda_sarc,
            "sarc_band_factor": sarc_band_factor,
            "use_param_reg": use_param_reg,
            "lambda_reg": lambda_reg,
            "use_brain_symmetry": use_brain_symmetry,
            "lambda_brain": lambda_brain,
        },
        "optimization": {
            "algorithm": "CMA-ES",
            "optimization_summary_log": optimization_summary_log,
            "parameter_selection": dict(PATIENT_PARAM_SELECTION_META),
            "n_parameters": len(opt_param_names),
            "parameter_names": opt_param_names,
            "pss_set_label": pss_set_label,
            "enforce_parameter_bounds": enforce_parameter_bounds,
            "actual_evals": len(eval_log),
            "n_generations": generation,
            "elapsed_seconds": float(elapsed),
            "seed": seed,
            "sigma0": sigma0,
            "popsize": int(resolved_popsize),
            "t_final": t_final,
            "sim_timeout_s": sim_timeout_s,
            "n_workers": int(n_workers),
            "normalization": _build_normalization_metadata(
                opt_param_names, nominal_values, opt_param_bounds_mult
            ),
            "diagnostics": {
                **_build_cma_covariance_diagnostics(es),
                **_summarize_invalid_rates(eval_log),
            },
            "excluded_penalty": excluded_penalty,
            "termination_reason": termination_reason,
            "converged_via_patience": termination_reason == "patience",
        },
    }

    with open(os.path.join(output_dir, "optimization_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results -> %s", os.path.join(output_dir, "optimization_results.json"))

    log_path = os.path.join(output_dir, "optimization_log.csv")
    if eval_log:
        fieldnames: List[str] = []
        seen_fields: set = set()
        for rec in eval_log:
            for key in rec:
                if key not in seen_fields:
                    seen_fields.add(key)
                    fieldnames.append(key)
        with open(log_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(eval_log)
    logger.info("Log -> %s", log_path)

    write_optimization_status(
        output_dir,
        patient_id=PATIENT_ID,
        excluded_penalty=excluded_penalty,
        termination_reason=termination_reason,
        elapsed_seconds=float(elapsed),
        final_total_loss=float(best_loss),
        eval_log=eval_log,
    )

    logger.info("=" * 65)
    logger.info("OPTIMIZATION COMPLETE")
    logger.info("=" * 65)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Optimize fetal cardiovascular model with both CCO stability and "
            "coronary flow fraction constraints applied simultaneously."
        )
    )
    p.add_argument("--output", default=None, help="Output directory")
    p.add_argument(
        "--patient-id",
        type=int,
        default=None,
        help="Patient ID from IMPACT_optimisation_patients.xlsx (column 'Cod').",
    )
    p.add_argument(
        "--clinical-data-xlsx",
        default=str(DEFAULT_CLINICAL_DATA_PATH),
        help="Path to IMPACT_optimisation_patients.xlsx file.",
    )
    p.add_argument(
        "--list-optimisable-patients",
        action="store_true",
        help="Print patient IDs that pass the minimum clinical gate and exit.",
    )
    p.add_argument(
        "--check-patient",
        action="store_true",
        help="Print clinical/parameter assessment for --patient-id and exit.",
    )
    p.add_argument("--t_final", type=float, default=20.0, help="Simulation duration in seconds")
    p.add_argument("--sim_timeout", type=int, default=40, help="Max wall-clock seconds per simulation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sigma0", type=float, default=0.3)
    p.add_argument("--popsize", type=int, default=None)
    p.add_argument(
        "--hard_eval_timeout",
        type=int,
        default=None,
        help="Hard per-candidate watchdog timeout in seconds",
    )
    p.add_argument(
        "--n_workers",
        type=int,
        default=None,
        help=(
            "Number of parallel candidate-evaluation worker processes "
            "(default: SLURM_CPUS_PER_TASK or 1)"
        ),
    )
    p.add_argument("--show_solver_stderr", action="store_true")
    # Biomarker category weights (primary objective)
    p.add_argument(
        "--lambda_dimensionless",
        type=float,
        default=DEFAULT_LAMBDA_DIMENSIONLESS,
        help=(
            "Category weight for dimensionless/ratio biomarkers (PI, RI, CPR). "
            f"Default: {DEFAULT_LAMBDA_DIMENSIONLESS}"
        ),
    )
    p.add_argument(
        "--lambda_velocity",
        type=float,
        default=DEFAULT_LAMBDA_VELOCITY,
        help=(
            "Category weight for absolute velocity biomarkers (PSV, EDV, TAMXV, DV peaks). "
            f"Default: {DEFAULT_LAMBDA_VELOCITY}"
        ),
    )
    p.add_argument(
        "--lambda_timing",
        type=float,
        default=DEFAULT_LAMBDA_TIMING,
        help=(
            "Category weight for LV timing biomarkers (ICT_LV, ET_LV, IRT_LV). "
            f"Default: {DEFAULT_LAMBDA_TIMING}"
        ),
    )
    p.add_argument(
        "--lambda_cardiac_timing",
        type=float,
        default=DEFAULT_LAMBDA_CARDIAC_TIMING,
        help=(
            "Legacy cardiac timing penalty weight when timing is not in the primary objective. "
            f"Default: {DEFAULT_LAMBDA_CARDIAC_TIMING}"
        ),
    )
    p.add_argument(
        "--no-cardiac-timing",
        "--no_cardiac_timing_constraint",
        dest="no_cardiac_timing_constraint",
        action="store_true",
        help="Disable the cardiac timing constraint (ICT/ET/IRT active targets)",
    )
    # CCO constraint
    p.add_argument("--lambda_cco", type=float, default=1.0, help="CCO stability constraint weight")
    p.add_argument("--no_cco_constraint", action="store_true", help="Disable the CCO stability constraint")
    # Coronary constraint
    p.add_argument(
        "--lambda_cor",
        type=float,
        default=1.0,
        help="Coronary flow fraction constraint weight",
    )
    p.add_argument("--no_coronary_constraint", action="store_true", help="Disable the coronary flow fraction constraint")
    p.add_argument(
        "--coronary_target",
        type=float,
        default=CORONARY_FRACTION_TARGET,
        help=f"Target coronary fraction of CCO (default: {CORONARY_FRACTION_TARGET})",
    )
    # Dominance constraint
    p.add_argument(
        "--lambda_dom",
        type=float,
        default=1.0,
        help="RV/LV dominance constraint weight",
    )
    p.add_argument(
        "--no_dominance_constraint",
        action="store_true",
        help="Disable the RV/LV dominance constraint",
    )
    p.add_argument(
        "--dominance_target",
        type=float,
        default=None,
        help="Optional RV/LV CO ratio target override (default: value loaded from clinical data).",
    )
    # Pressure ordering constraint
    p.add_argument(
        "--lambda_pressure",
        type=float,
        default=10.0,
        help="Mean atrial pressure ordering constraint weight (LA must stay below RA)",
    )
    p.add_argument(
        "--no_pressure_constraint",
        action="store_true",
        help="Disable mean atrial pressure ordering constraint",
    )
    # Stroke volume constraints
    p.add_argument(
        "--lambda_sv",
        "--lambda_ventricular",
        dest="lambda_sv",
        type=float,
        default=DEFAULT_LAMBDA_SV,
        help="Stroke volume constraint weight (LV and RV forward SV vs targets)",
    )
    p.add_argument(
        "--no_sv_constraint",
        "--no_ventricular_constraint",
        dest="no_sv_constraint",
        action="store_true",
        help="Disable LV/RV stroke volume constraints",
    )
    p.add_argument(
        "--sv_lv_target",
        type=float,
        default=None,
        help="LV stroke volume target (mL); default: baseline forward SV",
    )
    p.add_argument(
        "--sv_rv_target",
        type=float,
        default=None,
        help="RV stroke volume target (mL); default: baseline forward SV",
    )
    p.add_argument(
        "--hr_target",
        type=float,
        default=None,
        help="Heart rate target (bpm) for CCO= (SV_LV+SV_RV)*HR; default: 60/T from model",
    )
    # Ventricular pressure constraints
    p.add_argument(
        "--lambda_ventricular_pressure",
        type=float,
        default=5.0,
        help=(
            "Ventricular pressure constraint weight (LV+RV peak ~35 mmHg + baseline waveform). "
            "Lower if Doppler fit worsens; raise if pressures drift from 35 mmHg."
        ),
    )
    p.add_argument(
        "--no_ventricular_pressure_constraint",
        action="store_true",
        help="Disable ventricular peak-pressure and baseline-waveform constraints",
    )
    p.add_argument(
        "--ventricular_peak_target",
        type=float,
        default=VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG,
        help="Target peak intracavitary ventricular pressure over a cycle (mmHg)",
    )
    # Regularization
    p.add_argument("--lambda_sarc", type=float, default=0.5)
    p.add_argument("--lambda_reg", type=float, default=0.1)
    p.add_argument("--lambda_brain", type=float, default=0.2)
    p.add_argument("--sarc_band", type=float, default=2.0)
    p.add_argument(
        "--no_sarc_reg",
        action="store_true",
        default=True,
        help="Disable sarcomere regularization (default: disabled)",
    )
    p.add_argument("--sarc_reg", action="store_true", help="Enable sarcomere regularization")
    p.add_argument("--no_param_reg", action="store_true")
    p.add_argument("--no_brain_symmetry", action="store_true")
    # GA-scaled parameter penalty
    p.add_argument(
        "--lambda_ga",
        type=float,
        default=0.5,
        help="Base weight for the GA-scaled parameter penalty",
    )
    p.add_argument(
        "--sigma_ga",
        type=float,
        default=5.0,
        help="Exponential decay length in weeks for the GA weight",
    )
    p.add_argument("--no_ga_param_reg", action="store_true", help="Disable the GA-scaled parameter penalty")
    p.add_argument("--exclude_target", action="append", default=[])
    p.add_argument(
        "--angle-independent-only",
        action="store_true",
        help=(
            "Optimize only angle-independent biomarkers (CPR, PI, RI): exclude velocity "
            "targets and LV timing from the objective and PSS parameter selection"
        ),
    )
    p.add_argument(
        "--early_stop_patience",
        type=int,
        default=24,
        help="MOO/CMA-ES: generations without meaningful improvement (>=0.01) before early stopping",
    )
    p.add_argument(
        "--early_stop_tol",
        type=float,
        default=0.001,
        help="Tolerance threshold for early stopping convergence checker",
    )
    p.add_argument(
        "--warm-start-json",
        default=None,
        help=(
            "Path to generation_states/best.json from a prior stage for CMA-ES warm-start "
            "(normalized parameter vector)"
        ),
    )
    p.add_argument(
        "--algorithm",
        choices=("cma-es", "nsga2"),
        default="cma-es",
        help="Optimization algorithm (default: cma-es)",
    )
    p.add_argument("--pop-size", type=int, default=100, help="NSGA-II population size")
    p.add_argument(
        "--n-gen",
        type=int,
        default=200,
        help="Deprecated for NSGA-II (MOO uses patience-only termination; value ignored)",
    )
    p.add_argument(
        "--moo-objective-formulation",
        choices=(
            MOO_OBJECTIVE_FORMULATION_GROUPED,
            MOO_OBJECTIVE_FORMULATION_PER_BIOMARKER,
        ),
        default=MOO_OBJECTIVE_FORMULATION_GROUPED,
        help=(
            "MOO objective layout: grouped (3 reliability groups) or "
            "per_biomarker (one objective per active target)"
        ),
    )
    p.add_argument(
        "--no-velocity-objectives",
        action="store_true",
        help="Exclude all velocity biomarkers (PSV/EDV/DV peaks) from MOO objectives",
    )
    p.add_argument(
        "--moo-selection",
        default="knee",
        help=(
            "Knee selection method for MOO export "
            "(knee, min-f1, min-f2, min-f3, min-angle-independent, min-angle-dependent, min-timing)"
        ),
    )
    p.add_argument("--peak-tolerance-mmhg", type=float, default=5.0)
    p.add_argument(
        "--opt-param-names",
        default=None,
        help=(
            "Comma-separated Parameters.* names, path to JSON list, or parameter_sets.json "
            "(use with --pss-set)"
        ),
    )
    p.add_argument(
        "--pss-set",
        choices=("A", "B", "C"),
        default=None,
        help="PSS parameter subset label (reads Optimization/pss_results/parameter_sets.json)",
    )
    p.add_argument(
        "--parameter-sets-json",
        default=str(_SCRIPT_DIR / "pss_results" / "parameter_sets.json"),
        help="Path to parameter_sets.json for --pss-set",
    )
    p.add_argument(
        "--sa-results-dir",
        default=None,
        help="Sobol SA results directory (default: results_morris_then_sobol)",
    )
    p.add_argument(
        "--no-parameter-bounds",
        action="store_true",
        help=(
            "Do not reject candidates outside SA bounds_multiplier; keep R/C/Vwall > 0 only. "
            "bounds_multiplier still defines normalization; lambda_reg/lambda_ga penalize drift."
        ),
    )
    p.add_argument(
        "--exclude_penalty",
        default=None,
        help=(
            "Ablation: disable one physiological penalty term "
            f"({', '.join(list_ablatable_penalties())}). "
            "Use 'None' for full constraints (default)."
        ),
    )
    return p.parse_args()


# Initialize defaults from workbook for import-time compatibility.
configure_patient_from_clinical_data(DEFAULT_PATIENT_ID, DEFAULT_CLINICAL_DATA_PATH)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    args = parse_args()
    clinical_xlsx = Path(args.clinical_data_xlsx).resolve()

    if args.list_optimisable_patients:
        patient_ids = list_optimisable_patient_ids(
            clinical_xlsx,
            sa_results_dir=Path(args.sa_results_dir).resolve() if args.sa_results_dir else None,
        )
        print(" ".join(str(pid) for pid in patient_ids))
        raise SystemExit(0)

    if args.check_patient:
        if args.patient_id is None:
            raise SystemExit("--check-patient requires --patient-id")
        assessment = assess_patient_clinical_data(
            args.patient_id,
            clinical_xlsx,
            sa_results_dir=Path(args.sa_results_dir).resolve() if args.sa_results_dir else None,
        )
        print(json.dumps(assessment, indent=2))
        raise SystemExit(0 if assessment.get("optimizable") else 1)

    if args.patient_id is None:
        raise SystemExit("--patient-id is required unless using --list-optimisable-patients")

    # Build default results directory named with patient id and timestamp
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    default_dir = str(_SCRIPT_DIR / "results" / f"{args.patient_id}_{timestamp}")
    resolved_output_dir = _extract_output_dir_from_argv(default_dir)
    os.makedirs(resolved_output_dir, exist_ok=True)
    terminal_log_path = os.path.join(resolved_output_dir, "terminal_output.log")

    fd_tee: Optional[_FdTeeRedirector] = None
    try:
        fd_tee = _FdTeeRedirector(terminal_log_path)
        fd_tee.start()
    except Exception as exc:
        logger.warning("Unable to start terminal capture: %s", exc)

    try:
        logger.info("Terminal output saved to: %s", terminal_log_path)
        configure_patient_from_clinical_data(
            patient_id=args.patient_id,
            xlsx_path=clinical_xlsx,
        )
        resolved_output_dir = args.output or resolved_output_dir

        if args.algorithm == "nsga2":
            from moo_run import run_moo_optimization

            moo_result = run_moo_optimization(
                t_final=args.t_final,
                sim_timeout_s=args.sim_timeout,
                seed=args.seed,
                output_dir=resolved_output_dir,
                hard_eval_timeout_s=args.hard_eval_timeout,
                suppress_solver_stderr=not args.show_solver_stderr,
                n_workers=args.n_workers,
                pop_size=args.pop_size,
                early_stop_patience=args.early_stop_patience,
                early_stop_tol=args.early_stop_tol,
                lambda_cco=args.lambda_cco,
                use_cco_constraint=not args.no_cco_constraint,
                lambda_cor=args.lambda_cor,
                use_coronary_constraint=not args.no_coronary_constraint,
                coronary_target_fraction=args.coronary_target,
                lambda_dom=args.lambda_dom,
                use_dominance_constraint=not args.no_dominance_constraint,
                dominance_target=(
                    args.dominance_target
                    if args.dominance_target is not None
                    else DOMINANCE_RV_LV_TARGET
                ),
                lambda_pressure=args.lambda_pressure,
                use_pressure_constraint=not args.no_pressure_constraint,
                lambda_sv=args.lambda_sv,
                use_sv_constraint=not args.no_sv_constraint,
                sv_lv_target=args.sv_lv_target,
                sv_rv_target=args.sv_rv_target,
                hr_target=args.hr_target,
                lambda_ventricular_pressure=args.lambda_ventricular_pressure,
                use_ventricular_pressure_constraint=not args.no_ventricular_pressure_constraint,
                ventricular_peak_target_mmhg=args.ventricular_peak_target,
                peak_tolerance_mmhg=args.peak_tolerance_mmhg,
                lambda_sarc=args.lambda_sarc,
                lambda_reg=args.lambda_reg,
                lambda_brain=args.lambda_brain,
                sarc_band_factor=args.sarc_band,
                use_sarc_reg=args.sarc_reg,
                use_param_reg=not args.no_param_reg,
                use_brain_symmetry=not args.no_brain_symmetry,
                lambda_ga=args.lambda_ga,
                sigma_ga=args.sigma_ga,
                use_ga_param_reg=not args.no_ga_param_reg,
                exclude_targets=args.exclude_target,
                lambda_dimensionless=args.lambda_dimensionless,
                lambda_velocity=args.lambda_velocity,
                lambda_timing=args.lambda_timing,
                lambda_cardiac_timing=args.lambda_cardiac_timing,
                use_cardiac_timing_constraint=not args.no_cardiac_timing_constraint,
                moo_objective_formulation=args.moo_objective_formulation,
                include_velocity_objectives=not args.no_velocity_objectives,
                warm_start_json=args.warm_start_json,
                selection_method=args.moo_selection,
            )
            logger.info("MOO complete: %s", moo_result)
        else:
            resolved_opt_params = None
            if args.pss_set or args.opt_param_names:
                resolved_opt_params = _parse_opt_param_names_arg(
                    args.opt_param_names,
                    pss_set=args.pss_set,
                    parameter_sets_json=args.parameter_sets_json,
                )
            run_kwargs = dict(
                t_final=args.t_final,
                sim_timeout_s=args.sim_timeout,
                seed=args.seed,
                output_dir=resolved_output_dir,
                sigma0=args.sigma0,
                popsize=args.popsize,
                hard_eval_timeout_s=args.hard_eval_timeout,
                suppress_solver_stderr=not args.show_solver_stderr,
                n_workers=args.n_workers,
                lambda_cco=args.lambda_cco,
                use_cco_constraint=not args.no_cco_constraint,
                lambda_cor=args.lambda_cor,
                use_coronary_constraint=not args.no_coronary_constraint,
                coronary_target_fraction=args.coronary_target,
                lambda_dom=args.lambda_dom,
                use_dominance_constraint=not args.no_dominance_constraint,
                dominance_target=(
                    args.dominance_target
                    if args.dominance_target is not None
                    else DOMINANCE_RV_LV_TARGET
                ),
                lambda_pressure=args.lambda_pressure,
                use_pressure_constraint=not args.no_pressure_constraint,
                lambda_sv=args.lambda_sv,
                use_sv_constraint=not args.no_sv_constraint,
                sv_lv_target=args.sv_lv_target,
                sv_rv_target=args.sv_rv_target,
                hr_target=args.hr_target,
                lambda_ventricular_pressure=args.lambda_ventricular_pressure,
                use_ventricular_pressure_constraint=not args.no_ventricular_pressure_constraint,
                ventricular_peak_target_mmhg=args.ventricular_peak_target,
                lambda_sarc=args.lambda_sarc,
                lambda_reg=args.lambda_reg,
                lambda_brain=args.lambda_brain,
                sarc_band_factor=args.sarc_band,
                use_sarc_reg=args.sarc_reg,
                use_param_reg=not args.no_param_reg,
                use_brain_symmetry=not args.no_brain_symmetry,
                lambda_ga=args.lambda_ga,
                sigma_ga=args.sigma_ga,
                use_ga_param_reg=not args.no_ga_param_reg,
                exclude_targets=args.exclude_target,
                early_stop_patience=args.early_stop_patience,
                lambda_dimensionless=args.lambda_dimensionless,
                lambda_velocity=args.lambda_velocity,
                lambda_timing=args.lambda_timing,
                lambda_cardiac_timing=args.lambda_cardiac_timing,
                use_cardiac_timing_constraint=not args.no_cardiac_timing_constraint,
                warm_start_json=args.warm_start_json,
                opt_param_names=resolved_opt_params,
                sa_results_dir=args.sa_results_dir,
                pss_set_label=args.pss_set,
                enforce_parameter_bounds=not args.no_parameter_bounds,
                angle_independent_only=args.angle_independent_only,
            )
            apply_penalty_exclusion_overrides(run_kwargs, args.exclude_penalty)
            run_optimization(**run_kwargs)
    except KeyboardInterrupt:
        logger.info("Optimization interrupted by user.")
        raise SystemExit(130) from None
    except SystemExit:
        raise
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
        raise SystemExit(1) from None
    finally:
        if fd_tee is not None:
            fd_tee.stop()
