from typing import Any, Dict, Tuple, List, Optional, Union
import numpy as np
import math
import logging
import json
from pathlib import Path
from metrics import NUMERIC_EPS
from scaling import normalized_to_absolute

logger = logging.getLogger(__name__)

# SA configuration paths
_SCRIPT_DIR = Path(__file__).resolve().parent
SA_DIR = _SCRIPT_DIR.parent / "SA"
SA_CONFIG_PATH = SA_DIR / "sa_constraints_config.json"

# SA margins
_SA_MARGIN_FACTOR = 0.95
_SA_MARGIN_INVERSE = 1.0 / _SA_MARGIN_FACTOR

# SA Coupling Pairs
SA_RC_COUPLING_PAIRS = (
    ("Parameters.Rplac", "Parameters.Cplac"),
    ("Parameters.Rplac_prox", "Parameters.Cfoo"),
    ("Parameters.Rua", "Parameters.Cua"),
    ("Parameters.Rpa", "Parameters.Cpa"),
)

# Component Constants
_LV_AoV_COMP = 'Bif_LVin_AA1out_Coronary_2out'
_RV_PV_COMP = 'Bif_PAin_LUNG1out_DA2out'
_CORONARY_COMP = 'Coronary_R'
_CORONARY_BIF = 'Bif_LVin_AA1out_Coronary_2out'

# Trapezoid integration helper
_trapz = getattr(np, "trapezoid", None) or np.trapz


CORONARY_FRACTION_TARGET = 0.03

def _apply_parameter_groups(
    x_norm: np.ndarray,
    param_names: List[str],
    nominal_values: Dict[str, float],
    bounds_mult: Dict[str, Tuple[float, float]],
    param_groups: List[List[str]],
) -> Tuple[Dict[str, float], np.ndarray]:
    abs_values = normalized_to_absolute(x_norm, param_names, nominal_values, bounds_mult)
    abs_by_name = dict(zip(param_names, abs_values))

    for group in param_groups:
        ref = group[0]
        if ref not in abs_by_name or ref not in nominal_values:
            continue
        nom_ref = float(nominal_values[ref])
        if not (np.isfinite(nom_ref) and abs(nom_ref) > NUMERIC_EPS):
            continue
        multiplier = float(abs_by_name[ref]) / nom_ref
        for pname in group[1:]:
            if pname in abs_by_name and pname in nominal_values:
                abs_by_name[pname] = float(nominal_values[pname]) * multiplier

    # Back-compute normalized values (no hard bounds)
    grouped_x_norm = np.array(x_norm, dtype=np.float64, copy=True)
    idx_map = {p: i for i, p in enumerate(param_names)}
    for pname, abs_val in abs_by_name.items():
        idx = idx_map.get(pname)
        if idx is None:
            continue
        nom = nominal_values[pname]
        lo_m, hi_m = bounds_mult[pname]
        lo_abs = nom * lo_m
        hi_abs = nom * hi_m
        if hi_abs > lo_abs:
            grouped_x_norm[idx] = (abs_val - lo_abs) / (hi_abs - lo_abs)
        else:
            grouped_x_norm[idx] = 0.5

    return abs_by_name, grouped_x_norm

def _build_sa_rc_coupling_map(interface, nominal_values: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    rc_map: Dict[str, Dict[str, float]] = {}
    for r_param, c_param in SA_RC_COUPLING_PAIRS:
        if r_param not in nominal_values:
            continue
        try:
            _, c_name = c_param.split(".", 1)
            nominal_r = float(nominal_values[r_param])
            nominal_c = float(interface.model.getConstant("Parameters", c_name))
        except Exception as exc:
            logger.warning("Skipping SA R-C coupling %s/%s: %s", r_param, c_param, exc)
            continue

        if not (
            np.isfinite(nominal_r)
            and np.isfinite(nominal_c)
            and nominal_r > NUMERIC_EPS
            and nominal_c > NUMERIC_EPS
        ):
            logger.warning(
                "Skipping SA R-C coupling %s/%s: invalid nominals (R=%s, C=%s).",
                r_param,
                c_param,
                nominal_r,
                nominal_c,
            )
            continue

        rc_map[r_param] = {
            "C_param": c_param,
            "nominal_R": nominal_r,
            "nominal_C": nominal_c,
            "tau_nominal": nominal_r * nominal_c,
        }
    return rc_map

def _apply_sa_rc_coupling(
    parameter_updates: Dict[str, float],
    rc_coupling_map: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    coupled = dict(parameter_updates)
    applied_c_params: Dict[str, float] = {}

    for r_param, info in rc_coupling_map.items():
        if r_param not in coupled:
            continue
        new_r = float(coupled[r_param])
        tau = float(info["tau_nominal"])
        if new_r <= NUMERIC_EPS:
            continue
        new_c = tau / new_r
        coupled[info["C_param"]] = new_c
        applied_c_params[info["C_param"]] = new_c

    return coupled, applied_c_params

def _resolve_sa_param_name(name: str, all_param_names: set) -> Optional[str]:
    if not name:
        return None

    candidate = str(name).strip()
    if "Palameters." in candidate:
        candidate = candidate.replace("Palameters.", "Parameters.")
    if candidate in all_param_names:
        return candidate

    if not candidate.startswith("Parameters."):
        candidate = f"Parameters.{candidate}"

    short = candidate.split(".")[-1].lower()
    for p in all_param_names:
        if p.split(".")[-1].lower() == short:
            return p

    return None

def _build_sa_constraint_bundle(
    interface,
    nominal_values: Dict[str, float],
    opt_param_names: List[str],
) -> Dict[str, object]:
    bundle: Dict[str, object] = {
        "rc_coupling_map": _build_sa_rc_coupling_map(interface, nominal_values),
        "scale_groups": [],
        "symmetry_constraints": [],
        "temporal_constraints": [],
        "hierarchy_constraints": [],
        "sum_equality_constraints": [],
        "approximation_constraints": [],
        "nominal_lookup": {},
    }

    if not SA_CONFIG_PATH.exists():
        logger.warning("SA constraint config not found: %s", SA_CONFIG_PATH)
        return bundle

    try:
        with open(SA_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as exc:
        logger.warning("Unable to parse SA constraint config: %s", exc)
        return bundle

    params_cfg = cfg.get("parameters", {})
    constraints_cfg = cfg.get("constraints", {})
    all_param_names = set(params_cfg.keys())
    opt_set = set(opt_param_names)

    nominal_lookup: Dict[str, float] = {}

    def _get_nominal(pname: str) -> Optional[float]:
        if pname in nominal_lookup:
            return nominal_lookup[pname]
        try:
            comp, var = pname.split(".", 1)
            val = float(interface.model.getConstant(comp, var))
            nominal_lookup[pname] = val
            return val
        except Exception:
            return None

    # 1) Scale-together groups
    groups: Dict[str, set] = {}
    rc_params = set(bundle["rc_coupling_map"].keys())
    rc_params |= {info["C_param"] for info in bundle["rc_coupling_map"].values()}
    for pname in opt_param_names:
        meta = params_cfg.get(pname, {})
        if not meta:
            continue
        g = meta.get("scale_group")
        if not g:
            continue
        if pname in rc_params:
            continue
        if g not in groups:
            groups[g] = set()
        groups[g].add(pname)
    bundle["scale_groups"] = [sorted(list(members)) for members in groups.values()]

    # 2) Symmetry constraints
    symmetry_pairs = set()
    for pname, meta in params_cfg.items():
        sym = meta.get("symmetry")
        if not sym:
            continue
        p1 = _resolve_sa_param_name(sym.get("param1"), all_param_names)
        p2 = _resolve_sa_param_name(sym.get("param2"), all_param_names)
        if not p1 or not p2:
            continue
        if p1 not in opt_set or p2 not in opt_set:
            continue
        key = tuple(sorted((p1, p2)))
        if key in symmetry_pairs:
            continue
        symmetry_pairs.add(key)
        bundle["symmetry_constraints"].append({"param1": key[0], "param2": key[1]})

    # 3) Temporal constraints
    temporal_seen = set()
    for c in constraints_cfg.get("temporal_sum_limit", []):
        comps = []
        valid = True
        for raw in c.get("components", []):
            resolved = _resolve_sa_param_name(raw, all_param_names)
            if not resolved:
                valid = False
                break
            comps.append(resolved)
        limit = _resolve_sa_param_name(c.get("limit"), all_param_names)
        if not (valid and limit):
            continue
        if not any(p in opt_set for p in comps):
            continue
        key = (tuple(sorted(comps)), limit)
        if key in temporal_seen:
            continue
        temporal_seen.add(key)
        bundle["temporal_constraints"].append({"components": comps, "limit": limit})

    # 4) Hierarchy constraints
    hierarchy_seen = set()
    for c in constraints_cfg.get("hierarchy", []):
        left = _resolve_sa_param_name(c.get("left"), all_param_names)
        right = _resolve_sa_param_name(c.get("right"), all_param_names)
        op = c.get("operator")
        if not (left and right and op in ("<", ">")):
            continue
        if left not in opt_set or right not in opt_set:
            continue
        key = (left, right, op)
        if key in hierarchy_seen:
            continue
        hierarchy_seen.add(key)
        bundle["hierarchy_constraints"].append({"left": left, "right": right, "operator": op})

    # 5) Sum-equality constraints
    sum_seen = set()
    for c in constraints_cfg.get("sum_equality", []):
        target = _resolve_sa_param_name(c.get("target"), all_param_names)
        parts = []
        valid = True
        for raw in c.get("parts", []):
            resolved = _resolve_sa_param_name(raw, all_param_names)
            if not resolved:
                valid = False
                break
            parts.append(resolved)
        if not (valid and target):
            continue
        if target not in opt_set or not all(p in opt_set for p in parts):
            continue
        key = (target, tuple(sorted(parts)))
        if key in sum_seen:
            continue
        sum_seen.add(key)
        bundle["sum_equality_constraints"].append({"target": target, "parts": parts})

    # 6) Approximation constraints
    approx_seen = set()
    for pname, meta in params_cfg.items():
        for c in meta.get("constraints", []) or []:
            if c.get("type") != "approximation":
                continue
            p1 = _resolve_sa_param_name(c.get("param1"), all_param_names)
            p2 = _resolve_sa_param_name(c.get("param2"), all_param_names)
            if not (p1 and p2):
                continue
            if p1 not in opt_set or p2 not in opt_set:
                continue
            key = tuple(sorted((p1, p2)))
            if key in approx_seen:
                continue
            approx_seen.add(key)
            bundle["approximation_constraints"].append({"param1": key[0], "param2": key[1]})

    bundle["nominal_lookup"] = nominal_lookup
    return bundle

def _apply_sa_constraints(
    parameter_updates: Dict[str, float],
    sa_constraint_bundle: Dict[str, object],
) -> Tuple[Dict[str, float], Dict[str, object]]:
    vals = dict(parameter_updates)
    rc_map = sa_constraint_bundle.get("rc_coupling_map", {}) or {}
    nominal_lookup = sa_constraint_bundle.get("nominal_lookup", {}) or {}

    vals, rc_coupled_params = _apply_sa_rc_coupling(vals, rc_map)

    # 2) Scale-together
    for group in sa_constraint_bundle.get("scale_groups", []) or []:
        if len(group) < 2:
            continue
        ref = group[0]
        if ref not in vals:
            continue
        ref_value = float(vals[ref])
        for p in group[1:]:
            if p in vals:
                vals[p] = ref_value

    # 3) Symmetry
    for c in sa_constraint_bundle.get("symmetry_constraints", []) or []:
        p1, p2 = c["param1"], c["param2"]
        if p1 in vals and p2 in vals:
            avg = 0.5 * (float(vals[p1]) + float(vals[p2]))
            vals[p1] = avg
            vals[p2] = avg

    # 4) Temporal (sum < limit)
    for c in sa_constraint_bundle.get("temporal_constraints", []) or []:
        comps = c["components"]
        limit = c["limit"]
        total = 0.0
        valid = True
        for p in comps:
            if p in vals:
                total += float(vals[p])
            elif p in nominal_lookup:
                total += float(nominal_lookup[p])
            else:
                valid = False
                break
        if not valid:
            continue
        if limit in vals:
            limit_value = float(vals[limit])
        elif limit in nominal_lookup:
            limit_value = float(nominal_lookup[limit])
        else:
            continue
        if total >= limit_value and total > NUMERIC_EPS:
            scale_factor = (limit_value * _SA_MARGIN_FACTOR) / total
            for p in comps:
                if p in vals:
                    vals[p] = float(vals[p]) * scale_factor

    # 5) Hierarchy
    for c in sa_constraint_bundle.get("hierarchy_constraints", []) or []:
        left, right, op = c["left"], c["right"], c["operator"]
        if left not in vals or right not in vals:
            continue
        left_val = float(vals[left])
        right_val = float(vals[right])
        if op == "<" and left_val >= right_val:
            vals[left] = right_val * _SA_MARGIN_FACTOR
            vals[right] = left_val * _SA_MARGIN_INVERSE
        elif op == ">" and left_val <= right_val:
            vals[left] = right_val * _SA_MARGIN_INVERSE
            vals[right] = left_val * _SA_MARGIN_FACTOR

    # 6) Sum equality
    for c in sa_constraint_bundle.get("sum_equality_constraints", []) or []:
        target, parts = c["target"], c["parts"]
        if target not in vals or any(p not in vals for p in parts):
            continue
        vals[target] = float(sum(float(vals[p]) for p in parts))

    # 7) Approximation
    for c in sa_constraint_bundle.get("approximation_constraints", []) or []:
        p1, p2 = c["param1"], c["param2"]
        if p1 in vals and p2 in vals:
            avg = 0.5 * (float(vals[p1]) + float(vals[p2]))
            vals[p1] = avg
            vals[p2] = avg

    meta = {
        "rc_coupled_params": rc_coupled_params,
        "counts": {
            "rc": len(rc_map),
            "scale_together": len(sa_constraint_bundle.get("scale_groups", []) or []),
            "symmetry": len(sa_constraint_bundle.get("symmetry_constraints", []) or []),
            "temporal": len(sa_constraint_bundle.get("temporal_constraints", []) or []),
            "hierarchy": len(sa_constraint_bundle.get("hierarchy_constraints", []) or []),
            "sum_equality": len(sa_constraint_bundle.get("sum_equality_constraints", []) or []),
            "approximation": len(sa_constraint_bundle.get("approximation_constraints", []) or []),
        },
    }
    return vals, meta

# --- Merged from optimize_with_cco_constraint.py ---

def get_last_complete_cycle(t: np.ndarray, T: float) -> np.ndarray:
    """
    Return a boolean mask for the last complete cardiac cycle.
    """
    if T <= 0 or t.size < 2:
        return np.zeros(t.size, dtype=bool)
    t_end = t[-1]
    t_start = t_end - T
    if t_start < t[0]:
        return np.zeros(t.size, dtype=bool)
    return (t >= t_start) & (t <= t_end)

def compute_SV_pair(qo: np.ndarray, t: np.ndarray, cycle_mask: np.ndarray) -> Tuple[float, float]:
    """
    Compute both net and gross forward stroke volumes (mL) by integrating flow over the cycle.
    """
    if cycle_mask.sum() < 4:
        return np.nan, np.nan
    q_cycle = qo[cycle_mask]
    t_cycle = t[cycle_mask]

    # Net stroke volume: integrate the full cycle (accounts for retrograde flow)
    sv_net = float(_trapz(q_cycle, t_cycle))

    # Gross forward stroke volume: clamp negative values to zero but keep the
    # original time grid to avoid creating artificially large trapezoids.
    q_positive = np.maximum(q_cycle, 0.0)
    sv_gross = float(_trapz(q_positive, t_cycle))

    return sv_net, sv_gross

def compute_SV(qo: np.ndarray, t: np.ndarray, cycle_mask: np.ndarray) -> float:
    """
    Compute stroke volume (mL) by integrating flow over the ejection phase.
    """
    return compute_SV_pair(qo, t, cycle_mask)[0]

def compute_CO(sv_ml: float, T_cardiac: float) -> float:
    """
    Compute cardiac output (mL/min) from stroke volume and cardiac period.
    """
    if np.isnan(sv_ml) or T_cardiac <= 0:
        return np.nan
    return sv_ml / T_cardiac * 60.0

def extract_cco_from_model(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
) -> Tuple[float, float, float]:
    """
    Compute simulated CCO from the last cardiac cycle using proper cycle-mask based integration.

    CCO_sim = CO_LV + CO_RV  [mL/min]

    where CO is computed from semilunar valve (AoV and PV) flows:
    - CO_LV = SV_LV / T × 60 from aortic valve flow (Bif_LVin_AA1out_Coronary_2out.Qo1)
    - CO_RV = SV_RV / T × 60 from pulmonary valve flow (Bif_PAin_LUNG1out_DA2out.Qo1)
    - SV = integral of positive (ejection) flow over one cardiac cycle

    Parameters
    ----------
    model :
        ModelSolver (post-simulation).
    t_arr : np.ndarray
        Time array.
    T_cardiac : float
        Cardiac cycle period (s).

    Returns
    -------
    cco_sim : float
        Combined Cardiac Output in mL/min.
    co_lv : float
        LV Cardiac Output in mL/min.
    co_rv : float
        RV Cardiac Output in mL/min.
    """
    bundle = extract_stroke_volumes_from_model(model, t_arr, T_cardiac)
    return bundle["cco"], bundle["co_lv"], bundle["co_rv"]

def compute_cco_penalty(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
    cco_target: float,
) -> Tuple[float, float, float, float]:
    """
    Penalise deviation of simulated CCO from the baseline-derived target.

    J_CO = ((CCO_sim − CCO_target) / CCO_target)²

    Parameters
    ----------
    model :
        ModelSolver (post-simulation).
    t_arr : np.ndarray
        Time array.
    T_cardiac : float
        Cardiac cycle period (s).
    cco_target : float
        Target CCO in mL/min (baseline-derived).

    Returns
    -------
    penalty : float
        Unweighted penalty ≥ 0.
    cco_sim : float
        Simulated CCO (mL/min).
    co_lv : float
        Simulated LV cardiac output (mL/min).
    co_rv : float
        Simulated RV cardiac output (mL/min).
    """
    cco_sim, co_lv, co_rv = extract_cco_from_model(model, t_arr, T_cardiac)

    if np.isnan(cco_sim) or cco_target <= NUMERIC_EPS:
        return 0.0, cco_sim, co_lv, co_rv

    rel_err = (cco_sim - cco_target) / cco_target
    return rel_err ** 2, cco_sim, co_lv, co_rv

# --- Stroke volume / semilunar valve outflow ---

SV_PENALTY_INVALID = 1000.0


def _get_semilunar_valve_flows(
    model,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extract AoV (LV) and PV (RV) outflow rate arrays from the solved model.

    LV: ``Bif_LVin_AA1out_Coronary_2out.Qo1``
    RV: ``RV.Qo`` if present, else ``Bif_PAin_LUNG1out_DA2out.Qo1``
    """
    aov_q: Optional[np.ndarray] = None
    pv_q: Optional[np.ndarray] = None
    try:
        aov_q = np.asarray(model.getVariable(_LV_AoV_COMP, "Qo1"), dtype=np.float64)
    except Exception:
        pass
    try:
        pv_q = np.asarray(model.getVariable("RV", "Qo"), dtype=np.float64)
    except Exception:
        pass
    if pv_q is None:
        try:
            pv_q = np.asarray(model.getVariable(_RV_PV_COMP, "Qo1"), dtype=np.float64)
        except Exception:
            pass
    return aov_q, pv_q


def extract_stroke_volumes_from_model(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
) -> Dict[str, float]:
    """
    Integrate semilunar valve flows over the last complete cardiac cycle.

    Stroke volumes are reported in mL. Forward (ejection) SV clamps negative
    flow to zero before integration so artificial valve backflow during
    optimization does not reduce SV.

    Returns
    -------
    dict
        ``sv_lv``, ``sv_rv`` — forward (gross) stroke volumes (mL)
        ``sv_lv_net``, ``sv_rv_net`` — net integrals including backflow (mL)
        ``co_lv``, ``co_rv``, ``cco`` — cardiac outputs (mL/min) from net SV
        ``cco_forward`` — (sv_lv + sv_rv) * HR (mL/min) from forward SV
        ``hr_bpm`` — 60 / T
        ``sv_rv_dominance_fraction`` — sv_rv / (sv_lv + sv_rv) using forward SV
    """
    nan_out = {
        "sv_lv": float("nan"),
        "sv_rv": float("nan"),
        "sv_lv_net": float("nan"),
        "sv_rv_net": float("nan"),
        "co_lv": float("nan"),
        "co_rv": float("nan"),
        "cco": float("nan"),
        "cco_forward": float("nan"),
        "hr_bpm": float("nan"),
        "sv_rv_dominance_fraction": float("nan"),
    }
    if T_cardiac <= NUMERIC_EPS or t_arr.size < 4:
        return nan_out

    cycle_mask = get_last_complete_cycle(t_arr, T_cardiac)
    if cycle_mask.sum() < 4:
        return nan_out

    aov_q, pv_q = _get_semilunar_valve_flows(model)
    hr_bpm = 60.0 / T_cardiac

    sv_lv = sv_rv = sv_lv_net = sv_rv_net = float("nan")
    if aov_q is not None and aov_q.size > 0:
        sv_lv_net, sv_lv = compute_SV_pair(aov_q, t_arr, cycle_mask)
    if pv_q is not None and pv_q.size > 0:
        sv_rv_net, sv_rv = compute_SV_pair(pv_q, t_arr, cycle_mask)

    co_lv = compute_CO(sv_lv_net, T_cardiac)
    co_rv = compute_CO(sv_rv_net, T_cardiac)
    cco = float("nan")
    if np.isfinite(co_lv) and np.isfinite(co_rv):
        cco = co_lv + co_rv
    elif np.isfinite(co_lv):
        cco = co_lv
    elif np.isfinite(co_rv):
        cco = co_rv

    cco_forward = float("nan")
    sv_total_forward = float("nan")
    if np.isfinite(sv_lv) and np.isfinite(sv_rv):
        sv_total_forward = sv_lv + sv_rv
        if sv_total_forward > NUMERIC_EPS:
            cco_forward = sv_total_forward * hr_bpm

    sv_rv_dominance_fraction = float("nan")
    if np.isfinite(sv_total_forward) and sv_total_forward > NUMERIC_EPS and np.isfinite(sv_rv):
        sv_rv_dominance_fraction = sv_rv / sv_total_forward

    return {
        "sv_lv": float(sv_lv),
        "sv_rv": float(sv_rv),
        "sv_lv_net": float(sv_lv_net),
        "sv_rv_net": float(sv_rv_net),
        "co_lv": float(co_lv),
        "co_rv": float(co_rv),
        "cco": float(cco),
        "cco_forward": float(cco_forward),
        "hr_bpm": float(hr_bpm),
        "sv_rv_dominance_fraction": float(sv_rv_dominance_fraction),
    }


def _relative_sv_squared_penalty(sv_sim: float, sv_target: float) -> float:
    if not np.isfinite(sv_sim) or not np.isfinite(sv_target) or sv_target <= NUMERIC_EPS:
        return float("nan")
    if sv_sim < 0.0:
        return SV_PENALTY_INVALID
    rel = (sv_sim - sv_target) / sv_target
    return rel * rel


def compute_stroke_volume_penalty(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
    sv_lv_target: float,
    sv_rv_target: float,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Normalized MSE penalty for LV and RV stroke volumes (forward integration).

    J_SV = ((SV_LV,sim - SV_LV,target) / SV_LV,target)²
         + ((SV_RV,sim - SV_RV,target) / SV_RV,target)²

    Returns
    -------
    penalty : float
        Unweighted sum of LV and RV relative squared errors (apply λ_SV in caller).
    sv_lv_sim, sv_rv_sim : float
        Forward stroke volumes (mL).
    sv_lv_penalty, sv_rv_penalty : float
        Per-ventricle terms.
    sv_rv_dominance_fraction : float
        SV_RV / (SV_LV + SV_RV).
    cco_sim_forward : float
        (SV_LV + SV_RV) * HR in mL/min.
    """
    bundle = extract_stroke_volumes_from_model(model, t_arr, T_cardiac)
    sv_lv_sim = bundle["sv_lv"]
    sv_rv_sim = bundle["sv_rv"]
    sv_lv_pen = _relative_sv_squared_penalty(sv_lv_sim, sv_lv_target)
    sv_rv_pen = _relative_sv_squared_penalty(sv_rv_sim, sv_rv_target)

    if not np.isfinite(sv_lv_pen) or not np.isfinite(sv_rv_pen):
        return (
            SV_PENALTY_INVALID * 2.0,
            sv_lv_sim,
            sv_rv_sim,
            float("nan"),
            float("nan"),
            bundle["sv_rv_dominance_fraction"],
            bundle["cco_forward"],
        )

    penalty = float(sv_lv_pen + sv_rv_pen)
    return (
        penalty,
        sv_lv_sim,
        sv_rv_sim,
        float(sv_lv_pen),
        float(sv_rv_pen),
        float(bundle["sv_rv_dominance_fraction"]),
        float(bundle["cco_forward"]),
    )


# --- Merged from optimize_with_coronary_constraint.py ---

def extract_coronary_fraction_from_model(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
) -> Tuple[float, float, float, float]:
    """
    Compute the coronary flow fraction of CCO over the last cardiac cycle.

    Coronary flow is taken as cycle-mean (mL/s). LV/RV outflows are computed
    with the same extraction path used in optimize_with_cco_constraint.py and
    SA/model_interface.py:

    - SV = integral of positive semilunar flow over the last complete cycle
    - CO = SV / T * 60  [mL/min]
    - Effective mean outflow = CO / 60  [mL/s]

    Strategy
    --------
    1.  Primary coronary flow  : ``Coronary_R.Qo``
    2.  Cross-check fallback    : ``Bif_LVin_AA1out_Coronary_2out.Qo2``
    3.  LV outflow              : ``Bif_LVin_AA1out_Coronary_2out.Qo1``
    4.  RV outflow              : ``Bif_PAin_LUNG1out_DA2out.Qo1``

    Parameters
    ----------
    model :
        ModelSolver (post-simulation).
    t_arr : np.ndarray
        Time array.
    T_cardiac : float
        Cardiac cycle period (s).

    Returns
    -------
    fraction : float
        Q_cor_mean / (Q_LVO_mean + Q_RVO_mean).  NaN if extraction fails.
    q_cor_mean_ml_s : float
        Mean coronary flow in mL/s.
    q_lvo_mean_ml_s : float
        LV effective mean outflow (SV/T), in mL/s.
    q_rvo_mean_ml_s : float
        RV effective mean outflow (SV/T), in mL/s.
    """
    cycle_mask = get_last_complete_cycle(t_arr, T_cardiac)
    if cycle_mask.sum() < 4:
        logger.debug('Coronary extraction: insufficient points in last cycle.')
        return float('nan'), float('nan'), float('nan'), float('nan')

    nan4 = (float('nan'),) * 4

    # --- Coronary flow ---
    q_cor: Optional[np.ndarray] = None
    try:
        raw = np.asarray(model.getVariable(_CORONARY_COMP, 'Qo'))
        if raw.size == t_arr.size:
            q_cor = raw
    except Exception as exc:
        logger.debug(f'Primary coronary signal unavailable ({exc}); trying bifurcation fallback.')

    if q_cor is None:
        try:
            raw = np.asarray(model.getVariable(_CORONARY_BIF, 'Qo2'))
            if raw.size == t_arr.size:
                q_cor = raw
                logger.debug('Using bifurcation Qo2 as coronary flow signal.')
        except Exception as exc:
            logger.debug(f'Coronary bifurcation fallback also unavailable: {exc}')

    if q_cor is None:
        logger.debug('Could not extract coronary flow from model.')
        return nan4

    # --- LV and RV outflows ---
    try:
        q_lvo = np.asarray(model.getVariable(_LV_AoV_COMP, 'Qo1'))
        q_rvo = np.asarray(model.getVariable(_RV_PV_COMP,  'Qo1'))
    except Exception as exc:
        logger.debug(f'Could not extract semilunar valve flows: {exc}')
        return nan4

    if q_lvo.size != t_arr.size or q_rvo.size != t_arr.size:
        logger.debug('Semilunar valve flow array size mismatch.')
        return nan4

    # Coronary mean flow over the last complete cardiac cycle
    q_cor_mean = float(np.mean(q_cor[cycle_mask]))

    # LV/RV effective cycle means via the CCO path (positive-flow SV integration)
    sv_lv = compute_SV(q_lvo, t_arr, cycle_mask)
    sv_rv = compute_SV(q_rvo, t_arr, cycle_mask)
    co_lv = compute_CO(sv_lv, T_cardiac)
    co_rv = compute_CO(sv_rv, T_cardiac)
    if np.isnan(co_lv) or np.isnan(co_rv):
        logger.debug('Could not compute LV/RV CO from SV integration.')
        return nan4

    q_lvo_mean = co_lv / 60.0
    q_rvo_mean = co_rv / 60.0

    total_mean = q_lvo_mean + q_rvo_mean
    if total_mean <= NUMERIC_EPS:
        logger.debug('Total outflow (LVO + RVO) too small; cannot compute coronary fraction.')
        return nan4

    fraction = q_cor_mean / total_mean
    return fraction, q_cor_mean, q_lvo_mean, q_rvo_mean

def compute_coronary_penalty(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
    target_fraction: float = CORONARY_FRACTION_TARGET,
) -> Tuple[float, float, float, float, float]:
    """
    Penalise deviation of the coronary flow fraction from the target.

    J_cor = (fraction_cor − target_fraction)²

    Parameters
    ----------
    model :
        ModelSolver (post-simulation).
    t_arr : np.ndarray
        Time array.
    T_cardiac : float
        Cardiac cycle period (s).
    target_fraction : float
        Target coronary fraction (default: 0.03).

    Returns
    -------
    penalty : float
        Unweighted penalty ≥ 0.
    fraction_sim : float
        Simulated coronary fraction.
    q_cor_mean : float
        Mean coronary flow (mL/s).
    q_lvo_mean : float
        Mean LV outflow (mL/s).
    q_rvo_mean : float
        Mean RV outflow (mL/s).
    """
    fraction_sim, q_cor, q_lvo, q_rvo = extract_coronary_fraction_from_model(
        model, t_arr, T_cardiac
    )

    if np.isnan(fraction_sim):
        return 0.0, float('nan'), float('nan'), float('nan'), float('nan')

    penalty = (fraction_sim - target_fraction) ** 2
    return penalty, fraction_sim, q_cor, q_lvo, q_rvo

# --- Ventricular pressure physiology (peak ~35 mmHg, baseline waveform tracking) ---

VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG = 35.0
# Minimum (mmHg)^2 added to baseline peak-to-peak^2 so flat baselines cannot blow up J_wave.
VENTRICULAR_PRESSURE_WAVEFORM_SCALE_EPS_MMHG2 = 1.0
_VENTRICLE_PRESSURE_COMPONENTS = ("LV", "RV")


def _extract_pressure_cycle(
    model,
    component: str,
    t_arr: np.ndarray,
    cycle_mask: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Return (t_cycle, P_cycle) for one chamber over the masked cardiac cycle.
    """
    try:
        p_raw = np.asarray(model.getVariable(component, "Pi"), dtype=np.float64)
    except Exception as exc:
        logger.debug("Could not read %s.Pi: %s", component, exc)
        return None

    n = min(p_raw.size, t_arr.size)
    if n < 4:
        return None

    p_n = p_raw[:n]
    t_n = t_arr[:n]
    mask_n = cycle_mask[:n]
    if np.sum(mask_n) < 4:
        return None

    t_cycle = t_n[mask_n]
    p_cycle = p_n[mask_n]
    if not (np.all(np.isfinite(t_cycle)) and np.all(np.isfinite(p_cycle))):
        return None
    return t_cycle, p_cycle


def extract_ventricular_pressure_baseline(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
) -> Dict[str, np.ndarray]:
    """
    Capture baseline LV/RV intracavitary pressure (Pi) over the last complete cycle.

    Returns
    -------
    dict with keys ``t_cycle``, ``lv_pi``, ``rv_pi`` (empty arrays if extraction fails).
    """
    empty: Dict[str, np.ndarray] = {
        "t_cycle": np.array([], dtype=np.float64),
        "lv_pi": np.array([], dtype=np.float64),
        "rv_pi": np.array([], dtype=np.float64),
    }
    cycle_mask = get_last_complete_cycle(t_arr, T_cardiac)
    if cycle_mask.sum() < 4:
        logger.debug("Ventricular pressure baseline: insufficient points in last cycle.")
        return empty

    t_ref: Optional[np.ndarray] = None
    out = dict(empty)
    for comp, key in (("LV", "lv_pi"), ("RV", "rv_pi")):
        extracted = _extract_pressure_cycle(model, comp, t_arr, cycle_mask)
        if extracted is None:
            logger.debug("Ventricular pressure baseline: missing %s.Pi.", comp)
            return empty
        t_cycle, p_cycle = extracted
        if t_ref is None:
            t_ref = t_cycle
            out["t_cycle"] = t_cycle
        elif t_cycle.size != t_ref.size or not np.allclose(t_cycle, t_ref, rtol=0, atol=1e-9):
            logger.debug(
                "Ventricular pressure baseline: %s time grid mismatch with LV reference.",
                comp,
            )
            return empty
        out[key] = p_cycle

    return out


def _waveform_deviation_penalty(
    p_sim: np.ndarray,
    p_baseline: np.ndarray,
    t_cycle: np.ndarray,
    T_cardiac: float,
) -> float:
    """
    Mean-squared deviation of simulated pressure from baseline, normalized by
    baseline peak-to-peak squared (dimensionless, >= 0).
    """
    if p_sim.size < 4 or p_baseline.size < 4 or t_cycle.size < 4:
        return float("nan")

    n = min(p_sim.size, p_baseline.size, t_cycle.size)
    p_sim_n = p_sim[:n]
    p_base_n = p_baseline[:n]
    t_n = t_cycle[:n]

    mse = float(_trapz((p_sim_n - p_base_n) ** 2, t_n))
    if not np.isfinite(mse):
        return float("nan")

    if T_cardiac > NUMERIC_EPS:
        mse /= T_cardiac

    ptp = float(np.max(p_base_n) - np.min(p_base_n))
    scale = ptp * ptp + VENTRICULAR_PRESSURE_WAVEFORM_SCALE_EPS_MMHG2
    if scale <= NUMERIC_EPS:
        return float("nan")
    return mse / scale


def _peak_pressure_penalty(p_max: float, target_mmhg: float) -> float:
    if not np.isfinite(p_max) or target_mmhg <= NUMERIC_EPS:
        return float("nan")
    rel_err = (p_max - target_mmhg) / target_mmhg
    return rel_err ** 2


def compute_ventricular_pressure_penalty(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
    baseline_lv_pi: np.ndarray,
    baseline_rv_pi: np.ndarray,
    baseline_t_cycle: np.ndarray,
    peak_target_mmhg: float = VENTRICULAR_PEAK_PRESSURE_TARGET_MMHG,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Soft constraint keeping fetal ventricular pressures physiologic.

    Combines:
    1. Peak systolic pressure near ``peak_target_mmhg`` (default 35 mmHg) for LV and RV.
    2. Last-cycle pressure waveform tracking vs baseline (LV and RV Pi).

    Parameters
    ----------
    model :
        ModelSolver (post-simulation).
    t_arr : np.ndarray
        Time array (s).
    T_cardiac : float
        Cardiac period (s).
    baseline_lv_pi, baseline_rv_pi, baseline_t_cycle : np.ndarray
        Baseline intracavitary pressure traces from ``extract_ventricular_pressure_baseline``.

    Returns
    -------
    penalty : float
        Unweighted total (peak + baseline) >= 0.
    peak_penalty : float
        Sum of normalized squared peak-pressure errors for LV and RV.
    baseline_penalty : float
        Sum of normalized waveform MSE terms for LV and RV.
    lv_p_max, rv_p_max : float
        Simulated peak pressures (mmHg) over the last cycle.
    lv_wave_penalty, rv_wave_penalty : float
        Per-chamber waveform deviation penalties.
    """
    nan6 = (0.0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    if baseline_t_cycle.size < 4 or baseline_lv_pi.size < 4 or baseline_rv_pi.size < 4:
        return nan6

    cycle_mask = get_last_complete_cycle(t_arr, T_cardiac)
    if cycle_mask.sum() < 4:
        return nan6

    peak_terms: List[float] = []
    wave_terms: List[float] = []
    lv_max = float("nan")
    rv_max = float("nan")
    lv_wave = float("nan")
    rv_wave = float("nan")

    baseline_by_comp = {
        "LV": (baseline_lv_pi, "lv"),
        "RV": (baseline_rv_pi, "rv"),
    }

    for comp in _VENTRICLE_PRESSURE_COMPONENTS:
        extracted = _extract_pressure_cycle(model, comp, t_arr, cycle_mask)
        if extracted is None:
            return nan6
        t_cycle, p_cycle = extracted
        p_base, prefix = baseline_by_comp[comp]

        if t_cycle.size != baseline_t_cycle.size or not np.allclose(
            t_cycle, baseline_t_cycle, rtol=0, atol=1e-9
        ):
            logger.debug(
                "Ventricular pressure penalty: %s cycle time grid differs from baseline.",
                comp,
            )
            return nan6

        p_max = float(np.max(p_cycle))
        peak_term = _peak_pressure_penalty(p_max, peak_target_mmhg)
        wave_term = _waveform_deviation_penalty(p_cycle, p_base, t_cycle, T_cardiac)

        if not np.isfinite(peak_term) or not np.isfinite(wave_term):
            return nan6

        peak_terms.append(peak_term)
        wave_terms.append(wave_term)
        if prefix == "lv":
            lv_max = p_max
            lv_wave = wave_term
        else:
            rv_max = p_max
            rv_wave = wave_term

    peak_penalty = float(sum(peak_terms))
    baseline_penalty = float(sum(wave_terms))
    penalty = peak_penalty + baseline_penalty
    return penalty, peak_penalty, baseline_penalty, lv_max, rv_max, lv_wave, rv_wave


# --- Cardiac timing (ICT / ET / IRT / MPI) ---

# Active objective: independent physical phase durations (seconds).
CARDIAC_TIMING_ACTIVE_KEYS = frozenset({"ICT_LV", "ET_LV", "IRT_LV"})
# Report-only: MPI is algebraically derived from ICT, ET, IRT — no extra DOF.
CARDIAC_TIMING_REPORT_KEYS = frozenset({"MPI_LV"})
CARDIAC_TIMING_PENALTY_INVALID = 1000.0


def compute_cardiac_timing_penalty(
    model,
    t_arr: np.ndarray,
    T_cardiac: float,
    active_targets: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """
    Penalize deviation of simulated LV cardiac intervals from *active_targets*.

    Only keys in ``CARDIAC_TIMING_ACTIVE_KEYS`` (ICT_LV, ET_LV, IRT_LV) with
    finite positive targets contribute.  Mean squared relative error is averaged
    over active terms.  MPI_LV is simulated and reported but never penalized.

    Returns
    -------
    penalty : float
        Unweighted mean relative squared error (multiply by lambda in caller).
    simulated : dict
        ICT_LV, ET_LV, IRT_LV, MPI_LV and extraction metadata.
    report : dict
        Report-only comparisons including MPI consistency residual.
    """
    from metrics import compute_cardiac_time_intervals_from_model

    empty_sim: Dict[str, float] = {
        k: float("nan") for k in ("ICT_LV", "ET_LV", "IRT_LV", "MPI_LV")
    }
    empty_report: Dict[str, float] = {
        "mpi_consistency_residual": float("nan"),
    }

    if not active_targets:
        return 0.0, empty_sim, empty_report

    cycle_mask = get_last_complete_cycle(t_arr, T_cardiac)
    if cycle_mask.sum() < 4:
        return CARDIAC_TIMING_PENALTY_INVALID, empty_sim, empty_report

    timing = compute_cardiac_time_intervals_from_model(
        model, t_arr, cycle_mask, "LA", "LV",
    )

    simulated = {
        "ICT_LV": float(timing.get("ICT", float("nan"))),
        "ET_LV": float(timing.get("ET", float("nan"))),
        "IRT_LV": float(timing.get("IRT", float("nan"))),
        "MPI_LV": float(timing.get("MPI", float("nan"))),
        "cardiac_timing_method_LV": timing.get("method"),
    }

    if not timing.get("valid"):
        return CARDIAC_TIMING_PENALTY_INVALID, simulated, empty_report

    w = weights or {}
    terms: List[float] = []
    for key in CARDIAC_TIMING_ACTIVE_KEYS:
        target = active_targets.get(key)
        if target is None or not np.isfinite(float(target)) or float(target) <= NUMERIC_EPS:
            continue
        sim_key = key
        sim_val = simulated.get(sim_key, float("nan"))
        if not np.isfinite(sim_val):
            return CARDIAC_TIMING_PENALTY_INVALID, simulated, empty_report
        rel = (float(sim_val) - float(target)) / float(target)
        terms.append(float(w.get(key, 1.0)) * rel * rel)

    if not terms:
        return 0.0, simulated, empty_report

    penalty = float(sum(terms) / len(terms))

    ict = simulated["ICT_LV"]
    irt = simulated["IRT_LV"]
    et = simulated["ET_LV"]
    mpi_sim = simulated["MPI_LV"]
    mpi_derived = (ict + irt) / et if et > NUMERIC_EPS else float("nan")
    report: Dict[str, float] = {
        "mpi_consistency_residual": float(mpi_sim - mpi_derived)
        if np.isfinite(mpi_sim) and np.isfinite(mpi_derived)
        else float("nan"),
        "MPI_LV_derived": float(mpi_derived),
    }
    for rkey in CARDIAC_TIMING_REPORT_KEYS:
        if rkey in simulated:
            report[f"{rkey}_sim"] = simulated[rkey]

    return penalty, simulated, report


# ---------------------------------------------------------------------------
# Ablation study: penalty exclusion registry
# ---------------------------------------------------------------------------

PENALTY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "penalty_cco": {
        "eval_field": "cco_penalty",
        "lambda_key": "lambda_cco",
        "use_key": "use_cco_constraint",
    },
    "penalty_cor": {
        "eval_field": "cor_penalty",
        "lambda_key": "lambda_cor",
        "use_key": "use_coronary_constraint",
    },
    "penalty_dom": {
        "eval_field": "dominance_penalty",
        "lambda_key": "lambda_dom",
        "use_key": "use_dominance_constraint",
    },
    "penalty_pressure": {
        "eval_field": "pressure_penalty",
        "lambda_key": "lambda_pressure",
        "use_key": "use_pressure_constraint",
        "aliases": ("penalty_fo_flow",),
    },
    "penalty_sv": {
        "eval_field": "sv_penalty",
        "lambda_key": "lambda_sv",
        "use_key": "use_sv_constraint",
    },
    "penalty_vent_p": {
        "eval_field": "ventricular_pressure_penalty",
        "lambda_key": "lambda_ventricular_pressure",
        "use_key": "use_ventricular_pressure_constraint",
    },
    "penalty_sarc": {
        "eval_field": "sarc_penalty",
        "lambda_key": "lambda_sarc",
        "use_key": "use_sarc_reg",
    },
    "penalty_reg": {
        "eval_field": "reg_penalty",
        "lambda_key": "lambda_reg",
        "use_key": "use_param_reg",
    },
    "penalty_brain": {
        "eval_field": "brain_penalty",
        "lambda_key": "lambda_brain",
        "use_key": "use_brain_symmetry",
    },
    "penalty_ga": {
        "eval_field": "ga_param_penalty",
        "lambda_key": "lambda_ga",
        "use_key": "use_ga_param_reg",
    },
    "penalty_cardiac": {
        "eval_field": "cardiac_timing_penalty",
        "lambda_key": "lambda_cardiac_timing",
        "use_key": None,
    },
}

_PENALTY_ALIAS_MAP: Dict[str, str] = {}
for _name, _meta in PENALTY_REGISTRY.items():
    for _alias in _meta.get("aliases", ()):
        _PENALTY_ALIAS_MAP[_alias] = _name


def list_ablatable_penalties() -> List[str]:
    return sorted(PENALTY_REGISTRY.keys())


def resolve_penalty_exclusion(name: Optional[str]) -> Dict[str, Any]:
    """Return kwargs overrides for run_optimization() to disable one penalty term.

    ``name`` may be ``None`` or ``'None'`` for no exclusion (empty dict).
    """
    if name is None or str(name).strip().lower() in ("none", ""):
        return {}

    key = str(name).strip()
    if key in _PENALTY_ALIAS_MAP:
        key = _PENALTY_ALIAS_MAP[key]

    if key not in PENALTY_REGISTRY:
        allowed = ", ".join(list_ablatable_penalties())
        hint = ""
        if key == "penalty_fo_flow":
            hint = " Did you mean penalty_pressure (inter-atrial / foramen ovale ordering)?"
        raise ValueError(
            f"Unknown --exclude_penalty '{name}'. Valid values: {allowed}, None.{hint}"
        )

    meta = PENALTY_REGISTRY[key]
    overrides: Dict[str, Any] = {meta["lambda_key"]: 0.0}
    use_key = meta.get("use_key")
    if use_key:
        overrides[use_key] = False
    overrides["excluded_penalty"] = key
    return overrides
