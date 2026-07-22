"""
model_interface.py
==================
Interface between SA framework and libcellmlSolver model.

Handles:
- Model initialization
- Getting nominal parameter values
- Setting parameter values
- Running simulations
- Extracting outputs (PI, flow rates, cardiac/Doppler metrics, etc.)

Author: Biomedical Engineering Team
Date: 2026-01-26
"""

import sys
import os
import numpy as np
import logging
import traceback
from typing import Dict, List, Tuple, Optional, Callable
from pathlib import Path

# Import centralized configuration
try:
    from config import CONFIG
    USE_CONFIG = True
except ImportError:
    USE_CONFIG = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NumPy compatibility: np.trapz was renamed to np.trapezoid in NumPy 2.0
# ---------------------------------------------------------------------------
_trapz = getattr(np, 'trapezoid', None) or np.trapz

# ---------------------------------------------------------------------------
# Signal utility functions
# ---------------------------------------------------------------------------

def get_last_complete_cycle(
    t: np.ndarray, T: float
) -> np.ndarray:
    """
    Return a boolean mask for the last complete cardiac cycle.

    Parameters
    ----------
    t : np.ndarray
        Time array (seconds).
    T : float
        Cardiac cycle period (seconds).

    Returns
    -------
    np.ndarray
        Boolean mask of same length as *t*.  All False if fewer than one
        complete cycle exists.
    """
    if T <= 0 or t.size < 2:
        return np.zeros(t.size, dtype=bool)
    t_end = t[-1]
    t_start = t_end - T
    if t_start < t[0]:
        return np.zeros(t.size, dtype=bool)
    return (t >= t_start) & (t <= t_end)


def find_peaks_simple(
    signal: np.ndarray,
    min_prominence: float = None,
    min_distance: int = None,
) -> np.ndarray:
    """
    Find local maxima indices using scipy.signal.find_peaks when available,
    falling back to a robust pure-NumPy implementation.

    The fallback matches scipy's behaviour: when two peaks are within
    *min_distance* of each other, the **more prominent** one is kept (not
    simply the first one encountered).

    Parameters
    ----------
    signal : np.ndarray
        1-D signal.
    min_prominence : float, optional
        Minimum peak prominence.  Defaults to 5% of peak-to-peak amplitude.
    min_distance : int, optional
        Minimum number of samples between accepted peaks.  Defaults to 1.

    Returns
    -------
    np.ndarray
        Array of peak indices sorted by position (may be empty).
    """
    if signal.size < 3:
        return np.array([], dtype=int)

    ptp = float(np.ptp(signal))
    if min_prominence is None:
        min_prominence = max(ptp * 0.05, 1e-12)
    if min_distance is None:
        min_distance = 1

    try:
        from scipy.signal import find_peaks as _find_peaks
        peaks, _ = _find_peaks(signal, prominence=min_prominence, distance=min_distance)
        return peaks
    except ImportError:
        pass

    # ------------------------------------------------------------------
    # Pure-NumPy fallback
    # ------------------------------------------------------------------

    # Step 1: All strict local maxima (vectorised)
    candidates = (
        np.where((signal[1:-1] > signal[:-2]) & (signal[1:-1] > signal[2:]))[0] + 1
    )
    if candidates.size == 0:
        return np.array([], dtype=int)

    # Step 2: Compute prominence for each candidate.
    # Prominence = peak_height − max(left_base, right_base), where each base
    # is the minimum value on the path outward until a *taller* sample is met
    # (matching the standard definition used by scipy.signal.peak_prominences).
    prominences = np.empty(candidates.size)
    for k, idx in enumerate(candidates):
        h = float(signal[idx])

        # Left scan: track running minimum until we hit a sample >= h
        left_min = h
        for j in range(idx - 1, -1, -1):
            v = float(signal[j])
            if v < left_min:
                left_min = v
            if v >= h:
                break

        # Right scan: track running minimum until we hit a sample >= h
        right_min = h
        for j in range(idx + 1, signal.size):
            v = float(signal[j])
            if v < right_min:
                right_min = v
            if v >= h:
                break

        prominences[k] = h - max(left_min, right_min)

    # Step 3: Filter by minimum prominence
    prom_mask = prominences >= min_prominence
    candidates = candidates[prom_mask]
    prominences = prominences[prom_mask]

    if candidates.size == 0 or min_distance <= 1:
        return candidates

    # Step 4: Enforce minimum distance — greedy selection by descending
    # prominence so that the MORE PROMINENT peak wins when two candidates
    # are closer than min_distance (matching scipy behaviour).
    order = np.argsort(-prominences, kind='stable')
    accepted = np.zeros(candidates.size, dtype=bool)
    for i in order:
        pos = candidates[i]
        if not np.any(np.abs(candidates[accepted] - pos) < min_distance):
            accepted[i] = True

    return np.sort(candidates[accepted])


# ---------------------------------------------------------------------------
# Metric extraction functions
# ---------------------------------------------------------------------------

def compute_SV(
    qo: np.ndarray,
    t: np.ndarray,
    cycle_mask: np.ndarray,
) -> float:
    """
    Compute stroke volume (mL) by integrating flow over the ejection phase.

    The ejection phase is defined as the portion of the cycle where flow
    is positive (semilunar valve open).  The result is the integral of
    Q(t) dt over that window, which equals stroke volume when Q is in mL/s.

    Parameters
    ----------
    qo : np.ndarray
        Flow signal (mL/s).
    t : np.ndarray
        Time array (s), same length as *qo*.
    cycle_mask : np.ndarray
        Boolean mask selecting one cardiac cycle.

    Returns
    -------
    float
        SV in mL, or NaN if not computable.
    """
    if cycle_mask.sum() < 4:
        logger.warning("compute_SV: insufficient points in cycle mask")
        return np.nan

    q_cycle = qo[cycle_mask]
    t_cycle = t[cycle_mask]

    ejection = q_cycle > 0
    if ejection.sum() < 2:
        logger.warning("compute_SV: no positive flow found in cycle (ejection not detected)")
        return np.nan

    sv = float(_trapz(q_cycle[ejection], t_cycle[ejection]))
    return sv


def compute_CO(sv_ml: float, T_cardiac: float) -> float:
    """
    Compute cardiac output (mL/min) from stroke volume and cardiac period.

    Parameters
    ----------
    sv_ml : float
        Stroke volume in mL.
    T_cardiac : float
        Cardiac period in seconds.

    Returns
    -------
    float
        CO in mL/min, or NaN if not computable.
    """
    if np.isnan(sv_ml) or T_cardiac <= 0:
        return np.nan
    return sv_ml / T_cardiac * 60.0


def compute_EA(
    signal: np.ndarray,
    t: np.ndarray,
    cycle_mask: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Compute E-peak, A-peak, and E/A ratio from an atrioventricular valve
    flow signal over one cardiac cycle.

    The two largest positive peaks in the diastolic (filling) part of the
    cycle are identified.  The earlier peak is the E-wave (early passive
    filling) and the later peak is the A-wave (atrial contraction).  If
    only one peak is found (E/A fusion, common at high heart rates), all
    three values are returned as NaN and a warning is logged.

    If fewer than 2 peaks are found in the raw cycle window, the signal is
    rotated so that the valve-closed minimum sits at the boundary (rather
    than a peak that may be split across the window edge), and peak
    detection is retried once.

    Parameters
    ----------
    signal : np.ndarray
        AV-valve flow signal (mL/s, positive = forward flow).
    t : np.ndarray
        Time array (s).
    cycle_mask : np.ndarray
        Boolean mask selecting one cardiac cycle.

    Returns
    -------
    Tuple[float, float, float]
        (E_peak, A_peak, E_A_ratio) in mL/s; NaN on failure.
    """
    nan3 = (np.nan, np.nan, np.nan)
    if cycle_mask.sum() < 4:
        logger.warning("compute_EA: insufficient points in cycle mask")
        return nan3

    sig_cycle = signal[cycle_mask]
    t_cycle = t[cycle_mask]

    if np.max(sig_cycle) < 1e-12:
        logger.warning("compute_EA: signal amplitude too small")
        return nan3

    # Use half-cycle length as minimum inter-peak distance to separate E and A
    min_dist = max(1, int(sig_cycle.size * 0.15))

    peaks = find_peaks_simple(sig_cycle, min_distance=min_dist)
    sig_for_peaks = sig_cycle

    if len(peaks) < 2:
        # If a peak is split across the cycle boundary, rotate so the minimum
        # (valve-closed phase) sits at the boundary and retry.
        shift = int(np.argmin(sig_cycle))
        if shift != 0:
            sig_rot = np.roll(sig_cycle, -shift)
            peaks = find_peaks_simple(sig_rot, min_distance=min_dist)
            sig_for_peaks = sig_rot

    if len(peaks) < 2:
        logger.warning(
            "compute_EA: fewer than 2 diastolic peaks detected — "
            "possible E/A wave fusion; returning NaN"
        )
        return nan3

    # Sort by peak height descending, keep top-2
    top2 = sorted(peaks, key=lambda i: sig_for_peaks[i], reverse=True)[:2]
    # Re-sort by time to assign E (earlier) and A (later)
    top2_sorted = sorted(top2)
    E_idx, A_idx = top2_sorted[0], top2_sorted[1]

    E_peak = float(sig_for_peaks[E_idx])
    A_peak = float(sig_for_peaks[A_idx])

    if A_peak < 1e-12:
        logger.warning("compute_EA: A-peak too small, cannot compute E/A ratio")
        return E_peak, A_peak, np.nan

    return E_peak, A_peak, E_peak / A_peak


def compute_DV_metrics(
    signal: np.ndarray,
    t: np.ndarray,
    cycle_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Compute Ductus Venosus (DV) hemodynamic metrics over one cardiac cycle.

    The standard DV waveform has three forward-flow phases per cycle:
      - S peak  : peak systolic velocity/flow
      - D peak  : peak diastolic velocity/flow
      - a trough: atrial contraction trough (may be negative = reversed)

    Venous Pulsatility Index (PIv) is computed as::

        PIv = (S_peak − a_wave) / TAMV

    where TAMV is the time-averaged mean flow over the cycle.

    Parameters
    ----------
    signal : np.ndarray
        DV flow signal (mL/s).
    t : np.ndarray
        Time array (s).
    cycle_mask : np.ndarray
        Boolean mask selecting one cardiac cycle.

    Returns
    -------
    Dict[str, float]
        Keys: DV_S_peak, DV_D_peak, DV_a_wave, DV_PIv, DV_a_wave_reversed.
        NaN for any uncomputable value.
    """
    result = {
        'DV_S_peak': np.nan,
        'DV_D_peak': np.nan,
        'DV_a_wave': np.nan,
        'DV_PIv': np.nan,
        'DV_a_wave_reversed': np.nan,
    }

    if cycle_mask.sum() < 4:
        logger.warning("compute_DV_metrics: insufficient points in cycle mask")
        return result

    sig = signal[cycle_mask]
    t_c = t[cycle_mask]

    if np.ptp(sig) < 1e-12:
        logger.warning("compute_DV_metrics: signal amplitude too small")
        return result

    # Locate systolic (S) and diastolic (D) peaks
    # Use ~20% of cycle as minimum distance between peaks
    min_dist = max(1, int(sig.size * 0.20))
    peaks = find_peaks_simple(sig, min_distance=min_dist)

    if len(peaks) < 2:
        logger.warning("compute_DV_metrics: fewer than 2 peaks detected in DV signal")
        return result

    # S peak = first (earlier) large peak; D peak = second large peak
    # Sort detected peaks by time
    peaks_by_time = np.sort(peaks)
    S_idx = int(peaks_by_time[0])
    D_idx = int(peaks_by_time[1])

    result['DV_S_peak'] = float(sig[S_idx])
    result['DV_D_peak'] = float(sig[D_idx])

    # a-wave: minimum occurring after the D peak (late diastole)
    if D_idx + 1 < sig.size:
        a_region = sig[D_idx:]
        result['DV_a_wave'] = float(np.min(a_region))
    else:
        result['DV_a_wave'] = float(np.min(sig))

    a_val = result['DV_a_wave']
    result['DV_a_wave_reversed'] = float(a_val < 0)

    # Venous PI: (S - a) / TAMV
    tamv = float(np.mean(sig))
    if abs(tamv) < 1e-12:
        logger.warning("compute_DV_metrics: mean flow near zero, DV_PIv undefined")
    else:
        result['DV_PIv'] = (result['DV_S_peak'] - a_val) / abs(tamv)

    return result


def compute_AoI_integrals(
    signal: np.ndarray,
    t: np.ndarray,
    cycle_mask: np.ndarray,
    systolic_mask: np.ndarray = None,
) -> Tuple[float, float, float]:
    """
    Compute aortic isthmus (AoI) flow integrals and the clinical Isthmic Flow
    Index (IFI) using **cardiac time phases** (systole vs. diastole), not flow
    direction.

    - Systolic integral: ∫ Q dt during the systolic ejection phase (mL)
    - Diastolic integral: total_integral − systolic_integral (mL; negative when
      there is net retrograde diastolic flow)
    - IFI = total_integral / systolic_integral
      · Healthy fetus: IFI > 1 (positive diastolic contribution)
      · Abnormal:      0 < IFI < 1 (retrograde diastolic flow, net positive total)
      · Severe:        IFI < 0 (net negative total; predominant retrograde)

    Parameters
    ----------
    signal : np.ndarray
        AoI flow signal (mL/s).
    t : np.ndarray
        Time array (s).
    cycle_mask : np.ndarray
        Boolean mask selecting one full cardiac cycle.
    systolic_mask : np.ndarray, optional
        Boolean mask (same length as *t*) selecting the systolic ejection phase.
        If ``None``, systole is approximated as the first 40 % of the cycle
        window.  For best accuracy pass ``signals['AoV'] > 0`` (aortic valve
        open) evaluated over the full time array.

    Returns
    -------
    Tuple[float, float, float]
        (AI_sys_integral, AI_dias_integral, AI_IFI) in mL; NaN on failure.
    """
    nan3 = (np.nan, np.nan, np.nan)
    if cycle_mask.sum() < 4:
        logger.warning("compute_AoI_integrals: insufficient points in cycle mask")
        return nan3

    sig = signal[cycle_mask]
    t_c = t[cycle_mask]

    # Build local systolic mask aligned with the cycle window
    if systolic_mask is None:
        sys_len = int(len(sig) * 0.40)
        sys_mask_local = np.zeros(len(sig), dtype=bool)
        sys_mask_local[:sys_len] = True
    else:
        sys_mask_local = systolic_mask[cycle_mask]

    # Integrate over time phases — np.trapz handles negative values naturally
    _t = getattr(np, 'trapezoid', None) or np.trapz
    systolic_integral = float(_t(np.where(sys_mask_local, sig, 0.0), t_c))
    total_integral = float(_t(sig, t_c))
    diastolic_integral = total_integral - systolic_integral

    if abs(systolic_integral) < 1e-12:
        logger.warning("compute_AoI_integrals: systolic AoI flow integral near zero")
        ifi = np.nan
    else:
        ifi = total_integral / systolic_integral

    return systolic_integral, diastolic_integral, ifi


def compute_MPI(
    av_signal: np.ndarray,
    sv_signal: np.ndarray,
    t: np.ndarray,
    cycle_mask: np.ndarray,
    flow_threshold: float = None,
) -> float:
    """
    Compute Myocardial Performance Index (Tei index) from valve flow signals.

    Uses zero-crossing timing derived from flow signals::

        IVCT = time from AV-valve closure to SL-valve opening
        ET   = time SL-valve is open (flow > threshold)
        IVRT = time from SL-valve closure to AV-valve opening
        MPI  = (IVCT + IVRT) / ET

    The AV valve is considered open when *av_signal* > threshold.
    The semilunar (SL) valve is considered open when *sv_signal* > threshold.
    The threshold defaults to 1 % of each signal's own positive peak.

    Parameters
    ----------
    av_signal : np.ndarray
        AV-valve flow signal (MV or TV, mL/s).
    sv_signal : np.ndarray
        Semilunar valve flow signal (AoV or PV, mL/s).
    t : np.ndarray
        Time array (s).
    cycle_mask : np.ndarray
        Boolean mask selecting one cardiac cycle.
    flow_threshold : float, optional
        Threshold to decide valve open/closed.  Defaults to 1 % of
        respective signal's peak.

    Returns
    -------
    float
        MPI (dimensionless), or NaN if not computable.
    """
    if cycle_mask.sum() < 4:
        logger.warning("compute_MPI: insufficient points in cycle mask")
        return np.nan

    av = av_signal[cycle_mask]
    sv = sv_signal[cycle_mask]
    t_c = t[cycle_mask]
    dt = float(np.mean(np.diff(t_c))) if t_c.size > 1 else 0.0

    if flow_threshold is not None:
        av_thresh = flow_threshold
        sv_thresh = flow_threshold
    else:
        # Use a baseline-aware threshold to avoid "always open" valves when
        # the signal has a positive offset (common in RV/PV flow here).
        av_base = float(np.percentile(av, 10))
        sv_base = float(np.percentile(sv, 10))
        av_thresh = av_base + max(float(np.ptp(av)) * 0.10, 1e-12)
        sv_thresh = sv_base + max(float(np.ptp(sv)) * 0.10, 1e-12)

    av_open = av > av_thresh
    sv_open = sv > sv_thresh

    # Ejection Time: duration SL valve is open
    ET = float(sv_open.sum()) * dt
    if ET < 1e-9:
        logger.warning("compute_MPI: ejection time is zero; SL valve never opens")
        return np.nan

    # Total cycle length
    T_cycle = float(t_c[-1] - t_c[0])

    # Filling time: duration AV valve is open
    FT = float(av_open.sum()) * dt

    # ICT + IRT = T_cycle - ET - FT + overlap
    # If AV and SL are simultaneously open due to thresholding, subtract the
    # overlap to avoid negative IVCT+IVRT.
    overlap = float(np.logical_and(av_open, sv_open).sum()) * dt
    ICRT = T_cycle - ET - FT + overlap
    if ICRT < 0:
        logger.warning(
            f"compute_MPI: IVCT+IVRT estimate is negative ({ICRT:.4f}s); "
            "clamping to 0 (timing overlap in simplified model)"
        )
        ICRT = 0.0

    return ICRT / ET


def compute_PSV_EDV_RI(
    signal: np.ndarray,
    t: np.ndarray,
    cycle_mask: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Compute peripheral arterial metrics: PSV, EDV, and RI over one cycle.

    - PSV (Peak Systolic Velocity/flow): maximum of signal in cycle
    - EDV (End-Diastolic Velocity/flow): minimum of signal in cycle
    - RI  = (PSV − EDV) / PSV  [Resistive Index]

    Parameters
    ----------
    signal : np.ndarray
        Arterial flow signal (mL/s).
    t : np.ndarray
        Time array (s).
    cycle_mask : np.ndarray
        Boolean mask selecting one cardiac cycle.

    Returns
    -------
    Tuple[float, float, float]
        (PSV, EDV, RI); NaN on failure.
    """
    nan3 = (np.nan, np.nan, np.nan)
    if cycle_mask.sum() < 4:
        logger.warning("compute_PSV_EDV_RI: insufficient points in cycle mask")
        return nan3

    sig = signal[cycle_mask]
    PSV = float(np.max(sig))
    EDV = float(np.min(sig))

    if PSV < 1e-12:
        logger.warning("compute_PSV_EDV_RI: PSV near zero")
        return PSV, EDV, np.nan

    RI = (PSV - EDV) / PSV
    return PSV, EDV, RI


# ---------------------------------------------------------------------------
# Area constants for flow-to-velocity conversion (from Parameters.cellml and
# Bifurcation_1in_2out_nonlinear3.cellml).
# v = Q / A  [mL/s / cm² = cm/s]
# ---------------------------------------------------------------------------
_ADV_CM2 = 0.0157   # Ductus venosus cross-sectional area (cm²)
_DV_AREA_FACTOR = 0.7  # Factor from v1 = Qo1 / (0.7 * A1) in the DV component
_AMI_CM2 = 0.553    # Mitral valve annular area (cm²)
_ATR_CM2 = 0.596    # Tricuspid valve annular area (cm²)

# Default assumed vessel diameters for 36 weeks gestation (cm) for vessels
# that lack an explicit cross-sectional area in the lumped-parameter model.
_DEFAULT_UA_DIAMETER_CM  = 0.30   # ~3 mm umbilical artery at 36 wk
_DEFAULT_MCA_DIAMETER_CM = 0.25   # ~2.5 mm MCA at 36 wk

from math import pi as _pi

def _area_from_diameter(d_cm: float) -> float:
    return _pi * (d_cm / 2.0) ** 2


# ---------------------------------------------------------------------------
# Canonical output key list — single source of truth for all SA outputs.
# Used by extract_outputs(), simulate_parameter_set() and the SA runners.
# ---------------------------------------------------------------------------
CANONICAL_OUTPUT_KEYS: List[str] = [
    # Pulsatility indices (PI)
    'PI_AoV', 'PI_PV', 'PI_MV', 'PI_TV',
    'PI_AI', 'PI_DA', 'PI_UA', 'PI_DV', 'PI_MCA', 'CPR',
    # Mean flow rates (Qo_mean)
    'Qo_mean_AoV', 'Qo_mean_PV', 'Qo_mean_MV', 'Qo_mean_TV',
    'Qo_mean_AI', 'Qo_mean_DA', 'Qo_mean_UA', 'Qo_mean_DV', 'Qo_mean_MCA',
    # Ventricular function
    'SV_LV', 'SV_RV', 'CO_LV', 'CO_RV',
    # Diastolic filling (E/A) — flow (mL/s)
    'E_peak_MV', 'A_peak_MV', 'E_A_MV',
    'E_peak_TV', 'A_peak_TV', 'E_A_TV',
    # Aortic isthmus
    'AI_sys_integral', 'AI_dias_integral', 'AI_IFI',
    # Ductus venosus — flow (mL/s)
    'DV_S_peak', 'DV_D_peak', 'DV_a_wave', 'DV_PIv', 'DV_a_wave_reversed',
    # Peripheral resistance — flow (mL/s)
    'PSV_UA', 'EDV_UA', 'RI_UA',
    'PSV_MCA', 'EDV_MCA', 'RI_MCA',
    # Myocardial performance
    'MPI_LV', 'MPI_RV',
    # Velocity biomarkers (cm/s) — derived from flow peaks via v = Q / A
    # DV: v = Q / (0.7 * Adv),  Adv = 0.0157 cm²
    'v_DV_S_peak', 'v_DV_D_peak', 'v_DV_a_wave',
    # Mitral valve (annular-area approximation): v = Q / Ami,  Ami = 0.553 cm²
    'v_E_peak_MV', 'v_A_peak_MV',
    # Tricuspid valve (annular-area approximation): v = Q / Atr, Atr = 0.596 cm²
    'v_E_peak_TV', 'v_A_peak_TV',
    # Umbilical artery (assumed diameter): v = Q / A_UA
    'v_PSV_UA', 'v_EDV_UA',
    # MCA proxy (assumed diameter): v = Q / A_MCA
    'v_PSV_MCA', 'v_EDV_MCA',
]


class ModelInterface:
    """Interface for fetal cardiovascular model via libcellmlSolver."""
    
    def __init__(
        self,
        model_path: str = None,
        lib_path: str = None,
        include_dir: str = None,
        lib_dir: str = None
    ):
        """
        Initialize ModelInterface.
        
        Parameters
        ----------
        model_path : str
            Path to Main.cellml file
        lib_path : str
            Path to opencorProcess directory
        include_dir : str
            Path to sundials include directory
        lib_dir : str
            Path to sundials lib directory
        """
        # Set default paths if not provided
# Use centralized configuration if available, otherwise fallback to hardcoded paths
        if USE_CONFIG:
            self.lib_path = lib_path or CONFIG['lib_path']
            self.model_path = model_path or CONFIG['model_path']
            self.include_dir = include_dir or CONFIG['sundials_include']
            self.lib_dir = lib_dir or CONFIG['sundials_lib']
        else:
            # Fallback to original hardcoded paths (for backward compatibility)
            self.lib_path = lib_path or str(Path(__file__).resolve().parent.parent)
            self.model_path = model_path or os.path.join(self.lib_path, 'model_fetal_36/Main.cellml')
            self.include_dir = include_dir or os.path.join(self.lib_path, 'include')
            self.lib_dir = lib_dir or os.path.join(self.lib_path, 'lib')
                
        # Add lib path to sys.path
        if self.lib_path not in sys.path:
            sys.path.append(self.lib_path)
        
        self.model = None
        self.wrapper = None
        
        logger.info(f"ModelInterface initialized")
        logger.info(f"  Model path: {self.model_path}")
        logger.info(f"  Lib path: {self.lib_path}")
    
    def load_model(self):
        """Load the CellML model."""
        try:
            import libcellmlSolver.libcellMLWrapper
            import libcellmlSolver.model
            
            logger.info("Loading CellML model...")
            
            self.wrapper = libcellmlSolver.libcellMLWrapper.LibcellMLWrapper.createFromCellML(
                self.model_path,
                sundials_include_path=self.include_dir,
                sundials_lib_path=self.lib_dir
            )
            
            self.model = libcellmlSolver.model.ModelSolver(wrapper=self.wrapper)
            
            logger.info("✅ Model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Failed to import libcellmlSolver: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def get_nominal_values(self, param_names: List[str]) -> Dict[str, float]:
        """
        Get nominal values for parameters from the model.
        
        FIX #8: STRICT VALIDATION
        - No fallback to 1.0 (corrupts SA bounds)
        - Validate > 0 and not NaN/Inf
        - Log warnings and raise on failure
        
        Parameters
        ----------
        param_names : List[str]
            List of parameter names (e.g., ["Parameters.T", "Parameters.Raa"])
        
        Returns
        -------
        Dict[str, float]
            {param_name: nominal_value}
        
        Raises
        ------
        RuntimeError
            If any parameter value is invalid or unretrievable
        """
        if self.model is None:
            self.load_model()
        
        nominal_values = {}
        failed_params = []
        
        for param_name in param_names:
            parts = param_name.split('.')
            if len(parts) != 2:
                logger.warning(f"Invalid parameter name format: {param_name}")
                failed_params.append((param_name, "Invalid format (expected 'Component.Variable')"))
                continue
            
            component, variable = parts
            
            try:
                value = self.model.getConstant(component, variable)
                
                # VALIDATION #1: Type check
                if not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"Non-numeric value: {value} (type: {type(value).__name__})")
                
                value = float(value)
                
                # VALIDATION #2: NaN/Inf check
                if np.isnan(value) or np.isinf(value):
                    raise ValueError(f"Invalid value (NaN/Inf): {value}")
                
                # VALIDATION #3: Sign check with warning
                if value <= 0:
                    logger.warning(
                        f"Nominal value for {param_name} is <= 0: {value}. "
                        f"This may cause issues in SA sampling (negative bounds)."
                    )
                
                nominal_values[param_name] = value
                
            except Exception as e:
                failed_params.append((param_name, str(e)))
                logger.error(
                    f"Failed to get nominal value for {param_name}: {e}. "
                    f"Cannot use fallback (would corrupt SA bounds). "
                    f"Check parameter name, model accessibility, or model initialization."
                )
        
        # Strict error: fail if ANY parameter missing
        if failed_params:
            error_msg = (
                f"Could not retrieve nominal values for {len(failed_params)} parameter(s). "
                f"SA framework requires all nominal values to compute valid bounds. \n"
                f"Failed parameters:\n"
            )
            for param, reason in failed_params:
                error_msg += f"  - {param}: {reason}\n"
            raise RuntimeError(error_msg)
        
        logger.info(f"✅ Retrieved valid nominal values for all {len(nominal_values)} parameters")
        return nominal_values
    
    def compute_absolute_bounds(
        self,
        param_names: List[str],
        bounds_multipliers: Dict[str, Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """
        Compute absolute bounds from relative multipliers and nominal values.
        
        Parameters
        ----------
        param_names : List[str]
            Parameter names in order
        bounds_multipliers : Dict[str, Tuple[float, float]]
            {param_name: (lower_mult, upper_mult)}
        
        Returns
        -------
        List[Tuple[float, float]]
            Absolute bounds in same order as param_names
        """
        nominal_values = self.get_nominal_values(param_names)
        
        absolute_bounds = []
        for param_name in param_names:
            nominal = nominal_values.get(param_name, 1.0)
            mult_lower, mult_upper = bounds_multipliers.get(param_name, (0.8, 1.2))
            
            abs_lower = nominal * mult_lower
            abs_upper = nominal * mult_upper
            
            absolute_bounds.append((abs_lower, abs_upper))
        
        logger.info(f"Computed absolute bounds for {len(absolute_bounds)} parameters")
        return absolute_bounds
    
    def set_parameters(self, param_dict: Dict[str, float]):
        """
        Set parameter values in the model.
        
        Parameters
        ----------
        param_dict : Dict[str, float]
            {param_name: value}
        """
        if self.model is None:
            self.load_model()
        
        for param_name, value in param_dict.items():
            parts = param_name.split('.')
            if len(parts) != 2:
                continue
            
            component, variable = parts
            
            try:
                self.model.setConstantOrState0(component, variable, value)
            except Exception as e:
                logger.warning(f"Could not set {param_name} = {value}: {e}")
    
    def run_simulation(self, t_final: float = 15.0) -> bool:
        """
        Run model simulation.
        
        Parameters
        ----------
        t_final : float
            Final simulation time
        
        Returns
        -------
        bool
            True if successful, False otherwise
        """
        if self.model is None:
            self.load_model()
        
        try:
            self.model.solve(tFinal=t_final)
            return True
        except Exception as e:
            logger.warning(f"Simulation failed: {e}")
            return False
    
    def compute_PI_and_mean(
        self,
        signal: np.ndarray,
        t: np.ndarray,
        T_cardiac: float,
        n_cycles: int = 3,
        min_points: int = 100
    ) -> Tuple[float, float, bool]:
        """
        Compute Pulsatility Index and mean for a signal with validation.
        
        FIX #9: STRICT VALIDATION
        - Validate T_cardiac in physiological range [0.3, 2.0]s
        - Check window size after masking
        - Validate signal has variation
        - Return (PI, mean, is_valid) flag
        
        PI = (max - min) / mean
        
        Parameters
        ----------
        signal : np.ndarray
            Signal array
        t : np.ndarray
            Time array
        T_cardiac : float
            Cardiac cycle period (seconds)
        n_cycles : int
            Number of cycles to analyze (from end)
        min_points : int
            Minimum points required
        
        Returns
        -------
        Tuple[float, float, bool]
            (PI, mean_value, is_valid) - is_valid=False if any check fails
        """
        # INPUT VALIDATION
        if not isinstance(signal, np.ndarray) or not isinstance(t, np.ndarray):
            logger.debug("Signal or time array is not np.ndarray")
            return np.nan, np.nan, False
        
        if signal.size < min_points or t.size < min_points:
            logger.debug(f"Insufficient array size: signal={signal.size}, t={t.size}, min={min_points}")
            return np.nan, np.nan, False
        
        # VALIDATE T_cardiac (physiological bounds)
        if not (0.3 <= T_cardiac <= 2.0):
            logger.debug(
                f"Unrealistic T_cardiac={T_cardiac:.3f}s. "
                f"Expected physiological range [0.3, 2.0]s. Output marked invalid."
            )
            return np.nan, np.nan, False
        
        # EXTRACT WINDOW
        t_end = t[-1]
        t_start = max(t_end - n_cycles * T_cardiac, t[0])
        mask = (t >= t_start)
        signal_win = signal[mask]
        
        # VALIDATE window size after masking
        if signal_win.size < min_points:
            logger.debug(
                f"Insufficient samples in window after masking: "
                f"{signal_win.size} < {min_points}. Output marked invalid."
            )
            return np.nan, np.nan, False
        
        # COMPUTE statistics
        s_max = np.max(signal_win)
        s_min = np.min(signal_win)
        s_mean = np.mean(signal_win)
        
        # VALIDATE mean is not too small
        if abs(s_mean) < 1e-12:
            logger.debug(f"Mean signal too small: {s_mean:.2e}. Output marked invalid.")
            return np.nan, np.nan, False
        
        # VALIDATE signal has variation (not flat)
        if s_max == s_min:
            logger.debug(
                f"No signal variation detected: max=min={s_max}. "
                f"Cannot compute meaningful PI. Output marked invalid."
            )
            return np.nan, np.nan, False
        
        # COMPUTE PI
        pi = (s_max - s_min) / abs(s_mean)
        
        # VALIDATE PI in physiological range
        if not (0 <= pi <= 100):
            logger.debug(
                f"Unrealistic PI={pi:.2f}. Expected [0, 100]. "
                f"Output marked invalid (possible numerical error)."
            )
            return pi, s_mean, False
        
        # SUCCESS
        return pi, s_mean, True
    
    def compute_MCA_signal(self) -> np.ndarray:
        """
        Compute Middle Cerebral Artery signal.
        
        MCA ≈ 0.75 * (Q_ICaroAL + Q_ICaroAR) * 0.743
        
        Returns
        -------
        np.ndarray
            MCA signal
        """
        try:
            Q_ICaroAL = np.asarray(self.model.getVariable('ICaroAL_RCL', 'Qo'))
            Q_ICaroAR = np.asarray(self.model.getVariable('ICaroAR_RCL', 'Qo'))
            
            if Q_ICaroAL.size == 0 or Q_ICaroAR.size == 0:
                return np.array([])
            
            return (0.75 * (Q_ICaroAL + Q_ICaroAR)) * 0.743
        
        except Exception:
            return np.array([])
    
    def extract_outputs(self) -> Dict[str, float]:
        """
        Extract model outputs (PI, flow rates, cardiac/Doppler metrics, etc.).

        Uses validation flags from compute_PI_and_mean and per-cycle metric
        extraction helpers for clinically relevant Doppler and cardiac metrics.

        Returns
        -------
        Dict[str, float]
            Dictionary of output metrics
        """
        if self.model is None:
            return {}
        
        outputs = {}
        
        # Get cardiac cycle period
        try:
            T = self.model.getConstant('Parameters', 'T')
        except Exception:
            logger.warning("Could not retrieve T from model, using default 0.43s")
            T = 0.43  # Default value
        
        # Get time array
        t = np.asarray(self.model.t)

        # Cycle mask for per-cycle metric extraction
        cycle_mask = get_last_complete_cycle(t, T)
        has_cycle = cycle_mask.sum() >= 4

        # ------------------------------------------------------------------
        # Define structures to analyze (for PI / mean flow)
        # ------------------------------------------------------------------
        structures = {
            'AoV': ('Bif_LVin_AA1out_Coronary_2out', 'Qo1'),  # Aortic Valve
            'PV': ('Bif_PAin_LUNG1out_DA2out', 'Qo1'),        # Pulmonary Valve
            'MV': ('LA', 'Qo'),                                # Mitral Valve
            'TV': ('RA', 'Qo'),                                # Tricuspid Valve
            'AI': ('AI_RCL', 'Qo'),                            # Aortic Isthmus
            'DA': ('Bif_PAin_LUNG1out_DA2out', 'Qo2'),        # Ductus Arteriosus
            'UA': ('UA_RC', 'Qo'),                             # Umbilical Artery
            'DV': ('Bif_UVin_DV1out_HE2out', 'Qo1'),           # Ductus Venosus
        }

        # Cache raw signals for reuse in downstream metric calculations
        signals = {}
        for name, (component, variable) in structures.items():
            try:
                signals[name] = np.asarray(self.model.getVariable(component, variable))
                pi_val, mean_val, is_valid = self.compute_PI_and_mean(signals[name], t, T)

                if not is_valid:
                    logger.warning(f"PI_{name} validation failed, output marked NaN")
                    outputs[f'PI_{name}'] = np.nan
                    outputs[f'Qo_mean_{name}'] = np.nan
                else:
                    outputs[f'PI_{name}'] = pi_val
                    outputs[f'Qo_mean_{name}'] = mean_val
            except Exception as e:
                logger.debug(f"Could not extract {name}: {e}")
                outputs[f'PI_{name}'] = np.nan
                outputs[f'Qo_mean_{name}'] = np.nan
                signals[name] = np.array([])

        # ------------------------------------------------------------------
        # MCA signal and PI
        # ------------------------------------------------------------------
        mca_sig = self.compute_MCA_signal()
        if mca_sig.size > 0:
            pi_mca, mean_mca, is_valid = self.compute_PI_and_mean(mca_sig, t, T)
            if is_valid:
                outputs['PI_MCA'] = pi_mca
                outputs['Qo_mean_MCA'] = mean_mca
            else:
                outputs['PI_MCA'] = np.nan
                outputs['Qo_mean_MCA'] = np.nan
        else:
            outputs['PI_MCA'] = np.nan
            outputs['Qo_mean_MCA'] = np.nan

        # Cerebro-placental ratio (CPR)
        if not np.isnan(outputs.get('PI_MCA', np.nan)) and not np.isnan(outputs.get('PI_UA', np.nan)):
            if outputs.get('PI_UA', 0) > 1e-9:
                outputs['CPR'] = outputs['PI_MCA'] / outputs['PI_UA']
            else:
                outputs['CPR'] = np.nan
        else:
            outputs['CPR'] = np.nan

        # ------------------------------------------------------------------
        # Stroke Volume and Cardiac Output (LV and RV)
        # ------------------------------------------------------------------
        if has_cycle:
            for ventricle, sig_name in (('LV', 'AoV'), ('RV', 'PV')):
                sig = signals.get(sig_name, np.array([]))
                if sig.size > 0:
                    sv = compute_SV(sig, t, cycle_mask)
                    outputs[f'SV_{ventricle}'] = sv
                    outputs[f'CO_{ventricle}'] = compute_CO(sv, T)
                else:
                    outputs[f'SV_{ventricle}'] = np.nan
                    outputs[f'CO_{ventricle}'] = np.nan
        else:
            for ventricle in ('LV', 'RV'):
                outputs[f'SV_{ventricle}'] = np.nan
                outputs[f'CO_{ventricle}'] = np.nan

        # ------------------------------------------------------------------
        # E/A ratio for mitral (MV) and tricuspid (TV) valves
        # ------------------------------------------------------------------
        if has_cycle:
            for valve in ('MV', 'TV'):
                sig = signals.get(valve, np.array([]))
                if sig.size > 0:
                    e_peak, a_peak, ea = compute_EA(sig, t, cycle_mask)
                    outputs[f'E_peak_{valve}'] = e_peak
                    outputs[f'A_peak_{valve}'] = a_peak
                    outputs[f'E_A_{valve}'] = ea
                else:
                    outputs[f'E_peak_{valve}'] = np.nan
                    outputs[f'A_peak_{valve}'] = np.nan
                    outputs[f'E_A_{valve}'] = np.nan
        else:
            for valve in ('MV', 'TV'):
                outputs[f'E_peak_{valve}'] = np.nan
                outputs[f'A_peak_{valve}'] = np.nan
                outputs[f'E_A_{valve}'] = np.nan

        # ------------------------------------------------------------------
        # Aortic isthmus (AI) systolic/diastolic integrals and IFI
        # ------------------------------------------------------------------
        if has_cycle:
            ai_sig = signals.get('AI', np.array([]))
            if ai_sig.size > 0:
                # Derive systolic mask from AoV signal (valve open = AoV > 0).
                # Use p5 of the positive values as threshold: this clips the
                # long numerical tail at valve-close while keeping the full
                # ejection phase, without being sensitive to absolute scale.
                aov_sig = signals.get('AoV', np.array([]))
                if aov_sig.size == t.size:
                    aov_thresh = float(np.percentile(aov_sig[aov_sig > 0], 5)) if np.any(aov_sig > 0) else 0.0
                    systolic_mask = aov_sig > aov_thresh
                else:
                    systolic_mask = None  # fallback: first 40% of cycle
                sys_i, dias_i, ifi = compute_AoI_integrals(ai_sig, t, cycle_mask, systolic_mask)
                outputs['AI_sys_integral'] = sys_i
                outputs['AI_dias_integral'] = dias_i
                outputs['AI_IFI'] = ifi
            else:
                outputs['AI_sys_integral'] = np.nan
                outputs['AI_dias_integral'] = np.nan
                outputs['AI_IFI'] = np.nan
        else:
            outputs['AI_sys_integral'] = np.nan
            outputs['AI_dias_integral'] = np.nan
            outputs['AI_IFI'] = np.nan

        # ------------------------------------------------------------------
        # Ductus venosus metrics — reuse the signal already fetched via structures
        # ------------------------------------------------------------------
        if has_cycle:
            dv_sig = signals.get('DV', np.array([]))
            if dv_sig.size > 0:
                dv = compute_DV_metrics(dv_sig, t, cycle_mask)
                outputs.update(dv)
            else:
                for k in ('DV_S_peak', 'DV_D_peak', 'DV_a_wave', 'DV_PIv', 'DV_a_wave_reversed'):
                    outputs[k] = np.nan
        else:
            for k in ('DV_S_peak', 'DV_D_peak', 'DV_a_wave', 'DV_PIv', 'DV_a_wave_reversed'):
                outputs[k] = np.nan

        # ------------------------------------------------------------------
        # Peripheral arterial metrics: UA and MCA PSV / EDV / RI
        # ------------------------------------------------------------------
        if has_cycle:
            ua_sig = signals.get('UA', np.array([]))
            if ua_sig.size > 0:
                psv, edv, ri = compute_PSV_EDV_RI(ua_sig, t, cycle_mask)
                outputs['PSV_UA'] = psv
                outputs['EDV_UA'] = edv
                outputs['RI_UA'] = ri
            else:
                outputs['PSV_UA'] = np.nan
                outputs['EDV_UA'] = np.nan
                outputs['RI_UA'] = np.nan

            if mca_sig.size > 0:
                psv_mca, edv_mca, ri_mca = compute_PSV_EDV_RI(mca_sig, t, cycle_mask)
                outputs['PSV_MCA'] = psv_mca
                outputs['EDV_MCA'] = edv_mca
                outputs['RI_MCA'] = ri_mca
            else:
                outputs['PSV_MCA'] = np.nan
                outputs['EDV_MCA'] = np.nan
                outputs['RI_MCA'] = np.nan
        else:
            for key in ('PSV_UA', 'EDV_UA', 'RI_UA', 'PSV_MCA', 'EDV_MCA', 'RI_MCA'):
                outputs[key] = np.nan

        # ------------------------------------------------------------------
        # Myocardial Performance Index (Tei index) — LV and RV
        # ------------------------------------------------------------------
        if has_cycle:
            mv_sig = signals.get('MV', np.array([]))
            aov_sig = signals.get('AoV', np.array([]))
            if mv_sig.size > 0 and aov_sig.size > 0:
                outputs['MPI_LV'] = compute_MPI(mv_sig, aov_sig, t, cycle_mask)
            else:
                outputs['MPI_LV'] = np.nan

            tv_sig = signals.get('TV', np.array([]))
            pv_sig = signals.get('PV', np.array([]))
            if tv_sig.size > 0 and pv_sig.size > 0:
                outputs['MPI_RV'] = compute_MPI(tv_sig, pv_sig, t, cycle_mask)
            else:
                outputs['MPI_RV'] = np.nan
        else:
            outputs['MPI_LV'] = np.nan
            outputs['MPI_RV'] = np.nan

        # ------------------------------------------------------------------
        # Velocity biomarkers (cm/s) — derived from flow peaks via v = Q / A
        # See SA/Biomarkers.md §"Converting Flow Peaks (mL/s) to Velocity (cm/s)"
        # and SA/convert_flow_to_velocity.py for full derivation.
        # ------------------------------------------------------------------
        _dv_scale  = 1.0 / (_DV_AREA_FACTOR * _ADV_CM2)   # DV: v = Q/(0.7·Adv)
        _mi_scale  = 1.0 / _AMI_CM2                         # MV: v = Q/Ami
        _tr_scale  = 1.0 / _ATR_CM2                         # TV: v = Q/Atr
        _ua_scale  = 1.0 / _area_from_diameter(_DEFAULT_UA_DIAMETER_CM)
        _mca_scale = 1.0 / _area_from_diameter(_DEFAULT_MCA_DIAMETER_CM)

        _vel_map: Dict[str, Tuple[str, float]] = {
            'DV_S_peak': ('v_DV_S_peak', _dv_scale),
            'DV_D_peak': ('v_DV_D_peak', _dv_scale),
            'DV_a_wave': ('v_DV_a_wave', _dv_scale),
            'E_peak_MV': ('v_E_peak_MV', _mi_scale),
            'A_peak_MV': ('v_A_peak_MV', _mi_scale),
            'E_peak_TV': ('v_E_peak_TV', _tr_scale),
            'A_peak_TV': ('v_A_peak_TV', _tr_scale),
            'PSV_UA':    ('v_PSV_UA',    _ua_scale),
            'EDV_UA':    ('v_EDV_UA',    _ua_scale),
            'PSV_MCA':   ('v_PSV_MCA',   _mca_scale),
            'EDV_MCA':   ('v_EDV_MCA',   _mca_scale),
        }
        for src_key, (tgt_key, scale) in _vel_map.items():
            src_val = outputs.get(src_key, np.nan)
            outputs[tgt_key] = float(src_val) * scale if not np.isnan(src_val) else np.nan

        return outputs
    
    def simulate_parameter_set(
        self,
        param_names: List[str],
        param_values: np.ndarray
    ) -> Dict[str, float]:
        """
        Run simulation with a specific parameter set.
        
        Parameters
        ----------
        param_names : List[str]
            Parameter names
        param_values : np.ndarray
            Parameter values
        
        Returns
        -------
        Dict[str, float]
            Output metrics (or all NaN if failed)
        """
        if self.model is None:
            self.load_model()
        
        # Reset model
        self.model.resetStatesAndConstants()
        
        # Set parameters
        param_dict = dict(zip(param_names, param_values))
        self.set_parameters(param_dict)
        
        # Run simulation
        success = self.run_simulation()
        
        if not success:
            # Return NaN outputs on failure — use canonical key list to keep
            # column shapes consistent across all rows in the output CSV.
            return {key: np.nan for key in CANONICAL_OUTPUT_KEYS}
        
        # Extract outputs
        return self.extract_outputs()


def worker_init_function(model_path, lib_path, include_dir, lib_dir):
    """
    Worker initialization function for multiprocessing.
    
    FIX #14: Add robust error handling and propagation
    - Validate input paths exist
    - Wrap load_model() in try-except with detailed logging
    - Log full traceback for debugging
    - Propagate error to parent process with clear message
    """
    global _global_model_interface
    
    pid = os.getpid()
    
    try:
        # VALIDATION #1: Check paths exist
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if not Path(lib_path).exists():
            raise FileNotFoundError(f"Library path not found: {lib_path}")
        
        # VALIDATION #2: Initialize interface
        logger.info(f"Worker {pid}: Initializing ModelInterface...")
        _global_model_interface = ModelInterface(
            model_path=model_path,
            lib_path=lib_path,
            include_dir=include_dir,
            lib_dir=lib_dir
        )
        
        # VALIDATION #3: Load model
        logger.info(f"Worker {pid}: Loading CellML model...")
        _global_model_interface.load_model()
        
        logger.info(f"✅ Worker {pid} initialized successfully")
        
    except FileNotFoundError as e:
        error_msg = f"Worker {pid} initialization failed (file not found): {e}"
        logger.error(error_msg)
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        raise RuntimeError(error_msg)
    
    except ImportError as e:
        error_msg = f"Worker {pid} initialization failed (import error): {e}"
        logger.error(error_msg)
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        raise RuntimeError(error_msg)
    
    except Exception as e:
        error_msg = f"Worker {pid} initialization failed: {e}"
        logger.error(error_msg)
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        raise RuntimeError(error_msg)


def worker_simulate(args):
    """
    Worker function for parallel simulation.
    
    Parameters
    ----------
    args : tuple
        (param_names, param_values)
    
    Returns
    -------
    Dict[str, float]
        Output metrics
    
    Raises
    ------
    RuntimeError
        If simulation fails
    """
    global _global_model_interface
    
    try:
        param_names, param_values = args
        return _global_model_interface.simulate_parameter_set(param_names, param_values)
    except Exception as e:
        logger.error(f"Worker simulation failed: {e}")
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        raise


if __name__ == '__main__':
    # Test model interface
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "="*70)
    print("MODEL INTERFACE TEST")
    print("="*70)
    
    # Initialize interface
    interface = ModelInterface()
    interface.load_model()
    
    # Test getting nominal values
    test_params = ['Parameters.T', 'Parameters.Raa', 'Parameters.Caa', 'Parameters.Rplac']
    nominal_vals = interface.get_nominal_values(test_params)
    
    print(f"\nNominal values:")
    for param, val in nominal_vals.items():
        print(f"  {param}: {val}")
    
    # Test simulation
    print(f"\nRunning baseline simulation...")
    success = interface.run_simulation()
    print(f"  Simulation success: {success}")
    
    if success:
        outputs = interface.extract_outputs()
        print(f"\nExtracted outputs:")
        for key, val in list(outputs.items())[:5]:
            print(f"  {key}: {val:.4f}" if not np.isnan(val) else f"  {key}: NaN")
    
    print("\n" + "="*70)
    print("✅ Model interface test complete!")
    print("="*70 + "\n")
