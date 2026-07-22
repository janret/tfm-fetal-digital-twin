"""
optimise.py
========================
Patient-specific optimization of fetal cardiovascular model parameters.

Finds the optimal model parameters that best reproduce patient-measured clinical
targets using CMA-ES, with regularization that prevents the model from reaching
the targets through physiologically unrealistic adaptations.

Patient (normality.xlsx)
------------------------
  (generic model logic)
  PI_UA=1.27, PI_MCA=2.38, CPR=1.874
    Active optimization targets:
        PI_UA=1.27, PI_MCA=2.38, CPR=1.874
        PI_DA=2.76, PI_DV=0.89

Optimized parameters (12 from Sobol SA across the retained Doppler outputs)
--------------------------------------------------------------------------
  Rplac, Rplac_prox, Rua    — placental vascular resistance (+100%/-30%)
  R_L_br, R_R_br             — cerebral branch resistance (±30%)
  C_L_br, C_R_br             — cerebral branch compliance  (±30%)
  Rpa                         — pulmonary artery resistance (+100%/-30%)
  Rlung                       — lung resistance (+50%/-30%)
  Rha                         — hepatic artery resistance (+50%/-30%)
  Bisthm, BdAoA               — aortic isthmus/arch geometry (±30%)

Regularization
--------------
1. **Sensitivity-weighted L2 regularization**
   w_i = 1 - max_ST_i; discourages large changes in low-sensitivity parameters.

2. **Brain symmetry penalty**
   Encourages L/R symmetry in R_L_br/R_R_br and C_L_br/C_R_br.

3. **Sarcomere drift penalty** (disabled by default for this patient)

Algorithm: CMA-ES — derivative-free, handles 14-dimensional non-convex landscapes.

Usage
-----

  HPC:    sbatch run_optimization.sh

Author: Biomedical Engineering Team
Date: 2026-03-16
"""

import sys
import os
import json
import logging
import argparse
import time
import csv
import threading
import signal as signal_mod
import contextlib
from pathlib import Path
from typing import Any, Dict, Tuple, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Path setup — support running from Optimization/ or project root
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

for _p in [str(_PROJECT_ROOT), str(_PROJECT_ROOT / 'SA')]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('optimize_patient')


class _TeeStream:
    """Write stream output to both the original stream and a log file."""

    def __init__(self, primary_stream, file_stream):
        self.primary_stream = primary_stream
        self.file_stream = file_stream

    def write(self, data):
        self.primary_stream.write(data)
        self.file_stream.write(data)
        return len(data)

    def flush(self):
        self.primary_stream.flush()
        self.file_stream.flush()

    def isatty(self):
        return getattr(self.primary_stream, 'isatty', lambda: False)()


class _FdTeeRedirector:
    """Mirror process-level stdout/stderr (including C/C++ writes) to terminal and log."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.log_file = None
        self._saved_fds: Dict[int, int] = {}
        self._threads: List[threading.Thread] = []
        self._lock = threading.Lock()

    def _pump(self, read_fd: int, terminal_fd: int) -> None:
        try:
            while True:
                chunk = os.read(read_fd, 8192)
                if not chunk:
                    break
                try:
                    os.write(terminal_fd, chunk)
                except OSError:
                    pass
                if self.log_file is not None:
                    with self._lock:
                        self.log_file.write(chunk)
        finally:
            try:
                os.close(read_fd)
            except OSError:
                pass

    def start(self) -> None:
        self.log_file = open(self.log_path, 'ab', buffering=0)
        for fd in (1, 2):
            read_fd, write_fd = os.pipe()
            saved_fd = os.dup(fd)
            os.dup2(write_fd, fd)
            os.close(write_fd)

            self._saved_fds[fd] = saved_fd
            t = threading.Thread(target=self._pump, args=(read_fd, saved_fd), daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        for fd in (1, 2):
            saved_fd = self._saved_fds.get(fd)
            if saved_fd is None:
                continue
            try:
                os.dup2(saved_fd, fd)
            finally:
                try:
                    os.close(saved_fd)
                except OSError:
                    pass

        for t in self._threads:
            t.join(timeout=1.0)

        if self.log_file is not None:
            try:
                self.log_file.flush()
            finally:
                self.log_file.close()
            self.log_file = None


def _extract_output_dir_from_argv(default_output_dir: str) -> str:
    """Best-effort extraction of --output from raw argv without full argparse parsing."""
    argv = sys.argv[1:]
    for idx, token in enumerate(argv):
        if token == '--output' and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith('--output='):
            return token.split('=', 1)[1]
    return default_output_dir

# ---------------------------------------------------------------------------
# SUNDIALS / model paths for libcellmlSolver
# Prefer SA.config (supports cluster vs. local detection); fall back to
# project-root defaults so the file works without SA on PATH.
# ---------------------------------------------------------------------------
try:
    from SA.config import CONFIG as _SOLVER_CONFIG  # type: ignore
except ImportError:
    _SOLVER_CONFIG = {}  # type: ignore

_MODEL_PATH = os.environ.get(
    'CELLML_MODEL_PATH',
    _SOLVER_CONFIG.get('model_path', str(_PROJECT_ROOT / 'model_fetal_36' / 'Main.cellml')),
)
_INCLUDE_DIR = os.environ.get(
    'SUNDIALS_INCLUDE',
    _SOLVER_CONFIG.get('sundials_include', str(_PROJECT_ROOT / 'include')),
)
_LIB_DIR = os.environ.get(
    'SUNDIALS_LIB',
    _SOLVER_CONFIG.get('sundials_lib', str(_PROJECT_ROOT / 'lib')),
)


# ---------------------------------------------------------------------------
# libcellmlSolver-based model wrapper
# Replaces SA.model_interface.ModelInterface — all model interaction
# goes through libcellmlSolver (LibcellMLWrapper + ModelSolver) directly.
# ---------------------------------------------------------------------------

_TRAPZ = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz  # NumPy 2.0 compat


def _prepend_env_path(var_name: str, path_value: str) -> None:
    """Prepend *path_value* to an environment path variable if not already present."""
    if not path_value:
        return
    entries = [p for p in os.environ.get(var_name, '').split(os.pathsep) if p]
    if path_value in entries:
        return
    os.environ[var_name] = (
        f'{path_value}{os.pathsep}{os.environ[var_name]}'
        if os.environ.get(var_name)
        else path_value
    )


def _enable_numpy2_copy_false_compat_for_cma() -> None:
    """
    Patch NumPy globally for NumPy 2.x compatibility with older pycma releases.

    NumPy 2.0 has stricter type handling and casting rules. This patches:
      1. np.array(copy=False) on non-ndarrays
      2. np.isfinite() on mixed/edge-case types
      3. np.asarray() for better type coercion

    This must be called BEFORE importing CMA to ensure the patch is active
    when CMA's modules initialize their numpy references.
    """
    import numpy as np_to_patch

    # Older pycma releases still reference aliases removed in NumPy 2.0.
    # Assigning them on the module keeps those releases importable without
    # changing CMA internals.
    for removed_name, replacement in (
        ('Inf', np_to_patch.inf),
        ('Infinity', np_to_patch.inf),
        ('NaN', np_to_patch.nan),
    ):
        if not hasattr(np_to_patch, removed_name):
            setattr(np_to_patch, removed_name, replacement)

    # Check if already patched
    if getattr(np_to_patch.array, '__name__', '') == '_array_copy_false_compat':
        return

    # ─ Patch np.array ─────────────────────────────────────────────────────
    original_array = np_to_patch.array

    def _array_copy_false_compat(obj, *args, **kwargs):
        try:
            return original_array(obj, *args, **kwargs)
        except (ValueError, TypeError) as exc:
            error_msg = str(exc)
            # NumPy 2.x: copy=False on non-ndarray raises ValueError
            if (
                kwargs.get('copy') is False
                and (
                    'Unable to avoid copy while creating an array as requested' in error_msg
                    or 'copy' in error_msg
                )
            ):
                kwargs2 = dict(kwargs)
                kwargs2.pop('copy', None)
                return np_to_patch.asarray(obj, *args, **kwargs2)
            raise

    np_to_patch.array = _array_copy_false_compat
    np_to_patch.array.__name__ = '_array_copy_false_compat'

    # ─ Patch np.isfinite ──────────────────────────────────────────────────
    original_isfinite = np_to_patch.isfinite

    def _isfinite_safe(x, *args, **kwargs):
        try:
            return original_isfinite(x, *args, **kwargs)
        except (TypeError, ValueError) as exc:
            error_msg = str(exc)
            # NumPy 2.0 may reject certain types; convert to array first
            if 'ufunc' in error_msg and 'isfinite' in error_msg:
                try:
                    x_arr = np_to_patch.asarray(x)
                    return original_isfinite(x_arr, *args, **kwargs)
                except Exception:
                    # If conversion fails, return False for all elements
                    if hasattr(x, '__iter__') and not isinstance(x, str):
                        return np_to_patch.zeros(len(x), dtype=bool)
                    return np_to_patch.False_
            raise

    np_to_patch.isfinite = _isfinite_safe
    np_to_patch.isfinite.__name__ = '_isfinite_safe'

    # ─ Patch np.asarray ───────────────────────────────────────────────────
    original_asarray = np_to_patch.asarray

    def _asarray_safe(a, *args, **kwargs):
        try:
            return original_asarray(a, *args, **kwargs)
        except (TypeError, ValueError) as exc:
            error_msg = str(exc)
            # NumPy 2.0 stricter dtype casting; try without dtype or with dtype=object
            if 'casting' in error_msg or 'cannot be safely cast' in error_msg:
                kwargs2 = dict(kwargs)
                if 'dtype' in kwargs2:
                    dtype_orig = kwargs2.pop('dtype', None)
                    try:
                        return original_asarray(a, *args, **kwargs2)
                    except Exception:
                        # Fall back to object dtype
                        return original_asarray(a, dtype=object, *args, **kwargs2)
                raise
            raise

    np_to_patch.asarray = _asarray_safe
    np_to_patch.asarray.__name__ = '_asarray_safe'


def _compute_pi(
    signal: np.ndarray, t: np.ndarray, T: float, n_cycles: int = 3
) -> Tuple[float, float]:
    """Return (PI, mean_flow) over the last *n_cycles*. Returns (nan, nan) on error."""
    if signal.size < 4 or T <= 0 or not (0.3 <= T <= 2.0):
        return float('nan'), float('nan')
    mask = t >= max(t[-1] - n_cycles * T, t[0])
    win = signal[mask]
    if win.size < 4:
        return float('nan'), float('nan')
    mean = float(np.mean(win))
    if abs(mean) < 1e-12:
        return float('nan'), float('nan')
    return float((np.max(win) - np.min(win)) / abs(mean)), mean


def _last_cycle_mask(t: np.ndarray, T: float) -> np.ndarray:
    """Boolean mask for the last complete cardiac cycle."""
    if T <= 0 or t.size < 2:
        return np.zeros(t.size, dtype=bool)
    return (t >= t[-1] - T) & (t <= t[-1])


def _peaks(signal: np.ndarray, min_distance: int = 1) -> np.ndarray:
    """Return indices of local maxima (scipy when available, else pure-NumPy)."""
    try:
        from scipy.signal import find_peaks as _fp
    except ImportError:
        pass
    else:
        try:
            ptp = float(np.ptp(signal))
            p, _ = _fp(signal, prominence=max(ptp * 0.05, 1e-12), distance=min_distance)
            return p
        except Exception:
            logger.debug('scipy find_peaks failed; using NumPy fallback', exc_info=True)
    return np.where((signal[1:-1] > signal[:-2]) & (signal[1:-1] > signal[2:]))[0] + 1


def _compute_sv_co(
    qo: np.ndarray, t: np.ndarray, cmask: np.ndarray, T: float
) -> Tuple[float, float]:
    """Stroke volume (mL) and cardiac output (mL/min) from the ejection phase."""
    if cmask.sum() < 4:
        return float('nan'), float('nan')
    q_c, t_c = qo[cmask], t[cmask]
    ej = q_c > 0
    if ej.sum() < 2:
        return float('nan'), float('nan')
    sv = float(_TRAPZ(q_c[ej], t_c[ej]))
    return sv, sv / T * 60.0 if T > 0 else float('nan')


def _compute_ea(
    signal: np.ndarray, t: np.ndarray, cmask: np.ndarray
) -> Tuple[float, float, float]:
    """E-peak, A-peak, E/A ratio from one AV-valve cycle."""
    nan3: Tuple[float, float, float] = (float('nan'), float('nan'), float('nan'))
    if cmask.sum() < 4 or float(np.max(signal[cmask])) < 1e-12:
        return nan3
    s = signal[cmask]
    md = max(1, int(s.size * 0.15))
    pk = _peaks(s, md)
    if len(pk) < 2:
        min_idx = int(np.argmin(s))
        if min_idx:
            s = np.roll(s, -min_idx)
            pk = _peaks(s, md)
    if len(pk) < 2:
        return nan3
    top2 = sorted(sorted(pk.tolist(), key=lambda i: float(s[i]), reverse=True)[:2])
    e, a = float(s[top2[0]]), float(s[top2[1]])
    return e, a, e / a if a > 1e-12 else float('nan')


def _compute_psv_edv_ri(
    signal: np.ndarray, t: np.ndarray, cmask: np.ndarray
) -> Tuple[float, float, float]:
    """PSV, EDV, Resistive Index from one arterial cycle."""
    if cmask.sum() < 4:
        return float('nan'), float('nan'), float('nan')
    s = signal[cmask]
    psv, edv = float(np.max(s)), float(np.min(s))
    ri = (psv - edv) / psv if psv > 1e-12 else float('nan')
    return psv, edv, ri


def _compute_ai_integrals(
    ai_sig: np.ndarray, aov_sig: np.ndarray,
    t: np.ndarray, cmask: np.ndarray,
) -> Tuple[float, float, float]:
    """Systolic integral, diastolic integral, IFI for the aortic isthmus."""
    if cmask.sum() < 4:
        return float('nan'), float('nan'), float('nan')
    sig, t_c = ai_sig[cmask], t[cmask]
    if aov_sig.size == t.size and np.any(aov_sig[cmask] > 0):
        thresh = float(np.percentile(aov_sig[cmask][aov_sig[cmask] > 0], 5))
        sys_m = aov_sig[cmask] > thresh
    else:
        sys_m = np.arange(len(sig)) < int(len(sig) * 0.40)
    sys_i  = float(_TRAPZ(np.where(sys_m, sig, 0.0), t_c))
    total  = float(_TRAPZ(sig, t_c))
    dias_i = total - sys_i
    ifi    = total / sys_i if abs(sys_i) > 1e-12 else float('nan')
    return sys_i, dias_i, ifi


def _compute_dv_metrics(
    dv_sig: np.ndarray, t: np.ndarray, cmask: np.ndarray,
) -> Dict[str, float]:
    """S-peak, D-peak, a-wave and PIv for the ductus venosus."""
    nan_d = {k: float('nan') for k in
             ('DV_S_peak', 'DV_D_peak', 'DV_a_wave', 'DV_PIv', 'DV_a_wave_reversed')}
    if cmask.sum() < 4:
        return nan_d
    s = dv_sig[cmask]
    pk = _peaks(s, max(1, int(s.size * 0.20)))
    if len(pk) < 2:
        return nan_d
    sp = sorted(pk.tolist())[:2]
    s_p, d_p = float(s[sp[0]]), float(s[sp[1]])
    a_w = float(np.min(s))
    denom = (s_p + d_p) / 2.0
    piv = (max(s_p, d_p) - a_w) / denom if abs(denom) > 1e-12 else float('nan')
    return {
        'DV_S_peak': s_p, 'DV_D_peak': d_p, 'DV_a_wave': a_w,
        'DV_PIv': piv, 'DV_a_wave_reversed': float(a_w < 0),
    }


# Valve-state thresholds for cardiac timing (Tei index landmarks).
_AV_OPEN_XI_THRESH = 0.1   # mitral/tricuspid open above this
_SV_OPEN_XI_THRESH = 0.5   # aortic/pulmonary open above this


def _bool_edges(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (rising_indices, falling_indices) into *mask* after transitions."""
    if mask.size < 2:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    d = np.diff(mask.astype(np.int8))
    rise = np.where(d == 1)[0] + 1
    fall = np.where(d == -1)[0] + 1
    return rise.astype(np.int64), fall.astype(np.int64)


def _first_index_at_or_after(indices: np.ndarray, min_idx: int) -> Optional[int]:
    if indices.size == 0:
        return None
    valid = indices[indices >= min_idx]
    if valid.size == 0:
        return None
    return int(valid[0])


def _wrap_interval(delta: float, t_cycle: float) -> float:
    if delta < 0.0 and t_cycle > NUMERIC_EPS:
        delta += t_cycle
    return float(delta)


def _intervals_from_valve_masks(
    t_c: np.ndarray,
    mitral_open: np.ndarray,
    aortic_open: np.ndarray,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Compute ICT, ET, IRT (seconds) and MPI from boolean open masks on one cycle.

    Landmarks (in order): mitral close, aortic open, aortic close, mitral open.
    """
    if t_c.size < 4:
        return None
    t_cycle = float(t_c[-1] - t_c[0])
    if t_cycle <= NUMERIC_EPS:
        return None

    mi_rise, mi_fall = _bool_edges(mitral_open)
    ao_rise, ao_fall = _bool_edges(aortic_open)

    mi_close = _first_index_at_or_after(mi_fall, 0)
    if mi_close is None:
        return None
    ao_open = _first_index_at_or_after(ao_rise, mi_close)
    if ao_open is None:
        return None
    ao_close = _first_index_at_or_after(ao_fall, ao_open)
    if ao_close is None:
        return None

    mi_open = _first_index_at_or_after(mi_rise, ao_close)
    if mi_open is None:
        # Mitral often re-opens just after the sampled cycle end when the mask is
        # aligned to [t_end - T, t_end]. Treat the first rise before mitral close
        # as the wrapped opening of the next beat.
        if mi_rise.size == 0:
            return None
        wrapped_open = int(mi_rise[0])
        if wrapped_open >= mi_close:
            return None
        ict = _wrap_interval(float(t_c[ao_open] - t_c[mi_close]), t_cycle)
        et = _wrap_interval(float(t_c[ao_close] - t_c[ao_open]), t_cycle)
        irt = float((t_c[-1] - t_c[ao_close]) + (t_c[wrapped_open] - t_c[0]))
    else:
        ict = _wrap_interval(float(t_c[ao_open] - t_c[mi_close]), t_cycle)
        et = _wrap_interval(float(t_c[ao_close] - t_c[ao_open]), t_cycle)
        irt = _wrap_interval(float(t_c[mi_open] - t_c[ao_close]), t_cycle)

    if et <= NUMERIC_EPS:
        return None
    mpi = (ict + irt) / et
    return ict, et, irt, mpi


def compute_cardiac_time_intervals(
    t: np.ndarray,
    cycle_mask: np.ndarray,
    av_xi: Optional[np.ndarray] = None,
    sv_xi: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Extract ICT, ET, IRT (seconds) and MPI for one ventricle over *cycle_mask*.

    Uses valve opening state ``xi`` only (AV chamber = mitral/tricuspid,
    SV chamber = aortic/pulmonary). This is the ground-truth mechanical
    landmark path for lumped-parameter models.
    """
    nan_out: Dict[str, Any] = {
        'ICT': float('nan'),
        'ET': float('nan'),
        'IRT': float('nan'),
        'MPI': float('nan'),
        'valid': False,
        'method': None,
    }
    if cycle_mask.sum() < 4 or av_xi is None or sv_xi is None:
        return nan_out

    t_c = np.asarray(t, dtype=np.float64)[cycle_mask]
    av_x = np.asarray(av_xi, dtype=np.float64)
    sv_x = np.asarray(sv_xi, dtype=np.float64)
    n_use = min(t_c.size, av_x[cycle_mask].size, sv_x[cycle_mask].size)
    if n_use < 4:
        return nan_out

    av_c = av_x[cycle_mask][:n_use]
    sv_c = sv_x[cycle_mask][:n_use]
    t_use = t_c[:n_use]
    mitral_open = av_c > _AV_OPEN_XI_THRESH
    aortic_open = sv_c > _SV_OPEN_XI_THRESH
    xi_result = _intervals_from_valve_masks(t_use, mitral_open, aortic_open)
    if xi_result is None:
        return nan_out

    ict, et, irt, mpi = xi_result
    return {
        'ICT': float(ict),
        'ET': float(et),
        'IRT': float(irt),
        'MPI': float(mpi),
        'valid': True,
        'method': 'xi',
    }


def compute_cardiac_time_intervals_from_model(
    model,
    t: np.ndarray,
    cycle_mask: np.ndarray,
    av_chamber: str,
    sv_chamber: str,
) -> Dict[str, Any]:
    """Read valve-state ``xi`` from *model* and extract one ventricle's timings."""
    av_xi = sv_xi = None
    try:
        av_xi = np.asarray(model.getVariable(av_chamber, 'xi'), dtype=np.float64)
        sv_xi = np.asarray(model.getVariable(sv_chamber, 'xi'), dtype=np.float64)
    except Exception:
        pass
    return compute_cardiac_time_intervals(
        t,
        cycle_mask,
        av_xi=av_xi,
        sv_xi=sv_xi,
    )


# ---------------------------------------------------------------------------
# Output extraction from a ModelSolver instance
# ---------------------------------------------------------------------------

#: Component/variable names for the 8 main flow structures
_FLOW_STRUCTURES: Dict[str, Tuple[str, str]] = {
    'AoV': ('Bif_LVin_AA1out_Coronary_2out', 'Qo1'),
    # Use RV outflow (before PA/DA split) as pulmonary-valve signal.
    'PV':  ('Bif_PAin_LUNG1out_DA2out',      'Qo1'),
    'MV':  ('LA',                              'Qo'),
    'TV':  ('RA',                              'Qo'),
    'AoI': ('AI_RCL',                          'Qo'),
    'AO':  ('AO2_RCL',                          'Qo'),
    'DA':  ('Bif_PAin_LUNG1out_DA2out',        'Qo2'),
    'UA':  ('UA_RC',                           'Qo'),
    'DV':  ('Bif_UVin_DV1out_HE2out',          'Qo1'),
}


def extract_model_outputs(model) -> Dict[str, float]:
    """
    Extract all clinical output metrics directly from a libcellmlSolver ModelSolver.

    Uses only model.getVariable() / model.getConstant() / model.t from the
    libcellmlSolver package — no SA dependency.

    Produces the same key set as ModelInterface.extract_outputs():
    PI_* and Qo_mean_* for 8 structures + MCA, CPR, SV/CO, E/A, AoI
      integrals, DV metrics, PSV/EDV/RI, MPI.
    """
    try:
        T = float(model.getConstant('Parameters', 'T'))
    except Exception:
        T = 0.43

    t = np.asarray(model.t)
    outputs: Dict[str, float] = {}

    # ── PI and mean flow for all 8 structures ────────────────────────────
    signals: Dict[str, np.ndarray] = {}
    for name, (comp, var) in _FLOW_STRUCTURES.items():
        try:
            sig = np.asarray(model.getVariable(comp, var))
            signals[name] = sig
            pi, mean = _compute_pi(sig, t, T)
            outputs[f'PI_{name}']      = pi
            outputs[f'Qo_mean_{name}'] = mean
        except Exception:
            signals[name] = np.array([])
            outputs[f'PI_{name}']      = float('nan')
            outputs[f'Qo_mean_{name}'] = float('nan')

    # ── MCA (estimated from internal carotid flows) ───────────────────────
    try:
        Q_L = np.asarray(model.getVariable('ICaroAL_RCL', 'Qo'))
        Q_R = np.asarray(model.getVariable('ICaroAR_RCL', 'Qo'))
        mca = 0.75 * (Q_L + Q_R) * 0.743
    except Exception:
        mca = np.array([])

    if mca.size > 0:
        pi_mca, mean_mca = _compute_pi(mca, t, T)
        outputs['PI_MCA']      = pi_mca
        outputs['Qo_mean_MCA'] = mean_mca
    else:
        outputs['PI_MCA']      = float('nan')
        outputs['Qo_mean_MCA'] = float('nan')

    # ── CPR ───────────────────────────────────────────────────────────────
    pi_ua_v  = outputs.get('PI_UA',  float('nan'))
    pi_mca_v = outputs.get('PI_MCA', float('nan'))
    if not (np.isnan(pi_ua_v) or np.isnan(pi_mca_v)) and pi_ua_v > 1e-9:
        outputs['CPR'] = pi_mca_v / pi_ua_v
    else:
        outputs['CPR'] = float('nan')

    # ── Per-cycle metrics ─────────────────────────────────────────────────
    cmask = _last_cycle_mask(t, T)
    if cmask.sum() >= 4:
        # SV / CO
        for vent, sn in (('LV', 'AoV'), ('RV', 'PV')):
            sig = signals.get(sn, np.array([]))
            sv, co = (_compute_sv_co(sig, t, cmask, T) if sig.size > 0
                      else (float('nan'), float('nan')))
            outputs[f'SV_{vent}'] = sv
            outputs[f'CO_{vent}'] = co

        # E/A ratios (MV and TV)
        for valve in ('MV', 'TV'):
            sig = signals.get(valve, np.array([]))
            if sig.size > 0:
                e, a, ea = _compute_ea(sig, t, cmask)
                outputs[f'E_peak_{valve}'] = e
                outputs[f'A_peak_{valve}'] = a
                outputs[f'E_A_{valve}']    = ea
            else:
                outputs[f'E_peak_{valve}'] = outputs[f'A_peak_{valve}'] = outputs[f'E_A_{valve}'] = float('nan')

        # Aortic isthmus integrals + IFI
        aoi_sig = signals.get('AoI', np.array([]))
        aov_sig = signals.get('AoV', np.array([]))
        if aoi_sig.size > 0:
            sys_i, dias_i, ifi = _compute_ai_integrals(aoi_sig, aov_sig, t, cmask)
            outputs['AoI_sys_integral']  = sys_i
            outputs['AoI_dias_integral'] = dias_i
            outputs['AoI_IFI']           = ifi
            aoi_psv, _, aoi_ri = _compute_psv_edv_ri(aoi_sig, t, cmask)
            outputs['PSV_AoI'] = aoi_psv
            outputs['RI_AoI'] = aoi_ri
        else:
            outputs['AoI_sys_integral'] = outputs['AoI_dias_integral'] = outputs['AoI_IFI'] = float('nan')
            outputs['PSV_AoI'] = outputs['RI_AoI'] = float('nan')

        # Ductus venosus metrics
        dv_sig = signals.get('DV', np.array([]))
        if dv_sig.size > 0:
            dv_metrics = _compute_dv_metrics(dv_sig, t, cmask)
            outputs.update(dv_metrics)
        else:
            outputs.update({k: float('nan') for k in ('DV_S_peak', 'DV_D_peak', 'DV_a_wave', 'DV_PIv', 'DV_a_wave_reversed')})

        # PSV / EDV / RI
        ua_sig = signals.get('UA', np.array([]))
        if ua_sig.size > 0:
            outputs['PSV_UA'], outputs['EDV_UA'], outputs['RI_UA'] = _compute_psv_edv_ri(ua_sig, t, cmask)
        else:
            outputs['PSV_UA'] = outputs['EDV_UA'] = outputs['RI_UA'] = float('nan')

        if mca.size > 0:
            outputs['PSV_MCA'], outputs['EDV_MCA'], outputs['RI_MCA'] = _compute_psv_edv_ri(mca, t, cmask)
        else:
            outputs['PSV_MCA'] = outputs['EDV_MCA'] = outputs['RI_MCA'] = float('nan')

        ao_sig = signals.get('AO', np.array([]))
        if ao_sig.size > 0:
            outputs['PSV_AO'], outputs['EDV_AO'], outputs['RI_AO'] = _compute_psv_edv_ri(ao_sig, t, cmask)
        else:
            outputs['PSV_AO'] = outputs['EDV_AO'] = outputs['RI_AO'] = float('nan')

        # Cardiac time intervals (Tei index components) — valve xi only
        lv_timing = compute_cardiac_time_intervals_from_model(
            model, t, cmask, 'LA', 'LV',
        )
        rv_timing = compute_cardiac_time_intervals_from_model(
            model, t, cmask, 'RA', 'RV',
        )
        for prefix, timing in (('LV', lv_timing), ('RV', rv_timing)):
            for key in ('ICT', 'ET', 'IRT', 'MPI'):
                outputs[f'{key}_{prefix}'] = float(timing.get(key, float('nan')))
            outputs[f'cardiac_timing_method_{prefix}'] = timing.get('method')
    else:
        for k in (
            'SV_LV', 'CO_LV', 'SV_RV', 'CO_RV',
            'E_peak_MV', 'A_peak_MV', 'E_A_MV',
            'E_peak_TV', 'A_peak_TV', 'E_A_TV',
            'AoI_sys_integral', 'AoI_dias_integral', 'AoI_IFI',
            'DV_S_peak', 'DV_D_peak', 'DV_a_wave', 'DV_PIv', 'DV_a_wave_reversed', 'PSV_AoI', 'RI_AoI',
            'PSV_AO', 'EDV_AO', 'RI_AO',
            'PSV_UA', 'EDV_UA', 'RI_UA', 'PSV_MCA', 'EDV_MCA', 'RI_MCA',
            'ICT_LV', 'ET_LV', 'IRT_LV', 'MPI_LV',
            'ICT_RV', 'ET_RV', 'IRT_RV', 'MPI_RV',
        ):
            outputs[k] = float('nan')

    return outputs


# ---------------------------------------------------------------------------
# Thin wrapper around libcellmlSolver — exposes the same interface used by
# run_optimization() and objective_function() (replaces ModelInterface).
# ---------------------------------------------------------------------------

class _CellMLModel:
    """
    Wraps libcellmlSolver.LibcellMLWrapper + ModelSolver, providing the same
    interface as SA.model_interface.ModelInterface used by the
    optimization code.

    Attributes
    ----------
    model_path, include_dir, lib_dir : str
        Paths consumed directly by libcellmlSolver during model compilation.
    model : libcellmlSolver.model.ModelSolver | None
        Available after load_model().
    """

    def __init__(
        self,
        model_path: str,
        include_dir: str,
        lib_dir: str,
        suppress_solver_stderr: bool = True,
    ):
        self.model_path  = model_path
        self.include_dir = include_dir
        self.lib_dir     = lib_dir
        self.suppress_solver_stderr = bool(suppress_solver_stderr)
        self.model = None  # populated by load_model()

    @contextlib.contextmanager
    def _solver_stderr_guard(self):
        if not self.suppress_solver_stderr:
            yield
            return

        saved_stderr_fd = None
        devnull_fd = None
        try:
            saved_stderr_fd = os.dup(2)
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, 2)
            yield
        finally:
            if saved_stderr_fd is not None:
                try:
                    os.dup2(saved_stderr_fd, 2)
                except Exception:
                    pass
                try:
                    os.close(saved_stderr_fd)
                except Exception:
                    pass
            if devnull_fd is not None:
                try:
                    os.close(devnull_fd)
                except Exception:
                    pass

    def load_model(self) -> None:
        """Compile CellML → shared library and initialise ModelSolver."""
        from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper
        from libcellmlSolver.model import ModelSolver

        logger.info(f'  Model path   : {self.model_path}')
        logger.info(f'  SUNDIALS inc : {self.include_dir}')
        logger.info(f'  SUNDIALS lib : {self.lib_dir}')

        # Ensure the runtime loader can find SUNDIALS from the configured path.
        for env_var in ('DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH', 'LD_LIBRARY_PATH'):
            _prepend_env_path(env_var, self.lib_dir)

        wrapper = LibcellMLWrapper.createFromCellML(
            self.model_path,
            sundials_include_path=self.include_dir,
            sundials_lib_path=self.lib_dir,
        )
        self.model = ModelSolver(wrapper=wrapper)

        # Monkey-patch resetStatesAndConstants to always apply gestational scaling
        original_reset = self.model.resetStatesAndConstants
        def reset_and_scale():
            original_reset()
            ga = globals().get('PATIENT_GA', 36)
            efw = globals().get('PATIENT_EFW', float('nan'))
            import sys
            from pathlib import Path
            opt_dir = Path(__file__).resolve().parent
            if str(opt_dir) not in sys.path:
                sys.path.insert(0, str(opt_dir))
            from scaling import apply_full_scaling
            apply_full_scaling(self.model, ga, weight_g=efw if np.isfinite(float(efw)) else None)

        self.model.resetStatesAndConstants = reset_and_scale
        reset_and_scale()

    def run_simulation(self, t_final: float = 15.0, timeout_s: int = 40) -> bool:
        """Run model to *t_final* seconds. Returns True on success."""
        def _on_timeout(signum, frame):
            raise TimeoutError(f'simulation exceeded {timeout_s}s')

        old_handler = signal_mod.getsignal(signal_mod.SIGALRM)
        try:
            # ModelSolver keeps previous time points in ``model.t`` across
            # resetStatesAndConstants(); clear it to avoid interpolation requests
            # at stale times from earlier solves.
            if hasattr(self.model, 't'):
                try:
                    self.model.t = []
                except Exception:
                    pass

            signal_mod.signal(signal_mod.SIGALRM, _on_timeout)
            signal_mod.alarm(timeout_s)
            with self._solver_stderr_guard():
                self.model.solve(tFinal=t_final)
            return True
        except Exception as exc:
            logger.warning(f'Simulation failed: {exc}')
            return False
        finally:
            try:
                signal_mod.alarm(0)
                signal_mod.signal(signal_mod.SIGALRM, old_handler)
            except Exception:
                pass

    def set_parameters(self, param_dict: Dict[str, float]) -> None:
        """Set model constants/states from a ``{Component.Variable: value}`` dict."""
        for pname, val in param_dict.items():
            parts = pname.split('.')
            if len(parts) == 2:
                try:
                    self.model.setConstantOrState0(parts[0], parts[1], val)
                except Exception as exc:
                    logger.warning(f'Could not set {pname} = {val}: {exc}')

    def get_nominal_values(self, param_names: List[str]) -> Dict[str, float]:
        """Return ``{param_name: value}`` from the current model constants."""
        values: Dict[str, float] = {}
        failed: List[str] = []
        for pname in param_names:
            parts = pname.split('.')
            if len(parts) != 2:
                failed.append(pname)
                continue
            try:
                val = float(self.model.getConstant(parts[0], parts[1]))
                if np.isnan(val) or np.isinf(val):
                    raise ValueError(f'NaN/Inf: {val}')
                values[pname] = val
            except Exception as exc:
                failed.append(pname)
                logger.error(f'Cannot read nominal value for {pname}: {exc}')
        if failed:
            raise RuntimeError(
                f'Cannot retrieve nominal values for: {failed}. '
                'Verify parameter names and model state.'
            )
        return values

    def extract_outputs(self) -> Dict[str, float]:
        """Compute all clinical output metrics from the last simulation."""
        return extract_model_outputs(self.model)




# ---------------------------------------------------------------------------
# Optimization parameters
#
# Selection: 12 parameters by Sobol total-effect index (ST) across the retained
# Doppler output set used for this reduced optimization.
# from SA/results_morris_then_sobol/.
#
# Bounds:
#   Placenta  (Rplac, Rplac_prox, Rua): +100% / -30%
#   Brain     (R_*_br, C_*_br)        : +/-30%
#   Pulmonary (Rpa)                    : +100% / -30%
#   Lung/Hepatic (Rlung, Rha)         : +50% / -30%
#   Geometry  (Bisthm, BdAoA)         : +/-30%
#
# Sobol ST values (used for sensitivity-weighted regularization).
# These are retained from the broader screening data and used only to weight
# parameter movement, not to define the active optimization targets.
# ---------------------------------------------------------------------------
DEFAULT_OPT_PARAM_NAMES = [
    # Placental / umbilical
    'Parameters.Rplac',
    'Parameters.Rplac_prox',
    'Parameters.Rua',
    # Cerebral (L/R symmetric pairs)
    'Parameters.R_L_br',
    'Parameters.R_R_br',
    'Parameters.C_L_br',
    'Parameters.C_R_br',
    # Pulmonary
    'Parameters.Rpa',
    'Parameters.Rlung',
]

DEFAULT_OPT_PARAM_BOUNDS_MULT = {
    'Parameters.Rplac':      (0.70, 2.00),  # +100%/-30%: high pathological range
    'Parameters.Rplac_prox': (0.70, 2.00),  # +100%/-30%: high pathological range
    'Parameters.Rua':        (0.70, 2.00),  # +100%/-30%: umbilical artery resistance
    'Parameters.R_L_br':     (0.70, 1.30),  # +/-30%: brain autoregulation limits
    'Parameters.R_R_br':     (0.70, 1.30),  # +/-30%: brain autoregulation limits
    'Parameters.C_L_br':     (0.70, 1.30),  # +/-30%: brain compliance
    'Parameters.C_R_br':     (0.70, 1.30),  # +/-30%: brain compliance
    'Parameters.Rpa':        (0.70, 2.00),  # +100%/-30%: pulmonary resistance
    'Parameters.Rlung':      (0.70, 1.50),  # +50%/-30%: lung resistance
}

# Sobol total-effect index (ST) per parameter — max over 9 target outputs
# Source: results_morris_then_sobol/sobol_stats_*.csv
SOBOL_MAX_ST = {
    'Parameters.Rplac':      0.3417,
    'Parameters.Rplac_prox': 0.3617,
    'Parameters.Rua':        0.1770,
    'Parameters.R_L_br':     0.1548,
    'Parameters.R_R_br':     0.1548,
    'Parameters.C_L_br':     0.1258,
    'Parameters.C_R_br':     0.1392,
    'Parameters.Rpa':        0.2623,
    'Parameters.Rlung':      0.0872,
}

# Objective weights for the nine target metrics
OBJECTIVE_WEIGHTS = {
    'PI_UA':   1.0,
    'PI_MCA':  1.0,
    'CPR':     1.0,
    'PI_DA':   1.0,
    'PI_DV':   1.0,
}

# Fallback ST used when a parameter is not present in Sobol screening tables.
SOBOL_ST_FALLBACK = 0.1

NUMERIC_EPS = 1e-12
MIN_AMPLITUDE_THRESHOLD = 1e-6
MIN_BASELINE_SV_THRESHOLD = 1e-6
# Physiological defaults for blood properties (used for post-optimization
# Womersley calculation when explicit model constants are not available).
# In formulas below: capital L = inertance/inductance parameter, lowercase l =
# geometric vessel length.
DEFAULT_BLOOD_DENSITY_KG_M3 = 1060.0
DEFAULT_BLOOD_VISCOSITY_PA_S = 0.004


def get_sobol_st(param_name: str, sobol_map: Dict[str, float]) -> float:
    """Return Sobol ST for a parameter, with repository-wide fallback."""
    return sobol_map.get(param_name, SOBOL_ST_FALLBACK)

# Heart chambers where sarcomere length is tracked
SARC_CHAMBERS = ['LV', 'RV', 'LA', 'RA']

# Fallback dead-band when baseline Lsc std is degenerate (e.g. perfectly
# periodic signal with std ≈ 0).  Expressed as a fraction of Lscini_nominal.
FALLBACK_DEAD_BAND_FRACTION = 0.03   # 3% of Lscini


# ---------------------------------------------------------------------------
# Utility: map normalized [0,1] → absolute parameter values
# ---------------------------------------------------------------------------

from scaling import normalized_to_absolute


def get_optimization_parameter_setup() -> Tuple[List[str], Dict[str, Tuple[float, float]]]:
    """Build the default optimization parameter list and bounds."""
    return list(DEFAULT_OPT_PARAM_NAMES), dict(DEFAULT_OPT_PARAM_BOUNDS_MULT)


# ---------------------------------------------------------------------------
# Sarcomere regularization
# ---------------------------------------------------------------------------

def extract_mean_lsc(interface, t_arr: np.ndarray, T_cardiac: float) -> Dict[str, float]:
    """
    Return the mean contractile element length (Lsc) over the last cardiac cycle
    for each chamber.

    Returns an empty dict if extraction fails.
    """
    mask = t_arr >= (t_arr[-1] - T_cardiac)
    result = {}
    for ch in SARC_CHAMBERS:
        try:
            lsc = np.asarray(interface.model.getVariable(ch, 'Lsc'))
            if lsc.size > 0 and mask.sum() > 0:
                result[ch] = float(np.mean(lsc[mask]))
        except Exception:
            pass
    return result


def compute_lsc_baseline_stats(
    interface,
    t_arr: np.ndarray,
    T_cardiac: float,
) -> Dict[str, float]:
    """
    Compute mean and std of Lsc over the last cardiac cycle for each chamber
    in the *current* (baseline) simulation.

    Returns dict: {chamber: {'mean': ..., 'std': ..., 'amp': ...}}
    """
    mask = t_arr >= (t_arr[-1] - T_cardiac)
    stats = {}
    for ch in SARC_CHAMBERS:
        try:
            lsc = np.asarray(interface.model.getVariable(ch, 'Lsc'))
            if lsc.size > 0 and mask.sum() > 0:
                win = lsc[mask]
                stats[ch] = {
                    'mean': float(np.mean(win)),
                    'std': float(np.std(win)),
                    'amp': float(np.max(win) - np.min(win)),
                }
        except Exception:
            pass
    return stats


def compute_sarcomere_penalty(
    interface,
    t_arr: np.ndarray,
    T_cardiac: float,
    baseline_lsc_stats: Dict[str, Dict[str, float]],
    Lscini_nominal: float,
    sarc_band_factor: float = 2.0,
) -> float:
    """
    Sarcomere drift penalty with automatic dead-band.

    The dead-band per chamber is derived from the *baseline* simulation:
        dead_band_ch = sarc_band_factor × σ_Lsc_baseline_ch

    Only drift *beyond* the dead-band is penalised (squared relative excess).
    This allows normal Frank-Starling adaptation while preventing the optimizer
    from shifting the cardiac operating point into an unrealistic regime.

    Parameters
    ----------
    interface : ModelInterface
        Model (already simulated with candidate parameters).
    t_arr : np.ndarray
        Time array of the current simulation.
    T_cardiac : float
        Cardiac cycle period (s) of the current simulation.
    baseline_lsc_stats : dict
        {chamber: {'mean': float, 'std': float, 'amp': float}} from baseline simulation.
    Lscini_nominal : float
        Nominal Lscini constant from Parameters.cellml (reference point).
    sarc_band_factor : float
        Dead-band = this factor × baseline Lsc std.  Default 2.0 (2σ).

    Returns
    -------
    float
        Penalty ≥ 0 (unweighted; multiply by λ_sarc in caller).
    """
    current_means = extract_mean_lsc(interface, t_arr, T_cardiac)
    if not current_means or not baseline_lsc_stats:
        return 0.0

    penalty = 0.0
    n_valid = 0

    for ch in SARC_CHAMBERS:
        if ch not in current_means or ch not in baseline_lsc_stats:
            continue

        mean_current = current_means[ch]
        mean_baseline = baseline_lsc_stats[ch]['mean']
        std_baseline  = baseline_lsc_stats[ch]['std']

        # Automatic dead-band: sarc_band_factor × baseline std.
        # Fall back to FALLBACK_DEAD_BAND_FRACTION × Lscini if std is degenerate
        # (e.g. perfectly periodic signal).
        dead_band = sarc_band_factor * std_baseline
        if dead_band < MIN_AMPLITUDE_THRESHOLD:
            dead_band = FALLBACK_DEAD_BAND_FRACTION * Lscini_nominal

        drift = abs(mean_current - mean_baseline)
        excess = max(0.0, drift - dead_band)
        rel_excess = excess / Lscini_nominal   # normalise by reference length
        penalty += rel_excess ** 2
        n_valid += 1

        # Deformation conservation: preserve Lsc oscillation amplitude.
        try:
            lsc = np.asarray(interface.model.getVariable(ch, 'Lsc'))
            mask = t_arr >= (t_arr[-1] - T_cardiac)
            if lsc.size > 0 and mask.sum() > 0:
                amp_current = float(np.max(lsc[mask]) - np.min(lsc[mask]))
                amp_baseline = float(baseline_lsc_stats[ch].get('amp', float('nan')))
                if amp_baseline > MIN_AMPLITUDE_THRESHOLD and not np.isnan(amp_baseline):
                    rel_amp_change = (amp_current - amp_baseline) / amp_baseline
                    penalty += rel_amp_change ** 2
                    n_valid += 1
        except Exception:
            pass

    return penalty / n_valid if n_valid > 0 else 0.0


# ---------------------------------------------------------------------------
# Sensitivity-weighted L2 regularization
# ---------------------------------------------------------------------------

def compute_sensitivity_weighted_reg(
    x_norm: np.ndarray,
    x_center_norm: np.ndarray,
    param_names: List[str],
    sobol_max_st: Dict[str, float],
) -> float:
    """
    Sensitivity-weighted L2 penalty on parameter deviations from center (nominal).

    Weight per parameter = (1 - max_ST_i), so:
      - High-sensitivity params (ST close to 1) → weight ≈ 0 (nearly free to change)
      - Low-sensitivity params  (ST close to 0) → weight ≈ 1 (penalised more)

    For these selected parameters, ST is typically in the 0.09-0.40 range,
    so weights are typically in the 0.60-0.91 range.
    This provides a mild bias towards smaller changes for less influential params.

    Returns
    -------
    float
        Unweighted penalty; multiply by λ_reg in caller.
    """
    penalty = 0.0
    for i, pname in enumerate(param_names):
        st = get_sobol_st(pname, sobol_max_st)
        w = 1.0 - st                          # higher weight for lower sensitivity
        delta = x_norm[i] - x_center_norm[i]  # deviation in [0,1] space
        penalty += w * delta ** 2
    return penalty / len(param_names)


# ---------------------------------------------------------------------------
# Brain symmetry constraint
# ---------------------------------------------------------------------------

def compute_brain_symmetry_penalty(
    abs_values: np.ndarray,
    param_names: List[str],
) -> float:
    """
    Penalize asymmetry between left and right brain vascular parameters.
    
    Encourages symmetry by penalizing the relative difference between:
      - R_L_br vs R_R_br  (left/right brain resistance)
      - C_L_br vs C_R_br  (left/right brain compliance)
    
    Uses relative error so that the penalty is scale-invariant:
      penalty = ((val_right - val_left) / val_left)^2
    
    Parameters
    ----------
    abs_values : np.ndarray
        Absolute parameter values in the same order as param_names.
    param_names : List[str]
        Parameter names (e.g., ['Parameters.Rplac', 'Parameters.R_L_br', ...]).
    
    Returns
    -------
    float
        Penalty ≥ 0 (unweighted; multiply by λ_brain in caller).
    """
    param_dict = dict(zip(param_names, abs_values))
    
    r_l = param_dict.get('Parameters.R_L_br', None)
    r_r = param_dict.get('Parameters.R_R_br', None)
    c_l = param_dict.get('Parameters.C_L_br', None)
    c_r = param_dict.get('Parameters.C_R_br', None)
    
    penalty = 0.0
    n_terms = 0
    
    # Resistance asymmetry
    if r_l is not None and r_r is not None and r_l > 1e-9:
        rel_diff_r = (r_r - r_l) / r_l
        penalty += rel_diff_r ** 2
        n_terms += 1
    
    # Compliance asymmetry
    if c_l is not None and c_r is not None and c_l > 1e-9:
        rel_diff_c = (c_r - c_l) / c_l
        penalty += rel_diff_c ** 2
        n_terms += 1
    
    return penalty / n_terms if n_terms > 0 else 0.0


# ---------------------------------------------------------------------------
# GA-scaled parameter regularization
# ---------------------------------------------------------------------------

def compute_ga_scaling_weight(
    ga_weeks: float,
    ga_ref: float = 36.0,
    sigma_ga: float = 5.0,
) -> float:
    """
    Compute the gestational-age-based weight for the GA parameter penalty.

    The scaling rules in ``scaling_mireia/scaling.py`` are derived for the
    reference GA of 36 weeks.  The further the patient GA deviates from the
    reference, the larger the potential error in the allometric extrapolation,
    and therefore the less reliable the scaled nominal values are as an
    optimization anchor.

    This function returns a weight in ``(0, 1]`` that is maximum (1.0) when
    ``ga_weeks == ga_ref`` and decreases exponentially as the deviation grows.

    Parameters
    ----------
    ga_weeks : float
        Patient gestational age in weeks.
    ga_ref : float
        Reference GA (model baseline). Default: 36.0 weeks.
    sigma_ga : float
        Exponential decay length in weeks.  The weight drops by a factor of
        ``1/e ≈ 0.37`` for each ``sigma_ga`` weeks of deviation.
        Default: 5.0 weeks (weight ≈ 0.82 at 1 week deviation,
        ≈ 0.14 at 10 weeks deviation).

    Returns
    -------
    float
        Weight in ``(0, 1]``.
    """
    return float(np.exp(-abs(ga_weeks - ga_ref) / sigma_ga))


def compute_ga_param_penalty(
    x_norm: np.ndarray,
    x_center_norm: np.ndarray,
) -> float:
    """
    Penalize deviation of optimized parameters from their GA-scaled nominal values.

    The GA-scaled nominal values correspond to ``x_center_norm`` (the centre of
    the normalized ``[0, 1]`` search space).  This function returns the mean
    squared deviation from that centre, treating all parameters equally.

    The overall constraint weight is GA-dependent and applied by the caller via
    ``lambda_ga * compute_ga_scaling_weight(ga_weeks) * compute_ga_param_penalty(...)``.

    Parameters
    ----------
    x_norm : np.ndarray
        Current candidate in normalized ``[0, 1]^n`` space.
    x_center_norm : np.ndarray
        Centre of the search space (corresponds to the GA-scaled nominal values).

    Returns
    -------
    float
        Mean squared deviation from the GA-scaled nominal centre (≥ 0).
    """
    n = len(x_norm)
    if n == 0:
        return 0.0
    return float(np.sum((x_norm - x_center_norm) ** 2) / n)


def _get_parameter_value_from_final_or_model(
    interface,
    final_parameters: Dict[str, float],
    parameter_name: Optional[str],
) -> Optional[float]:
    """Read a Parameters.* value from the optimized dict first, then model constants."""
    if not parameter_name:
        return None

    if parameter_name in final_parameters:
        try:
            val = float(final_parameters[parameter_name])
            if np.isfinite(val):
                return val
        except Exception:
            pass

    try:
        _, short_name = parameter_name.split('.', 1)
        val = float(interface.model.getConstant('Parameters', short_name))
        if np.isfinite(val):
            return val
    except Exception:
        return None
    return None


def compute_post_optimization_womersley(
    interface,
    final_parameters: Dict[str, float],
    optimized_parameter_names: List[str],
    rho_kg_m3: float = DEFAULT_BLOOD_DENSITY_KG_M3,
    mu_pa_s: float = DEFAULT_BLOOD_VISCOSITY_PA_S,
) -> Dict[str, Any]:
    """
    Compute post-optimization Womersley numbers for key compartments.

    Notation:
      - Capital ``L``: inertance/inductance parameter.
      - Lowercase ``l``: geometric vessel length.

    Radius selection priority:
      1) Explicit radius parameter (if available in a given compartment definition)
      2) Combined R-L relation: r = sqrt(8 * mu * L / (rho * R))
      3) R-only Poiseuille with explicit length: r = (8 * mu * l / (pi * R))^(1/4)
      4) L-only inertance with explicit length: r = sqrt(rho * l / (pi * L))

    Mapping in this implementation:
      - ``L_param`` corresponds to inductance (capital L).
      - ``length_param`` corresponds to geometric length (lowercase l).
    """
    try:
        T = float(interface.model.getConstant('Parameters', 'T'))
    except Exception:
        T = float('nan')

    omega = (2.0 * np.pi / T) if np.isfinite(T) and T > NUMERIC_EPS else float('nan')
    hr_bpm = (60.0 / T) if np.isfinite(T) and T > NUMERIC_EPS else float('nan')

    optimized_set = set(optimized_parameter_names)
    compartments = [
        {
            'name': 'Aorta_Isthmus',
            'radius_param': None,
            'R_param': 'Parameters.Risthm',
            'L_param': 'Parameters.Listhm',
            'length_param': None,
        },
        {
            'name': 'Umbilical_Artery',
            'radius_param': None,
            'R_param': 'Parameters.Rua',
            'L_param': None,
            'length_param': None,
        },
        {
            'name': 'Cerebral_Left',
            'radius_param': None,
            'R_param': 'Parameters.R_L_br',
            'L_param': None,
            'length_param': None,
        },
        {
            'name': 'Cerebral_Right',
            'radius_param': None,
            'R_param': 'Parameters.R_R_br',
            'L_param': None,
            'length_param': None,
        },
        {
            'name': 'Pulmonary_Artery',
            'radius_param': None,
            'R_param': 'Parameters.Rpa',
            'L_param': 'Parameters.Lpa',
            'length_param': None,
        },
    ]

    entries: List[Dict[str, Any]] = []
    for comp in compartments:
        radius_param = comp.get('radius_param')
        r_param = comp.get('R_param')
        l_param = comp.get('L_param')
        length_param = comp.get('length_param')

        radius_value = _get_parameter_value_from_final_or_model(interface, final_parameters, radius_param)
        r_value = _get_parameter_value_from_final_or_model(interface, final_parameters, r_param)
        inductance_value = _get_parameter_value_from_final_or_model(interface, final_parameters, l_param)
        length_value = _get_parameter_value_from_final_or_model(interface, final_parameters, length_param)

        touched = any(
            p in optimized_set
            for p in (radius_param, r_param, l_param)
            if p is not None
        )

        r_eff = None
        radius_method = None

        if radius_value is not None and radius_value > NUMERIC_EPS:
            r_eff = float(radius_value)
            radius_method = 'direct_radius_parameter'
        elif (
            r_value is not None and r_value > NUMERIC_EPS
            and inductance_value is not None and inductance_value > NUMERIC_EPS
            and rho_kg_m3 > NUMERIC_EPS
            and mu_pa_s > NUMERIC_EPS
        ):
            r_eff = float(np.sqrt((8.0 * mu_pa_s * inductance_value) / (rho_kg_m3 * r_value)))
            radius_method = 'combined_RL_relation'
        elif (
            r_value is not None and r_value > NUMERIC_EPS
            and length_value is not None and length_value > NUMERIC_EPS
            and mu_pa_s > NUMERIC_EPS
        ):
            r_eff = float((8.0 * mu_pa_s * length_value / (np.pi * r_value)) ** 0.25)
            radius_method = 'poiseuille_with_length'
        elif (
            inductance_value is not None and inductance_value > NUMERIC_EPS
            and length_value is not None and length_value > NUMERIC_EPS
            and rho_kg_m3 > NUMERIC_EPS
        ):
            r_eff = float(np.sqrt((rho_kg_m3 * length_value) / (np.pi * inductance_value)))
            radius_method = 'inertance_with_length'

        alpha = None
        if (
            r_eff is not None and r_eff > NUMERIC_EPS
            and np.isfinite(omega)
            and omega > NUMERIC_EPS
            and rho_kg_m3 > NUMERIC_EPS
            and mu_pa_s > NUMERIC_EPS
        ):
            alpha = float(r_eff * np.sqrt((omega * rho_kg_m3) / mu_pa_s))

        entries.append({
            'name': comp['name'],
            'touched_by_optimizer': bool(touched),
            'radius_param': radius_param,
            'resistance_param': r_param,
            'inductance_param': l_param,
            'length_param': length_param,
            'radius_effective_m': r_eff,
            'radius_method': radius_method,
            'alpha': alpha,
            'inputs': {
                'radius_param_value': radius_value,
                'R_value': r_value,
                'L_value': inductance_value,
                'length_value': length_value,
            },
            'status': 'ok' if alpha is not None else 'insufficient_data',
        })

    # --- Combined MCA (middle cerebral artery) entry -----------------
    # Use optimized cerebral resistances if present to mark touched_by_optimizer.
    R_L_val = _get_parameter_value_from_final_or_model(interface, final_parameters, 'Parameters.R_L_br')
    R_R_val = _get_parameter_value_from_final_or_model(interface, final_parameters, 'Parameters.R_R_br')
    touched_mca = any(p in optimized_set for p in ('Parameters.R_L_br', 'Parameters.R_R_br'))

    # Retrieve patient Gestational Age and IUGR status if available in globals
    mca_diameter_cm = 0.25
    mca_radius_method = 'assumed_literature_diameter'
    try:
        ga = globals().get('PATIENT_GA', float('nan'))
        efw = globals().get('PATIENT_EFW', float('nan'))
        is_iugr = bool(globals().get('PATIENT_IS_IUGR', False))
        efw_grams = float(efw) if np.isfinite(efw) and float(efw) > 0 else None
        if np.isfinite(ga) or efw_grams is not None:
            from Optimization.compute_radius import compute_mca_diameter_cm
            mca_diameter_cm = compute_mca_diameter_cm(
                ga if np.isfinite(ga) else 36.0,
                efw_grams=efw_grams,
                is_iugr=is_iugr,
                model=interface.model,
            )
            mca_radius_method = 'anatomical_efw_ga' if efw_grams is not None else 'anatomical_ga_polynomial'
    except Exception as exc:
        logger.warning("Failed to compute GA-scaled MCA diameter in Womersley post-opt, using fallback: %s", exc)
        mca_diameter_cm = 0.25
        mca_radius_method = 'assumed_literature_diameter'

    mca_radius_m = 0.5 * (mca_diameter_cm / 100.0)

    mca_alpha = None
    if (
        mca_radius_m is not None and mca_radius_m > NUMERIC_EPS
        and np.isfinite(omega) and omega > NUMERIC_EPS
        and rho_kg_m3 > NUMERIC_EPS and mu_pa_s > NUMERIC_EPS
    ):
        mca_alpha = float(mca_radius_m * np.sqrt((omega * rho_kg_m3) / mu_pa_s))

    entries.append({
        'name': 'MCA',
        'touched_by_optimizer': bool(touched_mca),
        'radius_param': None,
        'resistance_param': 'Parameters.R_L_br/Parameters.R_R_br',
        'inductance_param': None,
        'length_param': None,
        'radius_effective_m': mca_radius_m,
        'radius_method': mca_radius_method,
        'alpha': mca_alpha,
        'inputs': {
            'radius_param_value': None,
            'R_value': None if (R_L_val is None and R_R_val is None) else (
                float(np.nanmean([v for v in (R_L_val, R_R_val) if v is not None]))
            ),
            'L_value': None,
            'length_value': None,
        },
        'status': 'ok' if mca_alpha is not None else 'insufficient_data',
    })

    return {
        'constants': {
            'T_s': T if np.isfinite(T) else None,
            'HR_bpm': hr_bpm if np.isfinite(hr_bpm) else None,
            'omega_rad_s': omega if np.isfinite(omega) else None,
            'rho_kg_m3': float(rho_kg_m3),
            'mu_pa_s': float(mu_pa_s),
        },
        'compartments': entries,
    }
