#!/usr/bin/env python3
"""Run a baseline CellML model and report velocities and other variables.

Usage examples:
  python scripts/run_baseline.py --model model_fetal_36/Main.cellml --tfinal 1.0 
  python scripts/run_baseline.py --model model_fetal_36/Main.cellml --vars velocity flow

The script will build a shared library from the CellML file (using libcellml), run
the solver and print/save summary statistics for the requested variables.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from libcellmlSolver.libcellMLWrapper import LibcellMLWrapper
from libcellmlSolver.model import ModelSolver

# reuse flow/velocity helpers and analysis metrics
from Optimization.flow_to_velocity import (
    build_umbilical_artery_config,
    build_aorta_config,
    build_ductus_venosus_config,
    VesselConfig,
    resolve_kinematic_viscosity_cm2_s,
    convert_flow_to_velocity,
)
from Optimization.analyze import (
    compute_cycle_flow_metrics,
    compute_cycle_velocity_metrics,
    compute_last_cycle_signal_stats,
    last_cycle_mask,
)
from Optimization.constraints import (
    extract_cco_from_model,
    extract_coronary_fraction_from_model,
)
from Optimization.metrics import (
    DEFAULT_BLOOD_DENSITY_KG_M3,
    DEFAULT_BLOOD_VISCOSITY_PA_S,
    extract_model_outputs,
)


def find_matching_names(ms, query_tokens):
    """Return list of `(component,name)` tuples that match any token in query_tokens."""
    # Use the internal dictionaries from wrapper
    names = list(ms.statesNames.keys()) + list(ms.algebraicNames.keys())
    matches = []
    ql = [q.lower() for q in query_tokens]
    for comp, name in names:
        s = f"{comp}:{name}".lower()
        if any(q in s for q in ql):
            matches.append((comp, name))
    return matches


def auto_detect_velocity_names(ms):
    names = list(ms.statesNames.keys()) + list(ms.algebraicNames.keys())
    picks = []
    for comp, name in names:
        s = name.lower()
        if 'vel' in s or 'flow' in s or 'velocity' in s:
            picks.append((comp, name))
    return picks


def to_display_name(tup):
    return f"{tup[0]}:{tup[1]}"


def to_display_name(tup):
    return f"{tup[0]}:{tup[1]}"


def build_pdf_for_folder(folder, overwrite=True):
    import re
    from PIL import Image
    
    image_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    
    def _sort_key(path):
        match = re.match(r"^(\d+)[_\- ]", path.stem)
        order = int(match.group(1)) if match else 10**9
        return order, path.name.lower()

    images = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in image_extensions
    ]
    images = sorted(images, key=_sort_key)
    
    if not images:
        raise FileNotFoundError(f"No supported image files found in {folder}")

    output_path = folder / f"{folder.name}.pdf"
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"PDF already exists: {output_path}")

    converted_images = []
    try:
        for image_path in images:
            image = Image.open(image_path)
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            elif image.mode == "L":
                image = image.convert("RGB")
            converted_images.append(image)

        first_image, *rest_images = converted_images
        first_image.save(
            output_path,
            "PDF",
            save_all=True,
            append_images=rest_images,
            resolution=300.0,
        )
    finally:
        for image in converted_images:
            try:
                image.close()
            except Exception:
                pass
    return output_path


def run_baseline_plots(ms, output_dir, period, time, detail_mask, timestamp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    time_detail = time[detail_mask]
    time_detail_norm = time_detail - time_detail[0]
    
    def get_var_safe(comp, var, default=None):
        try:
            return np.asarray(ms.getVariable(comp, var))
        except Exception:
            if default is not None:
                return default
            return None

    # Ventricles
    lv_pressure = get_var_safe('LV', 'Pi')
    rv_pressure = get_var_safe('RV', 'Pi')
    lv_volume = get_var_safe('LV', 'Vcav')
    rv_volume = get_var_safe('RV', 'Vcav')
    aov_flow = get_var_safe('Bif_LVin_AA1out_Coronary_2out', 'Qo1')
    pv_flow = get_var_safe('RV', 'Qo')
    
    # Atria
    la_pressure = get_var_safe('LA', 'Pi')
    ra_pressure = get_var_safe('RA', 'Pi')
    la_volume = get_var_safe('LA', 'Vcav')
    ra_volume = get_var_safe('RA', 'Vcav')
    la_flow = get_var_safe('LA', 'Qo')
    ra_flow = get_var_safe('RA', 'Qo')
    
    # Placental/Cerebral
    ua_flow = get_var_safe('UA_RC', 'Qo')
    ua_pressure = get_var_safe('UA_RC', 'Pi')
    dv_flow = get_var_safe('Bif_UVin_DV1out_HE2out', 'Qo1')
    dv_pressure = get_var_safe('Bif_UVin_DV1out_HE2out', 'Pi')
    
    try:
        ica_left_flow = get_var_safe('ICaroAL_RCL', 'Qo')
        ica_right_flow = get_var_safe('ICaroAR_RCL', 'Qo')
        if ica_left_flow is not None and ica_right_flow is not None:
            mca_flow = 0.75 * (ica_left_flow + ica_right_flow)
            mca_pressure = (get_var_safe('ICaroAL_RCL', 'Pi') + get_var_safe('ICaroAR_RCL', 'Pi')) / 2
        else:
            mca_flow = None
            mca_pressure = None
    except Exception:
        mca_flow = None
        mca_pressure = None

    # Aortic Arch/DA
    ai_flow = get_var_safe('AI_RCL', 'Qo')
    ai_pressure = get_var_safe('AI_RCL', 'Pi')
    da_flow = get_var_safe('Bif_PAin_LUNG1out_DA2out', 'Qo2')
    da_pressure = get_var_safe('Bif_PAin_LUNG1out_DA2out', 'Pi')
    
    # Pulmonary/Systemic
    pa_flow = get_var_safe('Bif_PAin_LUNG1out_DA2out', 'Qo1')
    pa_pressure = get_var_safe('Bif_PAin_LUNG1out_DA2out', 'Pi')
    aorta_flow = get_var_safe('Bif_LVin_AA1out_Coronary_2out', 'Qo1')
    aorta_pressure = get_var_safe('Bif_LVin_AA1out_Coronary_2out', 'Pi')

    def plot_comparison_waveforms_local(ax, time_arr, signal_arr, title, ylabel):
        if time_arr.size == 0 or signal_arr.size == 0:
            return
        t_norm = time_arr - time_arr[0]
        if period > 0:
            x_axis = t_norm / period
            x_label = 'Cycle'
        else:
            x_axis = t_norm
            x_label = 'Time (s)'
        ax.plot(x_axis, signal_arr, lw=2)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel(x_label, fontsize=9)
        ax.grid(alpha=0.3)
        if period > 0 and x_axis.size > 0:
            n_marks = int(np.ceil(float(x_axis[-1]))) + 1
            for cycle in range(n_marks):
                ax.axvline(x=cycle, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    # 1. Ventricles
    fig1, axes1 = plt.subplots(3, 2, figsize=(14, 11))
    fig1.suptitle('Ventricular Function', fontsize=14, fontweight='bold')
    if lv_pressure is not None: plot_comparison_waveforms_local(axes1[0, 0], time_detail_norm, lv_pressure[detail_mask], 'Left Ventricle Pressure', 'Pressure (mmHg)')
    if rv_pressure is not None: plot_comparison_waveforms_local(axes1[0, 1], time_detail_norm, rv_pressure[detail_mask], 'Right Ventricle Pressure', 'Pressure (mmHg)')
    if lv_volume is not None: plot_comparison_waveforms_local(axes1[1, 0], time_detail_norm, lv_volume[detail_mask], 'Left Ventricle Volume', 'Volume (mL)')
    if rv_volume is not None: plot_comparison_waveforms_local(axes1[1, 1], time_detail_norm, rv_volume[detail_mask], 'Right Ventricle Volume', 'Volume (mL)')
    if aorta_flow is not None: plot_comparison_waveforms_local(axes1[2, 0], time_detail_norm, aorta_flow[detail_mask], 'LV Outflow (Aortic Valve)', 'Flow (mL/s)')
    if pv_flow is not None: plot_comparison_waveforms_local(axes1[2, 1], time_detail_norm, pv_flow[detail_mask], 'RV Outflow (Pulmonary Valve)', 'Flow (mL/s)')
    fig1.savefig(output_dir / f"01_ventricles_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig1)

    # 2. Atria
    fig2, axes2 = plt.subplots(3, 2, figsize=(14, 11))
    fig2.suptitle('Atrial Function', fontsize=14, fontweight='bold')
    if la_pressure is not None: plot_comparison_waveforms_local(axes2[0, 0], time_detail_norm, la_pressure[detail_mask], 'Left Atrium Pressure', 'Pressure (mmHg)')
    if ra_pressure is not None: plot_comparison_waveforms_local(axes2[0, 1], time_detail_norm, ra_pressure[detail_mask], 'Right Atrium Pressure', 'Pressure (mmHg)')
    if la_volume is not None: plot_comparison_waveforms_local(axes2[1, 0], time_detail_norm, la_volume[detail_mask], 'Left Atrium Volume', 'Volume (mL)')
    if ra_volume is not None: plot_comparison_waveforms_local(axes2[1, 1], time_detail_norm, ra_volume[detail_mask], 'Right Atrium Volume', 'Volume (mL)')
    if la_flow is not None: plot_comparison_waveforms_local(axes2[2, 0], time_detail_norm, la_flow[detail_mask], 'LA Outflow (Mitral Valve)', 'Flow (mL/s)')
    if ra_flow is not None: plot_comparison_waveforms_local(axes2[2, 1], time_detail_norm, ra_flow[detail_mask], 'RA Outflow (Tricuspid Valve)', 'Flow (mL/s)')
    fig2.savefig(output_dir / f"02_atria_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig2)

    # 3. Placental & Cerebral
    fig3, axes3 = plt.subplots(3, 2, figsize=(14, 11))
    fig3.suptitle('Placental & Cerebral Circulation', fontsize=14, fontweight='bold')
    if ua_flow is not None: plot_comparison_waveforms_local(axes3[0, 0], time_detail_norm, ua_flow[detail_mask], 'Umbilical Artery Flow', 'Flow (mL/s)')
    if ua_pressure is not None: plot_comparison_waveforms_local(axes3[0, 1], time_detail_norm, ua_pressure[detail_mask], 'Umbilical Artery Pressure', 'Pressure (mmHg)')
    if dv_flow is not None: plot_comparison_waveforms_local(axes3[1, 0], time_detail_norm, dv_flow[detail_mask], 'Ductus Venosus Flow', 'Flow (mL/s)')
    if dv_pressure is not None: plot_comparison_waveforms_local(axes3[1, 1], time_detail_norm, dv_pressure[detail_mask], 'Ductus Venosus Pressure', 'Pressure (mmHg)')
    if mca_flow is not None: plot_comparison_waveforms_local(axes3[2, 0], time_detail_norm, mca_flow[detail_mask], 'Middle Cerebral Artery Flow', 'Flow (mL/s)')
    if mca_pressure is not None: plot_comparison_waveforms_local(axes3[2, 1], time_detail_norm, mca_pressure[detail_mask], 'Middle Cerebral Artery Pressure', 'Pressure (mmHg)')
    fig3.savefig(output_dir / f"03_placental_cerebral_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig3)

    # 4. Aortic Isthmus & Ductus Arteriosus
    fig4, axes4 = plt.subplots(2, 2, figsize=(14, 8))
    fig4.suptitle('Aortic Isthmus & Ductus Arteriosus', fontsize=14, fontweight='bold')
    if ai_flow is not None: plot_comparison_waveforms_local(axes4[0, 0], time_detail_norm, ai_flow[detail_mask], 'Aortic Isthmus Flow', 'Flow (mL/s)')
    if ai_pressure is not None: plot_comparison_waveforms_local(axes4[0, 1], time_detail_norm, ai_pressure[detail_mask], 'Aortic Isthmus Pressure', 'Pressure (mmHg)')
    if da_flow is not None: plot_comparison_waveforms_local(axes4[1, 0], time_detail_norm, da_flow[detail_mask], 'Ductus Arteriosus Flow', 'Flow (mL/s)')
    if da_pressure is not None: plot_comparison_waveforms_local(axes4[1, 1], time_detail_norm, da_pressure[detail_mask], 'Ductus Arteriosus Pressure', 'Pressure (mmHg)')
    fig4.savefig(output_dir / f"04_aortic_arch_da_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig4)

    # 5. Pulmonary & Systemic
    fig5, axes5 = plt.subplots(2, 2, figsize=(14, 8))
    fig5.suptitle('Pulmonary & Systemic Circulation', fontsize=14, fontweight='bold')
    if pa_flow is not None: plot_comparison_waveforms_local(axes5[0, 0], time_detail_norm, pa_flow[detail_mask], 'Pulmonary Artery Branch Flow', 'Flow (mL/s)')
    if pa_pressure is not None: plot_comparison_waveforms_local(axes5[0, 1], time_detail_norm, pa_pressure[detail_mask], 'Pulmonary Artery Pressure', 'Pressure (mmHg)')
    if aorta_flow is not None: plot_comparison_waveforms_local(axes5[1, 0], time_detail_norm, aorta_flow[detail_mask], 'Ascending Aorta Flow', 'Flow (mL/s)')
    if aorta_pressure is not None: plot_comparison_waveforms_local(axes5[1, 1], time_detail_norm, aorta_pressure[detail_mask], 'Ascending Aorta Pressure', 'Pressure (mmHg)')
    fig5.savefig(output_dir / f"05_pulmonary_systemic_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig5)

    # 6. Flow Waveforms - Major Vessels
    fig6, axes6 = plt.subplots(2, 2, figsize=(14, 8))
    fig6.suptitle('Flow Waveforms - Major Vessels', fontsize=14, fontweight='bold')
    if ua_flow is not None: plot_comparison_waveforms_local(axes6[0, 0], time_detail_norm, ua_flow[detail_mask], 'Umbilical Artery Flow', 'Flow (mL/s)')
    if dv_flow is not None: plot_comparison_waveforms_local(axes6[0, 1], time_detail_norm, dv_flow[detail_mask], 'Ductus Venosus Flow', 'Flow (mL/s)')
    if mca_flow is not None: plot_comparison_waveforms_local(axes6[1, 0], time_detail_norm, mca_flow[detail_mask], 'Middle Cerebral Artery Flow', 'Flow (mL/s)')
    if ai_flow is not None: plot_comparison_waveforms_local(axes6[1, 1], time_detail_norm, ai_flow[detail_mask], 'Aortic Isthmus Flow', 'Flow (mL/s)')
    fig6.savefig(output_dir / f"06_flow_waveforms_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig6)

    # 7. Major Flow Comparison
    fig7, ax7 = plt.subplots(figsize=(14, 6))
    time_cycles = time_detail_norm / period if period > 0 else time_detail_norm
    if aov_flow is not None: ax7.plot(time_cycles, aov_flow[detail_mask], label='LV outflow (AOV)', color='blue', lw=2)
    if pv_flow is not None: ax7.plot(time_cycles, pv_flow[detail_mask], label='RV outflow (PV)', color='red', lw=2)
    if ua_flow is not None: ax7.plot(time_cycles, ua_flow[detail_mask], label='UA flow', color='green', lw=2)
    if dv_flow is not None: ax7.plot(time_cycles, dv_flow[detail_mask], label='DV flow', color='orange', lw=2)
    if ai_flow is not None: ax7.plot(time_cycles, ai_flow[detail_mask], label='AI flow', color='purple', lw=2)
    ax7.set_xlabel('Cycle' if period > 0 else 'Time (s)', fontsize=11)
    ax7.set_ylabel('Flow (mL/s)', fontsize=11)
    ax7.set_title('Major Vessel Flows', fontsize=13, fontweight='bold')
    ax7.legend(loc='best', fontsize=10)
    ax7.grid(alpha=0.3)
    if period > 0 and time_detail_norm.size > 0:
        for cycle in range(int(np.ceil(time_detail_norm[-1] / period)) + 1):
            ax7.axvline(x=cycle, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    fig7.savefig(output_dir / f"07_flow_comparison_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig7)

    # 8. Major Pressure Comparison
    fig8, ax8 = plt.subplots(figsize=(14, 6))
    if lv_pressure is not None: ax8.plot(time_cycles, lv_pressure[detail_mask], label='LV pressure', color='blue', lw=2)
    if rv_pressure is not None: ax8.plot(time_cycles, rv_pressure[detail_mask], label='RV pressure', color='red', lw=2)
    if ua_pressure is not None: ax8.plot(time_cycles, ua_pressure[detail_mask], label='UA pressure', color='green', lw=2)
    if ai_pressure is not None: ax8.plot(time_cycles, ai_pressure[detail_mask], label='AI pressure', color='purple', lw=2)
    if aorta_pressure is not None: ax8.plot(time_cycles, aorta_pressure[detail_mask], label='Aorta pressure', color='gray', lw=2)
    ax8.set_xlabel('Cycle' if period > 0 else 'Time (s)', fontsize=11)
    ax8.set_ylabel('Pressure (mmHg)', fontsize=11)
    ax8.set_title('Major Vessel Pressures', fontsize=13, fontweight='bold')
    ax8.legend(loc='best', fontsize=10)
    ax8.grid(alpha=0.3)
    if period > 0 and time_detail_norm.size > 0:
        for cycle in range(int(np.ceil(time_detail_norm[-1] / period)) + 1):
            ax8.axvline(x=cycle, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    fig8.savefig(output_dir / f"08_pressure_comparison_{timestamp}.png", dpi=150, bbox_inches='tight')
    plt.close(fig8)


def main():
    p = argparse.ArgumentParser(description='Run baseline CellML model and report variables')
    p.add_argument('--model', '-m', required=True, help='Path to .cellml (or .c/.cpp) model')
    p.add_argument('--tfinal', type=float, default=20.0, help='Final time')
    p.add_argument('--ga', type=float, default=None, help='Gestational age in weeks (optional). If --scale is passed, applies GA scaling before running. Otherwise, defaults to 36.0 weeks.')
    p.add_argument('--scale', action='store_true', help='Apply GA scaling before running the model.')
    p.add_argument('--vars', nargs='*', help='Variable name tokens to report (e.g. velocity, flow, component:var)')
    p.add_argument('--out', '-o', help='Path to save results (.npz)')
    p.add_argument('--out-json', help='Path to write optimization_results.json for analyze.py')
    args = p.parse_args()

    model_path = args.model
    if not os.path.exists(model_path):
        print(f'Model file not found: {model_path}', file=sys.stderr)
        sys.exit(1)

    print('Building library from model (may take a moment)...')
    # Prefer SUNDIALS paths from the optimisation module if available
    createlib_kwargs = {}
    try:
        from Optimization import optimise as _optimise  # type: ignore
        inc = getattr(_optimise, '_INCLUDE_DIR', None)
        lib = getattr(_optimise, '_LIB_DIR', None)
        if inc:
            createlib_kwargs['sundials_include_path'] = str(inc)
        if lib:
            createlib_kwargs['sundials_lib_path'] = str(lib)
    except Exception:
        # Fall back to defaults handled by createlib.createLibraryFromSource
        pass
    wrapper = LibcellMLWrapper.createFromCellML(model_path, **createlib_kwargs)
    ms = ModelSolver(wrapper)

    print(f'Running model for t=[0, {args.tfinal}]...')

    # Ensure initial states/constants are set
    ms.resetStatesAndConstants()

    # GA handling
    if args.ga is None:
        args.ga = 36.0

    # Apply GA scaling only if --scale is specified
    if args.scale:
        try:
            from Optimization.scaling import apply_full_scaling
            print(f'Applying GA scaling for GA={args.ga} weeks...')
            apply_full_scaling(ms, args.ga)
        except Exception as exc:
            print(f'GA scaling failed: {exc}', file=sys.stderr)
    else:
        print('Running model WITHOUT GA scaling (baseline).')

    # Run solver (use modest dt default)
    wrapper.solve(ms.states0, ms.constants, t0=0.0, tFinal=args.tfinal, dt=0.001)
    # adapt wrapper arrays into ModelSolver-like structure for convenience
    ms.t = wrapper.t
    ms.states = wrapper.states
    ms.algebraic = wrapper.algebraic

    # Determine variables to report
    if args.vars and len(args.vars) > 0:
        matches = find_matching_names(ms, args.vars)
    else:
        matches = auto_detect_velocity_names(ms)

    if not matches:
        print('No matching variables found automatically. Listing available variable names:')
        all_names = list(ms.statesNames.keys()) + list(ms.algebraicNames.keys())
        for comp, name in all_names:
            print(f'  {comp}:{name}')
        print('\nYou can request specific variables with --vars velocity or --vars component:var')
        # don't exit; continue and save whatever we can
        matches = []

    # Remove duplicates while preserving order
    seen = set()
    unique_matches = []
    for m in matches:
        if m not in seen:
            seen.add(m)
            unique_matches.append(m)

    print('Reporting variables: ' + ', '.join([to_display_name(m) for m in unique_matches]))

    # Collect results arrays
    results = {}
    for comp, name in unique_matches:
        try:
            arr = ms.getVariable(comp, name)
        except Exception:
            try:
                val = ms.getConstant(comp, name)
                arr = np.full(ms.t.shape, val)
            except Exception:
                print(f'Could not read variable {comp}:{name}', file=sys.stderr)
                arr = None
        if arr is not None:
            results[to_display_name((comp, name))] = arr

    # Helper to find a signal from candidate names
    def find_signal(candidates):
        for comp, var in candidates:
            try:
                return ms.getVariable(comp, var)
            except Exception:
                continue
        return None

    time = np.asarray(ms.t)

    # Candidate variable lists (fall back options)
    ai_cands = [("AI_RCL", "Qo"), ("AI_RCL", "Qo1"), ("AI_RCL", "Q"), ("AI", "Qo")]
    aov_cands = [("Bif_LVin_AA1out_Coronary_2out", "Qo1"), ("AOV", "Qo1"), ("AOV", "Qo")]
    pv_cands = [("RV", "Qo"), ("RV", "Qo1"), ("RV", "Q")]
    ua_cands = [("UA_RC", "Qo"), ("UA", "Qo"), ("UA_RC", "Qo1"), ("UA", "Q")]
    mca_cands = [("MCA", "Q"), ("MCA", "Qo"), ("MCA", "Q1"), ("ICaroAL_RCL", "Qo"), ("ICaroAR_RCL", "Qo")]
    dv_cands = [("Bif_UVin_DV1out_HE2out", "Qo1"), ("DV", "Qo1"), ("DV", "Qo")]

    ai_flow = find_signal(ai_cands)
    aov_flow = find_signal(aov_cands)
    pv_flow = find_signal(pv_cands)
    ua_flow = find_signal(ua_cands)
    mca_flow = find_signal(mca_cands)
    dv_flow = find_signal(dv_cands)

    # Estimate cardiac period from available flow signals
    def estimate_period_from_signal(t, sig):
        if sig is None or t.size < 4:
            return float('nan')
        # simple peak detection
        s = sig - np.mean(sig)
        peaks = []
        for i in range(1, len(s) - 1):
            if s[i] > s[i - 1] and s[i] > s[i + 1] and s[i] > np.std(s) * 0.5:
                peaks.append(t[i])
        if len(peaks) >= 2:
            diffs = np.diff(peaks)
            return float(np.mean(diffs))
        return float('nan')

    period = float('nan')
    for sig in (ai_flow, ua_flow, mca_flow, aov_flow, pv_flow):
        if sig is None:
            continue
        p_est = estimate_period_from_signal(time, sig)
        if np.isfinite(p_est):
            period = p_est
            break

    print('\nWaveform summary:')

    # AI (aortic isthmus) PSV/EDV if available
    ai_psv = ai_edv = float('nan')
    try:
        if ai_flow is not None:
            ai_diameter_cm = build_aorta_config(segment='ai', model=ms, t_final=args.tfinal).diameter_cm
            ai_vessel = VesselConfig(name='AI_cycle_velocity', diameter_cm=ai_diameter_cm, methodology='dynamic_womersley')
            # use compute_cycle_velocity_metrics from analyze.py
            ai_metrics = compute_cycle_velocity_metrics(time, ai_flow, period, ai_vessel)
            ai_psv = ai_metrics.get('psv', float('nan'))
            ai_edv = ai_metrics.get('edv', float('nan'))
            print(f'  AI PSV={ai_psv:.6g}  EDV={ai_edv:.6g}')
    except Exception:
        pass

    # Flow balance metrics for aov and pv
    if aov_flow is not None:
        aov_metrics = compute_cycle_flow_metrics(time, aov_flow, period)
        print(f"\n  AOV: SV(+): {aov_metrics['sv_pos']:.6g}  CO(+): {aov_metrics['co_pos']:.6g}  SV(net): {aov_metrics['sv_net']:.6g}  CO(net): {aov_metrics['co_net']:.6g}")
    if pv_flow is not None:
        pv_metrics = compute_cycle_flow_metrics(time, pv_flow, period)
        print(f"  PV:  SV(+): {pv_metrics['sv_pos']:.6g}  CO(+): {pv_metrics['co_pos']:.6g}  SV(net): {pv_metrics['sv_net']:.6g}  CO(net): {pv_metrics['co_net']:.6g}")

    # UA and MCA velocity metrics
    try:
        ua_vessel = build_umbilical_artery_config(ga_weeks=36.0, model=ms, t_final=args.tfinal, name='UA_cycle_velocity')
    except Exception:
        ua_vessel = VesselConfig(name='UA_cycle_velocity', diameter_cm=0.30, methodology='static_parabolic')

    mca_vessel = VesselConfig(name='MCA_cycle_velocity', diameter_cm=0.25, methodology='dynamic_womersley')

    if ua_flow is not None:
        ua_metrics = compute_cycle_velocity_metrics(time, ua_flow, period, ua_vessel)
        print(f"\n  UA PSV={ua_metrics['psv']:.6g}  EDV={ua_metrics['edv']:.6g}")
    if mca_flow is not None:
        mca_metrics = compute_cycle_velocity_metrics(time, mca_flow, period, mca_vessel)
        print(f"  MCA PSV={mca_metrics['psv']:.6g}  EDV={mca_metrics['edv']:.6g}")

    # Plotted cycle stats for some signals
    plotted_signals = {
        'LV.Pi': ('LV', 'Pi'),
        'RV.Pi': ('RV', 'Pi'),
        'UA.Qo': ('UA_RC', 'Qo'),
    }
    plotted_cycle_stats = {}
    for label, (comp, var) in plotted_signals.items():
        try:
            sig = ms.getVariable(comp, var)
            stats = compute_last_cycle_signal_stats(time, sig, period)
            plotted_cycle_stats[label] = stats
        except Exception:
            continue

    if plotted_cycle_stats:
        print('\nPlotted waveform stats (last available cardiac cycle):')
        print(f"  {'Metric':<18}  {'Min':>10}  {'Max':>10}  {'Mean':>10}")
        print('  ' + '-' * 46)
        for name, s in plotted_cycle_stats.items():
            print(f"  {name:<18}  {s['min']:>10.4f}  {s['max']:>10.4f}  {s['mean']:>10.4f}")

    def _safe_float(value):
        try:
            return float(value)
        except Exception:
            return float('nan')

    def _consts_to_params(model_solver: ModelSolver) -> dict[str, float]:
        params: dict[str, float] = {}
        for (comp, name), idx in model_solver.constantsNames.items():
            try:
                params[f"{comp}.{name}"] = float(model_solver.constants[idx])
            except Exception:
                continue
        return params

    def _copy_float_map(mapping: dict[str, object]) -> dict[str, float]:
        return {str(key): _safe_float(value) for key, value in mapping.items()}

    def _resolve_t_cardiac(model_solver: ModelSolver) -> float:
        try:
            return float(model_solver.getConstant('Parameters', 'T'))
        except Exception:
            return float('nan')

    def _build_vessel_configs(patient_ga: float, patient_is_iugr: bool):
        try:
            ua_vessel = build_umbilical_artery_config(patient_ga, is_iugr=patient_is_iugr, model=ms, t_final=args.tfinal, name='UA_cycle_velocity')
        except Exception:
            ua_vessel = VesselConfig(name='UA_cycle_velocity', diameter_cm=0.30, methodology='static_parabolic')

        try:
            dv_vessel = build_ductus_venosus_config(
                ga_weeks=args.ga if hasattr(args, 'ga') else None,
                is_iugr=args.iugr if hasattr(args, 'iugr') else False,
                model=ms,
                t_final=args.tfinal,
                name='DV_cycle_velocity',
            )
        except Exception:
            dv_vessel = VesselConfig(name='DV_cycle_velocity', diameter_cm=0.141, methodology='dynamic_womersley')

        try:
            from Optimization.compute_radius import compute_mca_diameter_cm
            mca_diameter_cm = compute_mca_diameter_cm(patient_ga, is_iugr=patient_is_iugr, side='mean', model=ms, t_final=args.tfinal)
        except Exception:
            mca_diameter_cm = 0.25
        mca_vessel = VesselConfig(name='MCA_cycle_velocity', diameter_cm=mca_diameter_cm, methodology='dynamic_womersley')

        return ua_vessel, dv_vessel, mca_vessel

    def _vessel_radius_report(patient_ga: float, patient_is_iugr: bool) -> dict[str, dict[str, object]]:
        ua_vessel, dv_vessel, mca_vessel = _build_vessel_configs(patient_ga, patient_is_iugr)
        try:
            ai_vessel = build_aorta_config(
                segment='ai',
                ga_weeks=patient_ga,
                is_iugr=patient_is_iugr,
                model=ms,
                t_final=args.tfinal,
                name='AI_cycle_velocity',
            )
        except Exception:
            ai_vessel = VesselConfig(name='AI_cycle_velocity', diameter_cm=0.395, methodology='dynamic_womersley')

        vessels = {
            'UA': ua_vessel,
            'MCA': mca_vessel,
            'AoI': ai_vessel,
            'DV': dv_vessel,
        }
        report: dict[str, dict[str, object]] = {}
        for label, vessel in vessels.items():
            radius_cm = float(vessel.diameter_cm) / 2.0
            report[label] = {
                'vessel_config_name': vessel.name,
                'methodology': vessel.methodology,
                'diameter_cm': float(vessel.diameter_cm),
                'radius_cm': radius_cm,
                'radius_mm': radius_cm * 10.0,
                'radius_units': 'cm',
            }
        return report

    def _build_velocity_overlays(raw_outputs: dict[str, float], patient_ga: float, patient_is_iugr: bool, patient_bpm_by_metric: dict[str, float]) -> dict[str, float]:
        ua_vessel, dv_vessel, mca_vessel = _build_vessel_configs(patient_ga, patient_is_iugr)
        try:
            ai_vessel = build_aorta_config(
                segment='ai',
                ga_weeks=patient_ga,
                is_iugr=patient_is_iugr,
                model=ms,
                t_final=args.tfinal,
                name='AI_cycle_velocity',
            )
        except Exception:
            ai_vessel = VesselConfig(name='AI_cycle_velocity', diameter_cm=0.395, methodology='dynamic_womersley')

        nu_dv = resolve_kinematic_viscosity_cm2_s(patient_ga, 'dv', is_iugr=patient_is_iugr)
        nu_ua = resolve_kinematic_viscosity_cm2_s(patient_ga, 'ua', is_iugr=patient_is_iugr)
        nu_mca = resolve_kinematic_viscosity_cm2_s(patient_ga, 'mca', is_iugr=patient_is_iugr)
        nu_aoi = resolve_kinematic_viscosity_cm2_s(patient_ga, 'aorta', is_iugr=patient_is_iugr)

        overlays: dict[str, float] = {}

        bpm_dv = _safe_float(patient_bpm_by_metric.get('DV_S_peak', patient_bpm_by_metric.get('BPM_DV', float('nan'))))
        bpm_ua = _safe_float(patient_bpm_by_metric.get('PSV_UA', patient_bpm_by_metric.get('BPM_UA', float('nan'))))
        bpm_mca = _safe_float(patient_bpm_by_metric.get('PSV_MCA', patient_bpm_by_metric.get('BPM_MCA', float('nan'))))
        bpm_aoi = _safe_float(patient_bpm_by_metric.get('PSV_AoI', patient_bpm_by_metric.get('BPM_AoI', float('nan'))))
        if not np.isfinite(bpm_aoi):
            bpm_aoi = 60.0 / period if np.isfinite(period) and period > 1e-12 else 140.0

        for metric_name in ('DV_S_peak', 'DV_D_peak', 'DV_a_wave'):
            if metric_name in raw_outputs and np.isfinite(bpm_dv):
                overlays[f'v_{metric_name}'] = float(convert_flow_to_velocity([raw_outputs[metric_name]], dv_vessel, hr_bpm=bpm_dv, kinematic_viscosity_cm2_s=nu_dv)[0])

        for metric_name in ('PSV_UA', 'EDV_UA'):
            if metric_name in raw_outputs and np.isfinite(bpm_ua):
                # Halve UA flow before converting to velocity
                overlays[f'v_{metric_name}'] = float(convert_flow_to_velocity([raw_outputs[metric_name] / 2.0], ua_vessel, hr_bpm=bpm_ua, kinematic_viscosity_cm2_s=nu_ua)[0])

        for metric_name in ('PSV_MCA', 'EDV_MCA'):
            if metric_name in raw_outputs and np.isfinite(bpm_mca):
                overlays[f'v_{metric_name}'] = float(convert_flow_to_velocity([raw_outputs[metric_name]], mca_vessel, hr_bpm=bpm_mca, kinematic_viscosity_cm2_s=nu_mca)[0])

        # Add AoI overlays
        _period = period if np.isfinite(period) and period > 1e-12 else 0.43
        _mask = last_cycle_mask(time, _period)
        ai_edv_flow = np.min(ai_flow[_mask]) if ai_flow is not None and _mask.sum() > 0 else float('nan')
        raw_outputs_with_ai = {**raw_outputs, 'EDV_AoI': ai_edv_flow}
        for metric_name in ('PSV_AoI', 'EDV_AoI'):
            if metric_name in raw_outputs_with_ai and np.isfinite(bpm_aoi):
                overlays[f'v_{metric_name}'] = float(convert_flow_to_velocity([raw_outputs_with_ai[metric_name]], ai_vessel, hr_bpm=bpm_aoi, kinematic_viscosity_cm2_s=nu_aoi)[0])

        return overlays

    def _build_womersley_section(patient_ga: float, patient_is_iugr: bool, patient_bpm_by_metric: dict[str, float]) -> dict[str, object]:
        t_cardiac = _resolve_t_cardiac(ms)
        hr_bpm = 60.0 / t_cardiac if np.isfinite(t_cardiac) and t_cardiac > 1e-12 else _safe_float(patient_bpm_by_metric.get('BPM_AO', float('nan')))
        constants = {
            'T_s': t_cardiac,
            'HR_bpm': hr_bpm,
            'omega_rad_s': (2.0 * math.pi / t_cardiac) if np.isfinite(t_cardiac) and t_cardiac > 1e-12 else float('nan'),
            'rho_kg_m3': DEFAULT_BLOOD_DENSITY_KG_M3,
            'mu_pa_s': DEFAULT_BLOOD_VISCOSITY_PA_S,
        }

        compartments = []

        def _alpha_from_diameter(diameter_cm: float, nu_cm2_s: float) -> float:
            from Optimization.flow_to_velocity import compute_womersley
            return float(compute_womersley(diameter_cm, hr_bpm, nu_cm2_s)) if np.isfinite(diameter_cm) and np.isfinite(hr_bpm) and hr_bpm > 0 and nu_cm2_s > 0 else float('nan')

        nu_aoi = resolve_kinematic_viscosity_cm2_s(patient_ga, 'aorta', is_iugr=patient_is_iugr)
        try:
            ai_vessel = build_aorta_config(
                segment='ai',
                ga_weeks=patient_ga,
                is_iugr=patient_is_iugr,
                model=ms,
                t_final=args.tfinal,
                name='Aorta_Isthmus',
            )
            compartments.append({
                'name': 'Aorta_Isthmus',
                'touched_by_optimizer': True,
                'radius_param': None,
                'resistance_param': 'Parameters.Risthm',
                'inductance_param': 'Parameters.Listhm',
                'length_param': None,
                'radius_effective_m': ai_vessel.diameter_cm / 200.0,
                'radius_method': 'combined_RL_relation',
                'alpha': _alpha_from_diameter(ai_vessel.diameter_cm, nu_aoi),
                'inputs': {
                    'radius_param_value': None,
                    'R_value': _safe_float(getattr(ms, 'getConstant')( 'Parameters', 'Risthm')) if hasattr(ms, 'getConstant') else float('nan'),
                    'L_value': _safe_float(getattr(ms, 'getConstant')( 'Parameters', 'Listhm')) if hasattr(ms, 'getConstant') else float('nan'),
                    'length_value': None,
                },
                'status': 'ok',
            })
        except Exception:
            compartments.append({'name': 'Aorta_Isthmus', 'touched_by_optimizer': True, 'radius_param': None, 'resistance_param': 'Parameters.Risthm', 'inductance_param': 'Parameters.Listhm', 'length_param': None, 'radius_effective_m': None, 'radius_method': None, 'alpha': None, 'inputs': {'radius_param_value': None, 'R_value': float('nan'), 'L_value': float('nan'), 'length_value': None}, 'status': 'insufficient_data'})

        try:
            ua_vessel, dv_vessel, mca_vessel = _build_vessel_configs(patient_ga, patient_is_iugr)
            compartments.append({
                'name': 'Umbilical_Artery',
                'touched_by_optimizer': True,
                'radius_param': None,
                'resistance_param': 'Parameters.Rua',
                'inductance_param': None,
                'length_param': None,
                'radius_effective_m': None,
                'radius_method': None,
                'alpha': None,
                'inputs': {'radius_param_value': None, 'R_value': _safe_float(ms.getConstant('Parameters', 'Rua')), 'L_value': None, 'length_value': None},
                'status': 'insufficient_data',
            })
        except Exception:
            compartments.append({'name': 'Umbilical_Artery', 'touched_by_optimizer': True, 'radius_param': None, 'resistance_param': 'Parameters.Rua', 'inductance_param': None, 'length_param': None, 'radius_effective_m': None, 'radius_method': None, 'alpha': None, 'inputs': {'radius_param_value': None, 'R_value': float('nan'), 'L_value': None, 'length_value': None}, 'status': 'insufficient_data'})

        for label, r_param, l_param in (
            ('Cerebral_Left', 'Parameters.R_L_br', None),
            ('Cerebral_Right', 'Parameters.R_R_br', None),
        ):
            compartments.append({
                'name': label,
                'touched_by_optimizer': True,
                'radius_param': None,
                'resistance_param': r_param,
                'inductance_param': None,
                'length_param': None,
                'radius_effective_m': None,
                'radius_method': None,
                'alpha': None,
                'inputs': {'radius_param_value': None, 'R_value': _safe_float(ms.getConstant('Parameters', r_param.split('.')[-1])) if hasattr(ms, 'getConstant') else float('nan'), 'L_value': None, 'length_value': None},
                'status': 'insufficient_data',
            })

        try:
            pa_r = _safe_float(ms.getConstant('Parameters', 'Rpa'))
            pa_l = _safe_float(ms.getConstant('Parameters', 'Lpa'))
            radius_effective_m = math.sqrt((8.0 * DEFAULT_BLOOD_VISCOSITY_PA_S * pa_l) / (DEFAULT_BLOOD_DENSITY_KG_M3 * pa_r)) if pa_r > 0 and pa_l > 0 else float('nan')
            pa_diameter_cm = radius_effective_m * 200.0 if np.isfinite(radius_effective_m) else float('nan')
            compartments.append({
                'name': 'Pulmonary_Artery',
                'touched_by_optimizer': True,
                'radius_param': None,
                'resistance_param': 'Parameters.Rpa',
                'inductance_param': 'Parameters.Lpa',
                'length_param': None,
                'radius_effective_m': radius_effective_m,
                'radius_method': 'combined_RL_relation',
                'alpha': _alpha_from_diameter(pa_diameter_cm),
                'inputs': {'radius_param_value': None, 'R_value': pa_r, 'L_value': pa_l, 'length_value': None},
                'status': 'ok' if np.isfinite(radius_effective_m) else 'insufficient_data',
            })
        except Exception:
            compartments.append({'name': 'Pulmonary_Artery', 'touched_by_optimizer': True, 'radius_param': None, 'resistance_param': 'Parameters.Rpa', 'inductance_param': 'Parameters.Lpa', 'length_param': None, 'radius_effective_m': None, 'radius_method': None, 'alpha': None, 'inputs': {'radius_param_value': None, 'R_value': float('nan'), 'L_value': float('nan'), 'length_value': None}, 'status': 'insufficient_data'})

        try:
            mca_vessel = VesselConfig(name='MCA_cycle_velocity', diameter_cm=0.25, methodology='dynamic_womersley')
            compartments.append({
                'name': 'MCA',
                'touched_by_optimizer': True,
                'radius_param': None,
                'resistance_param': 'Parameters.R_L_br/Parameters.R_R_br',
                'inductance_param': None,
                'length_param': None,
                'radius_effective_m': 0.00125,
                'radius_method': 'assumed_literature_diameter',
                'alpha': _alpha_from_diameter(mca_vessel.diameter_cm),
                'inputs': {'radius_param_value': None, 'R_value': _safe_float(ms.getConstant('Parameters', 'R_L_br')), 'L_value': None, 'length_value': None},
                'status': 'ok',
            })
        except Exception:
            compartments.append({'name': 'MCA', 'touched_by_optimizer': True, 'radius_param': None, 'resistance_param': 'Parameters.R_L_br/Parameters.R_R_br', 'inductance_param': None, 'length_param': None, 'radius_effective_m': 0.00125, 'radius_method': 'assumed_literature_diameter', 'alpha': float('nan'), 'inputs': {'radius_param_value': None, 'R_value': float('nan'), 'L_value': None, 'length_value': None}, 'status': 'ok'})

        return {'constants': constants, 'compartments': compartments}

    def _compute_final_loss(metric_map: dict[str, float], target_map: dict[str, float]) -> float:
        loss = 0.0
        count = 0
        for key, target in target_map.items():
            if key not in metric_map:
                continue
            target_value = _safe_float(target)
            value = _safe_float(metric_map[key])
            if not (np.isfinite(target_value) and np.isfinite(value)):
                continue
            denom = abs(target_value) if abs(target_value) > 1e-12 else 1.0
            loss += ((value - target_value) / denom) ** 2
            count += 1
        return loss / count if count else float('nan')

    def _json_ready(mapping: dict[str, object]) -> dict[str, object]:
        ready: dict[str, object] = {}
        for key, value in mapping.items():
            if isinstance(value, dict):
                ready[str(key)] = _json_ready(value)
            elif isinstance(value, (list, tuple)):
                ready[str(key)] = [(_json_ready(item) if isinstance(item, dict) else _safe_float(item) if isinstance(item, (int, float, np.floating)) else item) for item in value]
            elif isinstance(value, (int, float, np.floating)):
                ready[str(key)] = _safe_float(value)
            else:
                ready[str(key)] = value
        return ready

    # Load patient metadata from the optimization module when possible.
    patient_module = None
    try:
        from Optimization import optimise as patient_module  # type: ignore
    except Exception:
        patient_module = None

    patient_ga = _safe_float(args.ga if args.ga is not None else getattr(patient_module, 'PATIENT_GA', float('nan')))
    patient_is_iugr = bool(getattr(patient_module, 'PATIENT_IS_IUGR', False))
    patient_id = int(getattr(patient_module, 'PATIENT_ID', 0)) if patient_module is not None else None
    patient_cpr = _safe_float(getattr(patient_module, 'PATIENT_CPR', float('nan'))) if patient_module is not None else float('nan')
    psv_bpm_by_metric = _copy_float_map(getattr(patient_module, 'PSV_BPM_BY_METRIC', {})) if patient_module is not None else {}
    targets = _copy_float_map(getattr(patient_module, 'TARGETS', {})) if patient_module is not None else {}
    patient_metrics = _copy_float_map(getattr(patient_module, 'PATIENT_METRICS', {})) if patient_module is not None else {}
    report_only_targets = _copy_float_map(getattr(patient_module, 'REPORT_ONLY_TARGETS', {})) if patient_module is not None else {}
    dominance_target = _safe_float(getattr(patient_module, 'DOMINANCE_RV_LV_TARGET', float('nan'))) if patient_module is not None else float('nan')
    target_pi_ua = _safe_float(getattr(patient_module, 'TARGET_PI_UA', float('nan'))) if patient_module is not None else float('nan')
    target_pi_mca = _safe_float(getattr(patient_module, 'TARGET_PI_MCA', float('nan'))) if patient_module is not None else float('nan')
    target_cpr = _safe_float(getattr(patient_module, 'TARGET_CPR', float('nan'))) if patient_module is not None else float('nan')

    baseline_parameters = _consts_to_params(ms)
    raw_outputs = _copy_float_map(extract_model_outputs(ms))
    velocity_overlays = _build_velocity_overlays(raw_outputs, patient_ga, patient_is_iugr, psv_bpm_by_metric)
    combined_outputs = {**raw_outputs, **velocity_overlays}
    outputs_with_velocity = velocity_overlays

    t_cardiac = _resolve_t_cardiac(ms)
    if not np.isfinite(t_cardiac) or t_cardiac <= 1e-12:
        t_cardiac = period if np.isfinite(period) and period > 1e-12 else float('nan')

    try:
        cco_sim, co_lv, co_rv = extract_cco_from_model(ms, time, t_cardiac)
        cco_target_source = 'baseline'
        cco_target = cco_sim
    except Exception:
        cco_sim = co_lv = co_rv = cco_target = float('nan')
        cco_target_source = 'baseline'

    try:
        coronary_fraction, q_cor_mean, q_lvo_mean, q_rvo_mean = extract_coronary_fraction_from_model(ms, time, t_cardiac)
    except Exception:
        coronary_fraction = q_cor_mean = q_lvo_mean = q_rvo_mean = float('nan')

    dominance_ratio = co_rv / co_lv if np.isfinite(co_lv) and np.isfinite(co_rv) and abs(co_lv) > 1e-12 else float('nan')

    womersley_section = _build_womersley_section(patient_ga, patient_is_iugr, psv_bpm_by_metric)
    vessel_radii = _vessel_radius_report(patient_ga, patient_is_iugr)
    final_loss = _compute_final_loss(combined_outputs, {**targets, **report_only_targets, 'PSV_UA': patient_metrics.get('PSV_UA', float('nan')), 'PSV_MCA': patient_metrics.get('PSV_MCA', float('nan')), 'PSV_AO': patient_metrics.get('PSV_AO', float('nan')), 'EDV_UA': patient_metrics.get('EDV_UA', float('nan')), 'EDV_MCA': patient_metrics.get('EDV_MCA', float('nan')), 'EDV_AO': patient_metrics.get('EDV_AO', float('nan')), 'DV_S_peak': patient_metrics.get('DV_S_peak', float('nan')), 'DV_D_peak': patient_metrics.get('DV_D_peak', float('nan')), 'DV_a_wave': patient_metrics.get('DV_a_wave', float('nan'))})

    results_json = {
        'patient': {
            'study_id': patient_id,
            'GA_weeks': patient_ga,
            'CPR': patient_cpr,
            'is_iugr': patient_is_iugr,
            'psv_bpm_by_metric': psv_bpm_by_metric,
        },
        'targets': targets,
        'report_only_targets': report_only_targets,
        'patient_metrics': patient_metrics,
        'excluded_from_optimization': [],
        'baseline': {
            'parameters': baseline_parameters,
            'parameters_effective_for_simulation': baseline_parameters,
            'outputs_raw': raw_outputs,
            'outputs_with_velocity': outputs_with_velocity,
            'vessel_radii': vessel_radii,
            'cco': {
                'cco_sim_ml_min': cco_sim,
                'co_lv_ml_min': co_lv,
                'co_rv_ml_min': co_rv,
                'cco_target_ml_min': cco_target,
                'cco_target_source': cco_target_source,
            },
            'coronary': {
                'fraction_sim': coronary_fraction,
                'fraction_pct': coronary_fraction * 100.0 if np.isfinite(coronary_fraction) else float('nan'),
                'q_cor_mean_ml_s': q_cor_mean,
                'q_lvo_mean_ml_s': q_lvo_mean,
                'q_rvo_mean_ml_s': q_rvo_mean,
                'target_fraction': 0.03,
            },
            'dominance': {
                'rv_lv_ratio': dominance_ratio,
                'co_lv_ml_min': co_lv,
                'co_rv_ml_min': co_rv,
                'target_ratio': dominance_target,
            },
        },
        'optimized': {
            'parameters': baseline_parameters,
            'parameters_effective_for_simulation': baseline_parameters,
            'derived_rc_coupled_parameters': {},
            'parameter_ratios': {k: 1.0 for k in baseline_parameters},
            'outputs_raw': raw_outputs,
            'outputs_with_velocity': outputs_with_velocity,
            'vessel_radii': vessel_radii,
            'final_loss': final_loss,
            'cco': {
                'cco_sim_ml_min': cco_sim,
                'co_lv_ml_min': co_lv,
                'co_rv_ml_min': co_rv,
                'cco_target_ml_min': cco_target,
                'cco_target_source': cco_target_source,
            },
            'coronary': {
                'fraction_sim': coronary_fraction,
                'fraction_pct': coronary_fraction * 100.0 if np.isfinite(coronary_fraction) else float('nan'),
                'q_cor_mean_ml_s': q_cor_mean,
                'q_lvo_mean_ml_s': q_lvo_mean,
                'q_rvo_mean_ml_s': q_rvo_mean,
                'target_fraction': 0.03,
            },
            'dominance': {
                'rv_lv_ratio': dominance_ratio,
                'co_lv_ml_min': co_lv,
                'co_rv_ml_min': co_rv,
                'target_ratio': dominance_target,
            },
            'womersley': womersley_section,
        },
        'constraints': {
            'cco': {
                'type': 'cco_stability',
                'use_cco_constraint': True,
                'lambda_cco': 1.0,
                'target_mode': 'baseline',
                'cco_target_source': 'baseline',
                'ga_weeks': patient_ga,
                'cco_target_ml_min': cco_target,
                'cco_baseline_ml_min': cco_sim,
            },
            'coronary': {
                'type': 'coronary_flow_fraction',
                'use_coronary_constraint': True,
                'lambda_cor': 1.0,
                'coronary_target_fraction': 0.03,
                'coronary_target_pct': 3.0,
            },
            'dominance': {
                'type': 'rv_lv_dominance',
                'use_dominance_constraint': True,
                'lambda_dom': 1.0,
                'dominance_target': dominance_target,
                'baseline_rv_lv_ratio': dominance_ratio,
            },
            'pressure': {
                'type': 'mean_atrial_pressure_ordering',
                'use_pressure_constraint': True,
                'lambda_pressure': 10.0,
                'rule': 'mean_LA_pressure_mmHg < mean_RA_pressure_mmHg',
            },
            'ventricular': {
                'type': 'ventricular_edv_ef',
                'use_ventricular_constraint': True,
                'lambda_ventricular': 2.0,
                'ef_min_target': 0.6,
                'lv_edv_target_ml': None,
                'rv_edv_target_ml': None,
            },
            'ga_param': {
                'type': 'ga_scaled_parameter_anchor',
                'use_ga_param_reg': bool(args.ga is not None),
                'lambda_ga': 0.5,
                'sigma_ga_weeks': 5.0,
                'ga_weeks': patient_ga,
                'ga_ref_weeks': 36.0,
                'ga_weight': float('nan'),
                'effective_lambda': float('nan'),
            },
            'sa_rc_coupling': {
                'type': 'rc_tau_preservation',
                'enabled': True,
                'pairs': [
                    {'R_param': 'Parameters.Rpa', 'C_param': 'Parameters.Cpa', 'nominal_R': baseline_parameters.get('Parameters.Rpa'), 'nominal_C': baseline_parameters.get('Parameters.Cpa'), 'tau_nominal': _safe_float(baseline_parameters.get('Parameters.Rpa')) * _safe_float(baseline_parameters.get('Parameters.Cpa'))},
                    {'R_param': 'Parameters.Rplac', 'C_param': 'Parameters.Cplac', 'nominal_R': baseline_parameters.get('Parameters.Rplac'), 'nominal_C': baseline_parameters.get('Parameters.Cplac'), 'tau_nominal': _safe_float(baseline_parameters.get('Parameters.Rplac')) * _safe_float(baseline_parameters.get('Parameters.Cplac'))},
                    {'R_param': 'Parameters.Rplac_prox', 'C_param': 'Parameters.Cfoo', 'nominal_R': baseline_parameters.get('Parameters.Rplac_prox'), 'nominal_C': None, 'tau_nominal': float('nan')},
                    {'R_param': 'Parameters.Rua', 'C_param': 'Parameters.Cua', 'nominal_R': baseline_parameters.get('Parameters.Rua'), 'nominal_C': baseline_parameters.get('Parameters.Cua'), 'tau_nominal': _safe_float(baseline_parameters.get('Parameters.Rua')) * _safe_float(baseline_parameters.get('Parameters.Cua'))},
                ],
            },
            'sa_other_constraints': {
                'scale_together_groups': [],
                'symmetry_constraints': [],
                'temporal_constraints': [],
                'hierarchy_constraints': [],
                'sum_equality_constraints': [],
                'approximation_constraints': [],
            },
        },
        'regularization': {
            'use_sarcomere_reg': False,
            'lambda_sarc': 0.5,
            'sarc_band_factor': 2.0,
            'use_param_reg': True,
            'lambda_reg': 0.1,
            'use_brain_symmetry': True,
            'lambda_brain': 0.2,
        },
        'optimization': {
            'algorithm': 'baseline',
            'n_parameters': len(baseline_parameters),
            'parameter_names': list(baseline_parameters.keys()),
            'actual_evals': 0,
            'n_generations': 0,
            'elapsed_seconds': float('nan'),
            'seed': None,
            'sigma0': None,
            't_final': args.tfinal,
            'sim_timeout_s': None,
        },
    }

    # choose output path: user-provided or default timestamped folder in Optimization/results/
    if args.out_json:
        outp = args.out_json
        out_dir = os.path.dirname(outp) or '.'
        out_dir = Path(out_dir)
    else:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_stem = Path(model_path).stem
        out_dir = PROJECT_ROOT / 'Optimization' / 'results' / f"{model_stem}_baseline_{stamp}"
        outp = os.path.join(str(out_dir), 'optimization_results.json')
        out_dir = Path(out_dir)

    try:
        if out_dir and not out_dir.exists():
            os.makedirs(str(out_dir), exist_ok=True)
        with open(outp, 'w', encoding='utf-8') as fh:
            json.dump(_json_ready(results_json), fh, indent=2)
        print(f'JSON results written to {outp}')
        # also save npz if user asked
        if args.out:
            npz_path = os.path.join(str(out_dir), Path(args.out).name)
            save_dict = {'t': ms.t}
            for k, v in results.items():
                key = k.replace(':', '__')
                save_dict[key] = v
            if 'ai_psv' in locals():
                save_dict['ai_psv'] = ai_psv
            if 'ai_edv' in locals():
                save_dict['ai_edv'] = ai_edv
            if 'aov_metrics' in locals():
                save_dict['aov_metrics'] = aov_metrics
            if 'pv_metrics' in locals():
                save_dict['pv_metrics'] = pv_metrics
            if 'ua_metrics' in locals():
                save_dict['ua_metrics'] = ua_metrics
            if 'mca_metrics' in locals():
                save_dict['mca_metrics'] = mca_metrics
            np.savez(npz_path, **save_dict)
            print(f'NPZ results saved to {npz_path}')
    except Exception as exc:
        print(f'Failed to write JSON results: {exc}', file=sys.stderr)

    # Compute velocity biomarkers correctly
    hr_bpm = 60.0 / period if np.isfinite(period) and period > 1e-12 else 140.0
    
    # 1. UA config and velocity
    try:
        ua_vessel = build_umbilical_artery_config(ga_weeks=args.ga, is_iugr=False, model=ms, t_final=args.tfinal, name='UA_cycle_velocity')
    except Exception:
        ua_vessel = VesselConfig(name='UA_cycle_velocity', diameter_cm=0.30, methodology='static_parabolic')
    
    # 2. MCA config and velocity
    try:
        from Optimization.compute_radius import compute_mca_diameter_cm
        mca_diameter_cm = compute_mca_diameter_cm(args.ga, is_iugr=False, model=ms, t_final=args.tfinal)
    except Exception:
        mca_diameter_cm = 0.25
    mca_vessel = VesselConfig(name='MCA_cycle_velocity', diameter_cm=mca_diameter_cm, methodology='dynamic_womersley')
    
    # 3. DV config and velocity
    try:
        dv_vessel = build_ductus_venosus_config(ga_weeks=args.ga, is_iugr=False, model=ms, t_final=args.tfinal, name='DV_cycle_velocity')
    except Exception:
        dv_vessel = VesselConfig(name='DV_cycle_velocity', diameter_cm=0.141, methodology='dynamic_womersley')
        
    # 4. AoI config and velocity
    try:
        ai_vessel = build_aorta_config(segment='ai', model=ms, t_final=args.tfinal, name='AI_cycle_velocity')
    except Exception:
        ai_vessel = VesselConfig(name='AI_cycle_velocity', diameter_cm=0.395, methodology='dynamic_womersley')

    mask = last_cycle_mask(time, period)
    if mask.sum() < 4:
        mask = np.ones(time.size, dtype=bool)

    ua_velocity = convert_flow_to_velocity(ua_flow / 2.0, ua_vessel, hr_bpm=hr_bpm) if ua_flow is not None else None
    mca_velocity = convert_flow_to_velocity(mca_flow, mca_vessel, hr_bpm=hr_bpm) if mca_flow is not None else None
    dv_velocity = convert_flow_to_velocity(dv_flow, dv_vessel, hr_bpm=hr_bpm) if dv_flow is not None else None
    ai_velocity = convert_flow_to_velocity(ai_flow, ai_vessel, hr_bpm=hr_bpm) if ai_flow is not None else None

    # Calculate metrics
    def get_pi_ri_psv_edv(v_wave):
        if v_wave is None:
            return float('nan'), float('nan'), float('nan'), float('nan')
        v_cycle = v_wave[mask]
        psv = float(np.max(v_cycle))
        edv = float(np.min(v_cycle))
        mean_v = float(np.mean(v_cycle))
        pi = (psv - edv) / abs(mean_v) if abs(mean_v) > 1e-9 else float('nan')
        ri = (psv - edv) / psv if psv > 1e-9 else float('nan')
        return pi, ri, psv, edv

    ua_pi, ua_ri, ua_psv, ua_edv = get_pi_ri_psv_edv(ua_velocity)
    mca_pi, mca_ri, mca_psv, mca_edv = get_pi_ri_psv_edv(mca_velocity)
    ai_pi, ai_ri, ai_psv, ai_edv = get_pi_ri_psv_edv(ai_velocity)
    cpr = mca_pi / ua_pi if np.isfinite(ua_pi) and ua_pi > 1e-9 else float('nan')

    if dv_velocity is not None:
        dv_v_cycle = dv_velocity[mask]
        pk_indices = []
        for i in range(1, len(dv_v_cycle) - 1):
            if dv_v_cycle[i] > dv_v_cycle[i - 1] and dv_v_cycle[i] > dv_v_cycle[i + 1]:
                pk_indices.append(i)
        pk_indices = sorted(pk_indices, key=lambda idx: dv_v_cycle[idx], reverse=True)
        if len(pk_indices) >= 2:
            first_two = sorted(pk_indices[:2])
            dv_s = dv_v_cycle[first_two[0]]
            dv_d = dv_v_cycle[first_two[1]]
        else:
            dv_s = np.max(dv_v_cycle)
            dv_d = np.percentile(dv_v_cycle, 75)
        dv_a = np.min(dv_v_cycle)
        dv_pi = (max(dv_s, dv_d) - dv_a) / ((dv_s + dv_d) / 2.0) if abs(dv_s + dv_d) > 1e-9 else float('nan')
        dv_ri = (max(dv_s, dv_d) - dv_a) / max(dv_s, dv_d) if max(dv_s, dv_d) > 1e-9 else float('nan')
    else:
        dv_s = dv_d = dv_a = dv_pi = dv_ri = float('nan')

    # Formatting Biomarker Report
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("CLINICAL BIOMARKERS REPORT (BASELINE)")
    report_lines.append(f"Model GA: {args.ga:.1f} weeks")
    report_lines.append(f"Heart Rate: {hr_bpm:.1f} bpm (Period: {period:.4f}s)")
    report_lines.append("=" * 70)
    report_lines.append(f"{'Vessel':<10} | {'PI':<8} | {'RI':<8} | {'PSV/S (cm/s)':<12} | {'EDV/D (cm/s)':<12} | {'a-wave (cm/s)':<13}")
    report_lines.append("-" * 70)
    
    def fmt_val(v):
        return f"{v:.4f}" if np.isfinite(v) else "n/a"
        
    report_lines.append(f"{'UA':<10} | {fmt_val(ua_pi):<8} | {fmt_val(ua_ri):<8} | {fmt_val(ua_psv):<12} | {fmt_val(ua_edv):<12} | {'-':<13}")
    report_lines.append(f"{'MCA':<10} | {fmt_val(mca_pi):<8} | {fmt_val(mca_ri):<8} | {fmt_val(mca_psv):<12} | {fmt_val(mca_edv):<12} | {'-':<13}")
    report_lines.append(f"{'AoI':<10} | {fmt_val(ai_pi):<8} | {fmt_val(ai_ri):<8} | {fmt_val(ai_psv):<12} | {fmt_val(ai_edv):<12} | {'-':<13}")
    report_lines.append(f"{'DV':<10} | {fmt_val(dv_pi):<8} | {fmt_val(dv_ri):<8} | {fmt_val(dv_s):<12} | {fmt_val(dv_d):<12} | {fmt_val(dv_a):<13}")
    report_lines.append("-" * 70)
    report_lines.append(f"CPR (MCA PI / UA PI): {fmt_val(cpr)} (dimensionless)")
    report_lines.append("=" * 70)
    report_lines.append("VESSEL RADII")
    report_lines.append(f"{'Vessel':<10} | {'Radius (cm)':<12} | {'Radius (mm)':<12} | {'Methodology':<18}")
    report_lines.append("-" * 70)
    for vessel_label in ('UA', 'MCA', 'AoI', 'DV'):
        radius_info = vessel_radii.get(vessel_label, {})
        report_lines.append(
            f"{vessel_label:<10} | "
            f"{fmt_val(_safe_float(radius_info.get('radius_cm'))):<12} | "
            f"{fmt_val(_safe_float(radius_info.get('radius_mm'))):<12} | "
            f"{str(radius_info.get('methodology', 'n/a')):<18}"
        )
    report_lines.append("=" * 70)
    
    report_text = "\n".join(report_lines)
    print("\n" + report_text + "\n")

    # Save biomarker report to file
    try:
        report_file_path = out_dir / "biomarker_report.txt"
        with open(report_file_path, "w") as f:
            f.write(report_text)
        print(f"Biomarker report saved to: {report_file_path}")
    except Exception as exc:
        print(f"Failed to write biomarker report: {exc}", file=sys.stderr)

    # Generate baseline plots like in analyze.py
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print("Generating 8 baseline figures...")
    try:
        # Detail mask for last 1 cycle
        detail_mask = last_cycle_mask(time, period)
        if detail_mask.sum() < 4:
            detail_mask = np.ones(time.size, dtype=bool)
        run_baseline_plots(ms, out_dir, period, time, detail_mask, timestamp)
        print("Figures generated successfully.")
    except Exception as e:
        print(f"Error generating baseline figures: {e}", file=sys.stderr)

    print("Generating PDF from images...")
    try:
        pdf_path = build_pdf_for_folder(out_dir, overwrite=True)
        print(f"PDF generated at: {pdf_path}")
    except Exception as e:
        print(f"Error generating PDF: {e}", file=sys.stderr)


if __name__ == '__main__':
    main()
