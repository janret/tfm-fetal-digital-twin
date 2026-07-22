import sys
import atexit
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Ensure local project package can be imported regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_run_logging():
    logs_dir = REPO_ROOT / 'R_plac_augmentation' / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"R_plac_augmentation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_file = open(log_path, 'w', buffering=1, encoding='utf-8')
    sys.stdout = TeeStream(original_stdout, log_file)
    sys.stderr = TeeStream(original_stderr, log_file)

    def close_log_file():
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        try:
            log_file.flush()
        except ValueError:
            # File may already be closed during interpreter shutdown.
            pass
        else:
            log_file.close()

    atexit.register(close_log_file)
    print(f"Logging terminal output to: {log_path}")


def get_output_paths():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plots_dir = REPO_ROOT / 'R_plac_augmentation' / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    return timestamp, plots_dir


setup_run_logging()
RUN_TIMESTAMP, PLOTS_DIR = get_output_paths()

import libcellmlSolver

import libcellmlSolver.libcellMLWrapper, libcellmlSolver.model

path_model = REPO_ROOT / 'model_fetal_36' / 'Main.cellml'
sundials_include_path = REPO_ROOT / 'include'
sundials_lib_path = REPO_ROOT / 'lib'

wrapper = libcellmlSolver.libcellMLWrapper.LibcellMLWrapper.createFromCellML(path_model, 
                                                                             sundials_include_path=str(sundials_include_path),
                                                                             sundials_lib_path=str(sundials_lib_path))

m = libcellmlSolver.model.ModelSolver(wrapper = wrapper)

m.solve(tFinal = 50)

# 1. Get original placental resistance
original_rplac = m.getConstant('Parameters', 'Rplac')
print(f"Original Placental Resistance: {original_rplac}")

# 2. Simulation Setup
multipliers = [1, 2, 3, 5]
results = {}
cycle_duration = m.getConstant('Parameters', 'T')
cycle_starts = np.arange(0, 50, cycle_duration)

# 3. Run Simulations
for mult in multipliers:
    print(f"Simulating with {mult}x Resistance...")
    new_rplac = original_rplac * mult
    m.setConstantOrState0('Parameters', 'Rplac', new_rplac)
    m.solve(tFinal = 50)
    
    # Store results for the last 2 seconds (approx one cycle)
    mask = (m.t >= 48) & (m.t <= 50)
    t_cycle = m.t[mask]
    
    # Variables
    ua_qo = m.getVariable('UA_RC', 'Qo')[mask]
    try:
        ua_qi = m.getVariable('UA_RC', 'Qi')[mask]
    except:
        # Fallback if Qi is not directly available in UA_RC, try upstream
        try:
             ua_qi = m.getVariable('Bif_AOin_LEG1out_UA2out', 'Qo2')[mask]
        except:
             ua_qi = np.zeros_like(ua_qo) # Placeholder
             print("Warning: Could not find UA Qi")

    ua_pi = m.getVariable('UA_RC', 'Pi')[mask]
    lv_pi = m.getVariable('LV', 'Pi')[mask]
    rv_pi = m.getVariable('RV', 'Pi')[mask]
    lv_vcav = m.getVariable('LV', 'Vcav')[mask]
    rv_vcav = m.getVariable('RV', 'Vcav')[mask]
    
    
    # === Cerebral Blood Flow (CBF) Calculation ===
    # Extract Internal Carotid Artery (ICA) flows - these feed the brain
    try:
        ica_left_qo = m.getVariable('ICaroAL_RCL', 'Qo')[mask]
        ica_left_pi = m.getVariable('ICaroAL_RCL', 'Pi')[mask]
    except:
        ica_left_qo = np.zeros_like(ua_qo)
        ica_left_pi = np.zeros_like(ua_pi)
        print("Warning: Could not find Left ICA flow/pressure")
    
    try:
        ica_right_qo = m.getVariable('ICaroAR_RCL', 'Qo')[mask]
        ica_right_pi = m.getVariable('ICaroAR_RCL', 'Pi')[mask]
    except:
        ica_right_qo = np.zeros_like(ua_qo)
        ica_right_pi = np.zeros_like(ua_pi)
        print("Warning: Could not find Right ICA flow/pressure")
    
    # Calculate CBF following 0D lumped model methodology:
    # 1. Total ICA flow
    Q_ICA_total = ica_left_qo + ica_right_qo
    
    # 2. Apply MCA distribution factor (75% of ICA flow goes to MCA)
    Q_MCA = 0.75 * Q_ICA_total
    
    # 3. Apply vertebral artery correction factor (74.3%)
    # Since model doesn't include vertebral arteries, correct for total cerebral supply
    CBF = Q_MCA / 0.743  # mL/s instantaneous
    
    # 4. Calculate mean cerebral pressure
    P_cerebral_mean = (np.mean(ica_left_pi) + np.mean(ica_right_pi)) / 2
    
    # 5. Calculate mean CBF over the cardiac cycle
    CBF_mean = np.mean(CBF)  # mL/s
    CBF_mean_ml_min = CBF_mean * 60  # Convert to mL/min
    
    # === Cardiac Output (CO) Calculation ===
    # Extract valve flows over the entire cardiac cycle (not just last 2s)
    # Need to integrate over ONE complete cardiac cycle for stroke volume
    
    # Find the last complete cardiac cycle
    last_cycle_start = cycle_starts[-2] if len(cycle_starts) >= 2 else cycle_starts[-1]
    last_cycle_end = cycle_starts[-1]
    cycle_mask = (m.t >= last_cycle_start) & (m.t < last_cycle_end)
    t_one_cycle = m.t[cycle_mask]
    
    # Get valve flows: LV.Qo is aortic valve flow, RV.Qo is pulmonary valve flow
    lv_qo = m.getVariable('LV', 'Qo')[cycle_mask]  # Aortic valve flow
    rv_qo = m.getVariable('RV', 'Qo')[cycle_mask]  # Pulmonary valve flow
    
    # Integrate over one cardiac cycle to get stroke volumes (mL)
    # Note: Qo is in mL/s, so integral over time gives mL
    SV_LV = np.trapezoid(lv_qo, t_one_cycle)  # Left ventricle stroke volume (mL)
    SV_RV = np.trapezoid(rv_qo, t_one_cycle)  # Right ventricle stroke volume (mL)
    
    # Calculate cardiac outputs (mL/min)
    heart_rate = 60.0 / cycle_duration  # beats per minute
    CO_LV = SV_LV * heart_rate  # Left ventricle cardiac output (mL/min)
    CO_RV = SV_RV * heart_rate  # Right ventricle cardiac output (mL/min)
    CO_combined = SV_LV + SV_RV  # Combined stroke volume per beat (mL)
    CO_combined_per_min = CO_combined * heart_rate  # Combined CO (mL/min)
    
    # Physiological validation
    ventricular_balance = SV_RV / SV_LV if SV_LV > 0 else 0
    
    # Calculate Pulsatility Index (PI) for UA and MCA flows
    # PI = (Max - Min) / Mean
    placental_bf_mean_ml_s = np.mean(ua_qo)
    PI_UA = (np.max(ua_qo) - np.min(ua_qo)) / placental_bf_mean_ml_s if abs(placental_bf_mean_ml_s) > 1e-12 else np.nan

    mca_flow = Q_MCA
    mca_mean_flow = np.mean(mca_flow)
    PI_MCA = (np.max(mca_flow) - np.min(mca_flow)) / mca_mean_flow if abs(mca_mean_flow) > 1e-12 else np.nan
    CPR = PI_MCA / PI_UA if (not np.isnan(PI_UA) and abs(PI_UA) > 1e-12) else np.nan

    # Placental blood flow (using umbilical artery mean flow as placental perfusion proxy)
    placental_bf_mean_ml_min = placental_bf_mean_ml_s * 60.0
    
    # Keep common carotid artery for plotting (legacy compatibility)
    try:
        ccaro_qo = m.getVariable('CCaroAR_RC', 'Qo')[mask]
    except:
        ccaro_qo = ica_right_qo  # Use ICA if CCA not available
    
    results[mult] = {
        't': t_cycle,
        'ua_qo': ua_qo,
        'ua_qi': ua_qi,
        'ua_pi': ua_pi,
        'lv_pi': lv_pi,
        'rv_pi': rv_pi,
        'lv_vcav': lv_vcav,
        'rv_vcav': rv_vcav,
        'ccaro_qo': ccaro_qo,
        'PI_UA': PI_UA,
        'PI_MCA': PI_MCA,
        'CPR': CPR,
        'placental_bf_mean_ml_s': placental_bf_mean_ml_s,
        'placental_bf_mean_ml_min': placental_bf_mean_ml_min,
        # Cerebral Blood Flow metrics
        'CBF': CBF,  # Instantaneous CBF waveform (mL/s)
        'CBF_mean': CBF_mean_ml_min,  # Mean CBF over cycle (mL/min)
        'P_cerebral': P_cerebral_mean,  # Mean cerebral pressure (mmHg)
        'Q_ICA_left': ica_left_qo,  # Left ICA flow waveform
        'Q_ICA_right': ica_right_qo,  # Right ICA flow waveform
        # Cardiac Output metrics
        'SV_LV': SV_LV,  # Left ventricle stroke volume (mL)
        'SV_RV': SV_RV,  # Right ventricle stroke volume (mL)
        'CO_LV': CO_LV,  # Left ventricle CO (mL/min)
        'CO_RV': CO_RV,  # Right ventricle CO (mL/min)
        'CO_combined': CO_combined_per_min,  # Combined CO (mL/min)
        'ventricular_balance': ventricular_balance,  # SV_RV/SV_LV ratio
    }

# 3b. Print computed metrics
print("\n" + "="*80)
print("CEREBRAL/PLACENTAL FLOW, CPR, AND CARDIAC OUTPUT (CO) METRICS")
print("="*80)

for mult in multipliers:
    print(f"\n{mult}x Placental Resistance:")
    print("-" * 60)
    
    # Cerebral Blood Flow
    print(f"  Cerebral Blood Flow (CBF):        {results[mult]['CBF_mean']:>8.2f} mL/min")
    print(f"  Mean Cerebral Pressure:           {results[mult]['P_cerebral']:>8.2f} mmHg")
    print(f"  UA Pulsatility Index (PI_UA):     {results[mult]['PI_UA']:>8.3f}")
    print(f"  MCA Pulsatility Index (PI_MCA):   {results[mult]['PI_MCA']:>8.3f}")
    print(f"  Cerebro-placental Ratio (CPR):    {results[mult]['CPR']:>8.3f}")
    print(f"  Placental Blood Flow:             {results[mult]['placental_bf_mean_ml_s']:>8.3f} mL/s")
    print(f"  Placental Blood Flow:             {results[mult]['placental_bf_mean_ml_min']:>8.2f} mL/min")
    
    # Cardiac Output
    print(f"  Left Ventricle Stroke Volume:     {results[mult]['SV_LV']:>8.3f} mL")
    print(f"  Right Ventricle Stroke Volume:    {results[mult]['SV_RV']:>8.3f} mL")
    print(f"  Ventricular Balance (RV/LV):      {results[mult]['ventricular_balance']:>8.3f}")
    print(f"  Left Ventricle CO:                {results[mult]['CO_LV']:>8.2f} mL/min")
    print(f"  Right Ventricle CO:               {results[mult]['CO_RV']:>8.2f} mL/min")
    print(f"  Combined Cardiac Output:          {results[mult]['CO_combined']:>8.2f} mL/min")
    
    # Physiological validation
    cbf_fraction = (results[mult]['CBF_mean'] / results[mult]['CO_combined']) * 100 if results[mult]['CO_combined'] > 0 else 0
    print(f"  CBF as % of Combined CO:          {cbf_fraction:>8.2f} %")
    
    # Validation warnings for baseline (1x)
    if mult == 1:
        print(f"\n  Physiological Validation (Baseline):")
        if 400 <= results[mult]['CO_combined'] <= 600:
            print(f"    ✓ Combined CO in healthy range (400-600 mL/min)")
        else:
            print(f"    ⚠ Combined CO outside healthy range (400-600 mL/min)")
        
        if 0.9 <= results[mult]['ventricular_balance'] <= 1.1:
            print(f"    ✓ Ventricular balance healthy (0.9-1.1)")
        else:
            print(f"    ⚠ Ventricular disproportion detected")
        
        if 15 <= cbf_fraction <= 25:
            print(f"    ✓ CBF fraction of CO in healthy range (15-25%)")
        else:
            print(f"    ⚠ CBF fraction outside typical range (15-25%)")

print("\n" + "="*80)

# 4. Plot Results
# Figure 1: Ventricle Plots
fig1, axes1 = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
fig1.suptitle('Ventricle Plots')

# Plot LV Pressure
for mult in multipliers:
    axes1[0].plot(results[mult]['t'], results[mult]['lv_pi'], label=f'{mult}x')
axes1[0].set_title('Left Ventricle Pressure')
axes1[0].set_ylabel('Pressure (mmHg)')
axes1[0].legend()

# Plot RV Pressure
for mult in multipliers:
    axes1[1].plot(results[mult]['t'], results[mult]['rv_pi'], label=f'{mult}x')
axes1[1].set_title('Right Ventricle Pressure')
axes1[1].set_ylabel('Pressure (mmHg)')
axes1[1].legend()

# Plot LV Volume
for mult in multipliers:
    axes1[2].plot(results[mult]['t'], results[mult]['lv_vcav'], label=f'{mult}x')
axes1[2].set_title('Left Ventricle Volume')
axes1[2].set_ylabel('Volume (mL)')
axes1[2].legend()

# Plot RV Volume
for mult in multipliers:
    axes1[3].plot(results[mult]['t'], results[mult]['rv_vcav'], label=f'{mult}x')
axes1[3].set_title('Right Ventricle Volume')
axes1[3].set_ylabel('Volume (mL)')
axes1[3].set_xlabel('Time (s)')
axes1[3].legend()

for ax in axes1:
    ax.set_xlim(48, 50)
    for t in cycle_starts:
        if t >= 48 and t <= 50:
            ax.axvline(x=t, color='k', linestyle='--', alpha=0.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

fig1_path = PLOTS_DIR / f"ventricle_plots_{RUN_TIMESTAMP}.png"
fig1.savefig(fig1_path, dpi=300, bbox_inches='tight')
print(f"Saved figure: {fig1_path}")


# Figure 2: Other Plots
fig2, axes2 = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
fig2.suptitle('Other Plots')

# Plot UA Flow Out (Qo)
for mult in multipliers:
    axes2[0].plot(results[mult]['t'], results[mult]['ua_qo'], label=f'{mult}x (PI_UA={results[mult]["PI_UA"]:.2f})')
axes2[0].set_title('Umbilical Artery Flow Out (Qo) with PI_UA from waveform')
axes2[0].set_ylabel('Flow (mL/s)')
axes2[0].legend()

# Plot UA Flow In (Qi)
for mult in multipliers:
    axes2[1].plot(results[mult]['t'], results[mult]['ua_qi'], label=f'{mult}x')
axes2[1].set_title('Umbilical Artery Flow In (Qi)')
axes2[1].set_ylabel('Flow (mL/s)')
axes2[1].legend()

# Plot UA Inlet Pressure (Pi)
for mult in multipliers:
    axes2[2].plot(results[mult]['t'], results[mult]['ua_pi'], label=f'{mult}x')
axes2[2].set_title('Umbilical Artery Inlet Pressure (Pi)')
axes2[2].set_ylabel('Pressure (mmHg)')
axes2[2].legend()

# Plot Cerebral Blood Flow (CBF) - Calculated with corrections
for mult in multipliers:
    axes2[3].plot(results[mult]['t'], results[mult]['CBF'], label=f'{mult}x (Mean: {results[mult]["CBF_mean"]:.1f} mL/min)')
axes2[3].set_title('Cerebral Blood Flow (CBF) - Corrected for MCA and Vertebral Arteries')
axes2[3].set_ylabel('CBF (mL/s)')
axes2[3].set_xlabel('Time (s)')
axes2[3].legend()


for ax in axes2:
    ax.set_xlim(48, 50)
    for t in cycle_starts:
        if t >= 48 and t <= 50:
            ax.axvline(x=t, color='k', linestyle='--', alpha=0.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])

fig2_path = PLOTS_DIR / f"other_plots_{RUN_TIMESTAMP}.png"
fig2.savefig(fig2_path, dpi=300, bbox_inches='tight')
print(f"Saved figure: {fig2_path}")

plt.close(fig1)
plt.close(fig2)

# 5. Restore original placental resistance
m.setConstantOrState0('Parameters', 'Rplac', original_rplac)
print(f"Restored Placental Resistance: {m.getConstant('Parameters', 'Rplac')}")
