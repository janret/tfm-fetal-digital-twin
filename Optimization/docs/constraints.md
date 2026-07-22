> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Optimization Constraints Reference

This document provides a comprehensive overview of all constraints and penalty functions applied during the optimization process, as defined in [constraints.py](constraints.py), [metrics.py](metrics.py), and [optimise.py](optimise.py). 

These constraints are divided into two main categories:
1. **Structural Parameter Constraints**: Hard mathematical relations applied directly to parameter updates before simulation.
2. **Objective/Loss Penalty Terms**: Soft constraints implemented as penalty terms added to the optimization loss function.

---

## 1. Structural Parameter Constraints (Pre-Simulation)

These constraints are applied inside `_apply_sa_constraints` in [constraints.py](constraints.py#L319) immediately before the model solver is initialized. They translate, couple, or limit the optimizer's parameters to ensure physiological consistency.

### A. R-C Coupling (Sensitivity Analysis)
To maintain the nominal time constant of key vascular beds, specific resistance ($R$) and compliance ($C$) parameters are coupled. When the optimizer proposes a new resistance value, the corresponding compliance is automatically adjusted to preserve the baseline $\tau = R \times C$.

* **Equation**: 
  $$C_{\text{new}} = \frac{\tau_{\text{nominal}}}{R_{\text{new}}}$$
* **Coupling Pairs**:
  * `Parameters.Rplac` $\leftrightarrow$ `Parameters.Cplac`
  * `Parameters.Rplac_prox` $\leftrightarrow$ `Parameters.Cfoo`
  * `Parameters.Rua` $\leftrightarrow$ `Parameters.Cua`
  * `Parameters.Rpa` $\leftrightarrow$ `Parameters.Cpa`

### B. Scale-Together Groups
Parameters within the same functional group are scaled together dynamically using the first parameter in the group as the reference:
* When the reference parameter scales by a factor relative to its nominal value, all other group members are scaled by that same factor.

### C. Symmetry Constraints
Ensures structural symmetry by forcing specified parameter pairs to be equal to their arithmetic mean:
* **Equation**: 
  $$P_1 = P_2 = \frac{P_1 + P_2}{2}$$

### D. Temporal Constraints (Sum Limits)
Enforces a sum limit on temporal parameters (e.g., cardiac phase durations). If the sum of the components exceeds the limit:
* The component values are scaled down proportionally to fit within $95\%$ of the limit:
  $$\text{Scale Factor} = \frac{0.95 \times \text{Limit}}{\sum P_i}$$

### E. Hierarchy Constraints
Enforces strict directional inequalities between pairs of parameters (e.g., $P_{\text{left}} < P_{\text{right}}$ or $P_{\text{left}} > P_{\text{right}}$):
* If violated, the values are swapped or corrected using a margin factor ($0.95$ for upper limits, $1.05$ for lower limits) to enforce the inequality.

### F. Sum-Equality Constraints
Forces a target parameter to be exactly equal to the sum of a list of other parameters:
* **Equation**: 
  $$P_{\text{target}} = \sum P_{\text{parts}}$$

### G. Approximation Constraints
Similar to symmetry constraints; forces parameters to equal their mutual average.

---

## 2. Objective Loss Penalty Terms (During Optimisation Process)

These constraints are formulated as soft penalties added to the primary loss function in [optimise.py](optimise.py#L1410). They guide the optimizer by heavily penalizing unphysiological output states.

The total loss function is computed as:
$$J_{\text{loss}} = J_{\text{primary}} + \lambda_{\text{cco}} J_{\text{cco}} + \lambda_{\text{cor}} J_{\text{cor}} + \lambda_{\text{dom}} J_{\text{dom}} + \lambda_{\text{pressure}} J_{\text{pressure}} + \lambda_{\text{SV}} J_{\text{SV}} + \lambda_{\text{vent\_p}} J_{\text{vent\_p}} + \lambda_{\text{cardiac}} J_{\text{cardiac}} + \lambda_{\text{sarc}} J_{\text{sarc}} + \lambda_{\text{reg}} J_{\text{reg}} + \lambda_{\text{brain}} J_{\text{brain}} + \lambda_{\text{ga}} J_{\text{ga}}$$

Below are the details and **default weights ($\lambda$)** associated with each constraint term:

| Constraint Weight | Default Value | Target Constraint | Description |
| :--- | :--- | :--- | :--- |
| $\lambda_{\text{cco}}$ | `1.0` | **CCO Stability** | Penalizes deviations of Combined Cardiac Output from the baseline target. |
| $\lambda_{\text{cor}}$ | `1.0` | **Coronary Flow Fraction** | Penalizes deviation of coronary flow fraction from its physiological target (default $3\%$). |
| $\lambda_{\text{dom}}$ | `1.0` | **RV/LV Dominance** | Enforces the target ratio of Right Ventricular (RV) to Left Ventricular (LV) output. |
| $\lambda_{\text{pressure}}$ | `10.0` | **Inter-Atrial Pressure** | Penalizes states where mean Left Atrial Pressure is greater than or equal to mean Right Atrial Pressure. |
| $\lambda_{\text{SV}}$ | `10.0` | **Stroke Volume (LV/RV)** | Penalizes deviation of forward-integrated semilunar valve SV from baseline targets. |
| $\lambda_{\text{vent\_p}}$ | `5.0` | **Ventricular Pressure** | Keeps LV/RV peak pressure near 35 mmHg and last-cycle pressure waveforms close to baseline. |
| $\lambda_{\text{cardiac}}$ | `0.0` | **Cardiac Timing (ICT/ET)** | Legacy cardiac timing penalty weight when timing is not in the primary objective. |
| $\lambda_{\text{sarc}}$ | `0.5` | **Sarcomere Drift** | Penalizes deviations and drift of sarcomere lengths from normal ranges. |
| $\lambda_{\text{reg}}$ | `0.1` | **Parameter Regularization** | Sensitivity-weighted L2 penalty preventing overfitting of insensitive parameters. |
| $\lambda_{\text{brain}}$ | `0.2` | **Brain Symmetry** | Penalizes asymmetry between equivalent left and right carotid/cerebral parameters. |
| $\lambda_{\text{ga}}$ | `0.5` | **Gestational Age nominals** | Penalizes deviations from Gestational Age-specific nominal values. |

---

### A. Combined Cardiac Output (CCO) Penalty ($J_{\text{cco}}$)
* **Goal**: Ensure the total combined cardiac output stays close to the baseline-derived target CCO (based on Gestational Age and fetal weight).
* **Formula**:
  $$J_{\text{cco}} = \left(\frac{\text{CCO}_{\text{sim}} - \text{CCO}_{\text{target}}}{\text{CCO}_{\text{target}}}\right)^2$$
* **Extraction**: $\text{CCO}_{\text{sim}} = \text{CO}_{\text{LV}} + \text{CO}_{\text{RV}}$, where flows are integrated using the trapezoidal rule over the ejection phase of the last complete cardiac cycle.

### B. Coronary Flow Fraction Penalty ($J_{\text{cor}}$)
* **Goal**: Maintain the coronary flow fraction near the physiological target (default $3\%$).
* **Formula**:
  $$J_{\text{cor}} = (\text{Fraction}_{\text{sim}} - \text{Fraction}_{\text{target}})^2$$
* **Extraction**: 
  $$\text{Fraction}_{\text{sim}} = \frac{\bar{Q}_{\text{coronary\_mean}}}{\bar{Q}_{\text{LVO\_mean}} + \bar{Q}_{\text{RVO\_mean}}}$$

### C. RV/LV Dominance Penalty ($J_{\text{dom}}$)
* **Goal**: Maintain the physiological ratio of Right Ventricular (RV) to Left Ventricular (LV) output.
* **Formula**:
  $$J_{\text{dom}} = \left(\frac{\text{Ratio}_{\text{sim}} - \text{Ratio}_{\text{target}}}{\text{Ratio}_{\text{target}}}\right)^2$$
  where $\text{Ratio}_{\text{sim}} = \text{CO}_{\text{RV}} / \text{CO}_{\text{LV}}$.

### D. Inter-Atrial Pressure Penalty ($J_{\text{pressure}}$)
* **Goal**: In fetal circulation, Right Atrial Pressure must exceed Left Atrial Pressure to maintain right-to-left shunting (e.g., through the foramen ovale).
* **Formula**:
  If $\text{Mean } P_{\text{LA}} \ge \text{Mean } P_{\text{RA}}$:
  $$J_{\text{pressure}} = \left(\frac{\text{Mean } P_{\text{LA}} - \text{Mean } P_{\text{RA}}}{\max(|\text{Mean } P_{\text{RA}}|, 1.0)}\right)^2$$
  *(If simulation values are missing/invalid, a constant penalty of $1000.0$ is applied).*

### E. Stroke Volume Penalty ($J_{\text{SV}}$) — forward semilunar flow
* **Goal**: Constrain actual hydrodynamic transport (stroke volume) rather than EF alone, which can be satisfied by shrinking EDV/ESV while keeping a nominal EF ratio.
* **Targets** (default from baseline simulation; CLI overrides: `--sv_lv_target`, `--sv_rv_target`, `--hr_target`):
  * $SV_{LV,\text{target}}$, $SV_{RV,\text{target}}$ (mL) — forward integration of AoV and PV flow over the last cardiac cycle.
  * $HR_{\text{target}} = 60/T$ (bpm) → $CCO_{\text{target}} = (SV_{LV,\text{target}} + SV_{RV,\text{target}}) \times HR_{\text{target}}$ (mL/min).
* **Flow signals**:
  * AoV / LV outflow: `Bif_LVin_AA1out_Coronary_2out.Qo1`
  * PV / RV outflow: `RV.Qo` or `Bif_PAin_LUNG1out_DA2out.Qo1`
* **Integration**: Trapezoidal rule on the last complete cycle; **forward SV** uses $\max(Q,0)$ before integration so artificial valve backflow during optimization does not reduce SV.
* **Formula**:
  $$J_{\text{SV}} = \left(\frac{SV_{LV,\text{sim}} - SV_{LV,\text{target}}}{SV_{LV,\text{target}}}\right)^2 + \left(\frac{SV_{RV,\text{sim}} - SV_{RV,\text{target}}}{SV_{RV,\text{target}}}\right)^2$$
  Loss contribution: $\lambda_{\text{SV}} \cdot J_{\text{SV}}$ (default $\lambda_{\text{SV}} = 10$).
* **Invalid states**: Non-finite or negative $SV_{\text{sim}}$ → per-ventricle penalty $1000$.
* **Monitoring**: Log $SV_{RV}/(SV_{LV}+SV_{RV})$ each generation (fetal reference ~55–60% RV dominance).
* **Implementation**: `extract_stroke_volumes_from_model`, `compute_stroke_volume_penalty` in [constraints.py](constraints.py).

### F. Ventricular Pressure Physiology Penalty ($J_{\text{vent\_p}}$)
* **Goal**: In near-term fetal circulation, LV and RV peak intracavitary pressures should stay near **35 mmHg**, and the full pressure waveform over the cardiac cycle should not drift far from the baseline (nominal) model—preventing Doppler-matched but hemodynamically absurd solutions.
* **Signals**: `LV.Pi` and `RV.Pi` (mmHg) from [Heart_cavities.cellml](../model_fetal_36/Heart_cavities.cellml), evaluated on the **last complete cardiac cycle** (same mask as CCO/coronary constraints).
* **Baseline capture**: At optimization start, baseline LV/RV pressure traces are stored from the nominal simulation and passed to every candidate evaluation.
* **Formulas** (per ventricle, LV + RV summed):
  * **Peak pressure** (normalized squared error vs target $P_{\text{peak}} = 35$ mmHg):
    $$J_{\text{peak}} = \sum_{c \in \{\text{LV},\text{RV}\}} \left(\frac{\max_t P_c(t) - P_{\text{peak}}}{P_{\text{peak}}}\right)^2$$
  * **Baseline waveform tracking** (MSE over the cycle, normalized by baseline peak-to-peak squared):
    $$J_{\text{wave}} = \sum_{c \in \{\text{LV},\text{RV}\}} \frac{\frac{1}{T}\int_0^T \left(P_c(t) - P_{c,\text{baseline}}(t)\right)^2 \, dt}{\left(\max P_{c,\text{baseline}} - \min P_{c,\text{baseline}}\right)^2 + 1}$$
  * **Total**: $J_{\text{vent\_p}} = J_{\text{peak}} + J_{\text{wave}}$
* **Both ventricles**: $J_{\text{peak}}$ and $J_{\text{wave}}$ are evaluated independently for **LV and RV** and then **summed**. The optimizer cannot satisfy the constraint by fixing only one ventricle at 35 mmHg while the other drifts.
* **Waveform denominator safety**: The scale uses $(\Delta P_{\text{baseline}})^2 + 1\ \text{mmHg}^2$ so a near-flat baseline ($\Delta P \approx 0$) cannot cause division blow-up.
* **Tuning $\lambda_{\text{vent\_p}}$** (default `5.0`):
  * If **Doppler targets worsen** while pressures look good → the pressure penalty is too strong; **lower** $\lambda_{\text{vent\_p}}$.
  * If **Doppler matches** but peak pressures drift far from 35 mmHg or waveforms distort → **raise** $\lambda_{\text{vent\_p}}$.
  * If the optimizer **stalls** (little progress, high ventricular-pressure penalty) → **lower** $\lambda_{\text{vent\_p}}$ or disable temporarily with `--no_ventricular_pressure_constraint`.
* **Implementation**: `extract_ventricular_pressure_baseline`, `compute_ventricular_pressure_penalty` in [constraints.py](constraints.py).
* **CLI**: `--lambda_ventricular_pressure`, `--ventricular_peak_target`, `--no_ventricular_pressure_constraint`.

### G. Cardiac Timing Penalty ($J_{\text{cardiac}}$) — Physical Triplet (ICT / ET / IRT)

* **Goal**: Match fetal tissue-Doppler / echocardiographic **LV cardiac time intervals** from [IMPACT_optimisation_patients.xlsx](data/IMPACT_optimisation_patients.xlsx). The objective uses the three **independent physical phase durations** that partition the cardiac cycle; MPI is logged only as a derived diagnostic.
* **Clinical columns** → model metrics:
  * `ICT` → `ICT_LV` (seconds) — **active** objective
  * `ET` → `ET_LV` (seconds) — **active** objective
  * `IRT` → `IRT_LV` (seconds) — **active** objective
  * `MPI` → `MPI_LV` (Tei index) — **report-only** (algebraically derived; zero new DOF)
* **Why MPI is omitted from the objective**: $\text{MPI} = (\text{ICT} + \text{IRT}) / \text{ET}$. Once ICT, ET, and IRT match, simulated MPI aligns with clinical MPI without double-counting.
* **Missing data**: If a patient row lacks ICT, ET, or IRT, only finite active targets are included; the penalty is averaged over the remaining active terms (no artificial skew).
* **Landmark extraction** (last complete cardiac cycle), implemented in [metrics.py](metrics.py):
  1. **Primary — valve state `xi`**:
     * Mitral (`LA.xi`): closed if $\xi < 0.1$, open if $\xi > 0.1$
     * Aortic (`LV.xi`): open if $\xi > 0.5$, closed if $\xi < 0.5$
     * Landmarks: $t_{\text{AV\_close}} \rightarrow t_{V\_open} \rightarrow t_{V\_close} \rightarrow t_{\text{AV\_open}}$
  * **Wrap-around**: If mitral re-open falls in the next cycle (common with last-cycle windows), the first mitral rise at cycle start is used as the IRT landmark.
* **Interval definitions** (seconds):
  $$\text{ICT} = t_{V\_open} - t_{AV\_close},\quad \text{ET} = t_{V\_close} - t_{V\_open},\quad \text{IRT} = t_{AV\_open} - t_{V\_close}$$
  $$\text{MPI} = \frac{\text{ICT} + \text{IRT}}{\text{ET}}$$
  Negative intervals are wrapped by adding $T_{\text{cycle}}$ (periodic correction).
* **Formula** (mean over active targets present for the patient):
  $$J_{\text{cardiac}} = \frac{1}{N} \sum_{k \in \{\text{ICT\_LV},\ \text{ET\_LV},\ \text{IRT\_LV}\}} w_k \left(\frac{x_{k,\text{sim}} - x_{k,\text{target}}}{x_{k,\text{target}}}\right)^2$$
  **Primary fit (default)**: ICT/ET/IRT contribute to the third biomarker group in `compute_grouped_biomarker_loss` with `--lambda_timing` (default `1.0`). MOO objective f₃ uses the same grouping.
  **Legacy penalty path**: $\lambda_{\text{cardiac}} \cdot J_{\text{cardiac}}$ when `--lambda_cardiac_timing > 0` and timing is not in the primary objective (default `0.0`).
* **Invalid extraction**: Non-finite timings or failed landmark detection → $J_{\text{cardiac}} = 1000$ (also triggers MOO hard constraint `g_timing`).
* **Monitoring**: Each evaluation logs simulated ICT/ET/IRT/MPI, extraction method (`xi` vs `flow`), and MPI consistency residual $\text{MPI}_{\text{sim}} - (\text{ICT}+\text{IRT})/\text{ET}$.
* **Optimized parameter (v1)**: `Parameters.p_trise_v` added to the active search space (±20% from SA config) alongside existing vascular afterload parameters.
* **Phase 2 (planned)**: Add `Parameters.p_td_v` when direct control of diastolic decay / lucitropy is required for IRT matching beyond vascular afterload and `p_trise_v`.
* **Implementation**: `compute_cardiac_time_intervals`, `compute_cardiac_time_intervals_from_model` in [metrics.py](metrics.py); `compute_cardiac_timing_penalty` in [constraints.py](constraints.py).
* **CLI**: `--lambda_timing`, `--lambda_cardiac_timing`, `--no_cardiac_timing_constraint`.

### H. Sarcomere Drift Penalty ($J_{\text{sarc}}$)
* **Goal**: Penalize deviation and drift of sarcomere lengths from normal physiological ranges.
* **Formula**: Calculated using `compute_sarcomere_penalty` based on cardiac cycle time-series.

### I. Sensitivity-Weighted Parameter Regularization ($J_{\text{reg}}$)
* **Goal**: Penalize parameter movements away from baseline values, weighted inversely by their sensitivity (using Sobol total sensitivity indices $S_{Ti}$), preventing overfitting of insensitive parameters.

### J. Brain Symmetry Penalty ($J_{\text{brain}}$)
* **Goal**: Penalize asymmetric parameter values between equivalent left and right cerebrovascular and carotid branches.

### K. Gestational Age (GA) Parameter Penalty ($J_{\text{ga}}$)
* **Goal**: Penalize parameter deviations from Gestational Age-specific nominal values.
