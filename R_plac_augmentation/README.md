# R_plac_augmentation

## Overview

This folder contains a focused simulation workflow to study how increasing **placental vascular resistance** (`Rplac`) affects fetal haemodynamics in the CellML fetal circulation model.

The main script:

- runs repeated simulations at different `Rplac` multipliers,
- extracts Doppler-like flow/pressure signals,
- computes derived clinical metrics (including **CPR**),
- prints a structured results report,
- saves timestamped logs and figures.

---

## Folder structure

- `/home/runner/work/TFM/TFM/R_plac_augmentation/R_plac_augmentation.py`  
  Main analysis script.
- `/home/runner/work/TFM/TFM/R_plac_augmentation/logs/`  
  Timestamped run logs (`R_plac_augmentation_YYYYMMDD_HHMMSS.log`).
- `/home/runner/work/TFM/TFM/R_plac_augmentation/plots/`  
  Timestamped generated figures (`ventricle_plots_*.png`, `other_plots_*.png`).

---

## What the script does (process pipeline)

### 1) Runtime and paths setup

The script resolves repository-relative paths using `Path(__file__)`:

- model: `model_fetal_36/Main.cellml`
- Sundials include: `include/`
- Sundials libs: `lib/`

This avoids machine-specific hardcoded paths and allows running from any working directory.

It also enables automatic logging via a tee stream:

- console output is shown in terminal,
- the same output is written to a timestamped log file in `R_plac_augmentation/logs/`.

### 2) Baseline solve and parameter retrieval

The model is solved up to `tFinal = 50` s, then baseline placental resistance is read:

- `original_rplac = m.getConstant('Parameters', 'Rplac')`

### 3) Resistance augmentation scenarios

The script loops over:

- `multipliers = [1, 2, 3, 5]`

For each multiplier:

1. sets `Rplac = original_rplac * multiplier`,
2. resolves model to `tFinal = 50` s,
3. extracts waveforms over the last 2 seconds (`48–50 s`) for near-steady-cycle comparison.

### 4) Primary extracted signals

Per scenario, it extracts:

- Umbilical artery flow/pressure (`UA_RC`: `Qo`, `Qi` fallback, `Pi`)
- Ventricular pressure/volume (`LV`, `RV`)
- Internal carotid flows/pressures (`ICaroAL_RCL`, `ICaroAR_RCL`)

### 5) Derived physiological metrics

#### Cerebral blood flow (CBF)

1. Total ICA flow:  
   \[
   Q_{\text{ICA,total}} = Q_{\text{ICA,left}} + Q_{\text{ICA,right}}
   \]
2. MCA allocation (75%):  
   \[
   Q_{\text{MCA}} = 0.75 \cdot Q_{\text{ICA,total}}
   \]
3. Vertebral correction (model limitation compensation):  
   \[
   \text{CBF}(t) = \frac{Q_{\text{MCA}}(t)}{0.743}
   \]
4. Mean CBF converted to mL/min.

#### Cardiac output (CO)

Using the last complete cycle:

- stroke volumes by numerical integration (`np.trapezoid`) of `LV.Qo` and `RV.Qo`,
- heart rate from model period `T`,
- `CO = SV \times HR` for LV and RV,
- combined CO as `(SV_LV + SV_RV) * HR`.

#### Pulsatility indices and CPR (implemented requirement)

For a flow waveform \(Q(t)\):

\[
\text{PI} = \frac{Q_{\max} - Q_{\min}}{Q_{\text{mean}}}
\]

Computed metrics:

- \(\text{PI}_{UA}\): from `UA_RC.Qo`,
- \(\text{PI}_{MCA}\): from \(Q_{MCA}\),
- **CPR**:
  \[
  \text{CPR} = \frac{\text{PI}_{MCA}}{\text{PI}_{UA}}
  \]

Division safety checks are included for near-zero means.

#### Placental blood flow (implemented requirement)

Placental perfusion proxy is taken as mean UA flow:

\[
Q_{\text{placenta,mean}} = \text{mean}(Q_{UA})
\]

reported in:

- mL/s (`placental_bf_mean_ml_s`),
- mL/min (`placental_bf_mean_ml_min`).

### 6) Reporting and outputs

For each resistance level, the script prints:

- CBF and cerebral pressure,
- PI\_UA, PI\_MCA, CPR,
- placental blood flow,
- SV/CO and RV/LV balance,
- CBF as percentage of combined CO.

It also writes two figures:

1. ventricle pressure/volume panels,
2. UA/CBF and related panels.

Finally, it restores `Rplac` to the original value.

---

## Results from the available run log

Source log:  
`/home/runner/work/TFM/TFM/R_plac_augmentation/logs/R_plac_augmentation_20260401_124703.log`

Baseline parameter:

- Original `Rplac = 2.67`

### Quantitative summary

| Rplac multiplier | CBF (mL/min) | PI_UA | PI_MCA | CPR | Placental flow (mL/s) | Placental flow (mL/min) | Combined CO (mL/min) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 183.68 | 0.942 | 1.677 | 1.780 | 3.745 | 224.68 | 872.73 |
| 2x | 182.47 | 1.229 | 1.595 | 1.297 | 2.684 | 161.07 | 807.56 |
| 3x | 181.69 | 1.520 | 1.547 | 1.017 | 2.084 | 125.05 | 770.38 |
| 5x | 180.77 | 2.115 | 1.493 | 0.706 | 1.430 | 85.77 | 729.59 |

### Main trends observed

As placental resistance increases from 1x to 5x:

1. **PI_UA increases** markedly (0.942 → 2.115), consistent with higher downstream placental resistance.
2. **Placental blood flow decreases** strongly (224.68 → 85.77 mL/min).
3. **CPR decreases** (1.780 → 0.706), indicating progressive cerebroplacental redistribution.
4. **Combined cardiac output decreases** (872.73 → 729.59 mL/min).
5. **CBF decreases mildly in absolute terms** while CBF share of CO rises (reported in the log), consistent with relative cerebral prioritization.

---

## How to run

From repository root:

```bash
cd /home/runner/work/TFM/TFM
python3 /home/runner/work/TFM/TFM/R_plac_augmentation/R_plac_augmentation.py
```

After completion, inspect:

- latest log in `/home/runner/work/TFM/TFM/R_plac_augmentation/logs/`
- latest figures in `/home/runner/work/TFM/TFM/R_plac_augmentation/plots/`

---

## Notes for thesis usage

- The reported values are model-derived and scenario-dependent; quote the exact log filename when citing numbers.
- CPR and placental flow in this workflow are computed from model waveforms using explicit formulas stated above.
- For reproducibility in a thesis appendix, include:
  - commit hash,
  - log filename,
  - model file path,
  - resistance multipliers used.
