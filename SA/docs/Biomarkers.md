# Biomarkers and Units

This document lists all biomarkers currently computed in the baseline simulation output,
with the units used in this repository.

## 1) Pulsatility Index (PI)

| Biomarker | Unit |
|---|---|
| PI_AoV | - |
| PI_PV | - |
| PI_MV | - |
| PI_TV | - |
| PI_AI | - |
| PI_DA | - |
| PI_UA | - |
| PI_MCA | - |
| CPR | - |

## 2) Mean Flow Rates (Qo_mean)

| Biomarker | Unit |
|---|---|
| Qo_mean_AoV | mL/s |
| Qo_mean_PV | mL/s |
| Qo_mean_MV | mL/s |
| Qo_mean_TV | mL/s |
| Qo_mean_AI | mL/s |
| Qo_mean_DA | mL/s |
| Qo_mean_UA | mL/s |
| Qo_mean_MCA | mL/s |

## 3) Ventricular Function

| Biomarker | Unit |
|---|---|
| SV_LV | mL |
| SV_RV | mL |
| CO_LV | mL/min |
| CO_RV | mL/min |

## 4) Diastolic Filling (E/A)

| Biomarker | Unit |
|---|---|
| E_peak_MV | mL/s |
| A_peak_MV | mL/s |
| E_A_MV | - |
| E_peak_TV | mL/s |
| A_peak_TV | mL/s |
| E_A_TV | - |

## 5) Aortic Isthmus

| Biomarker | Unit |
|---|---|
| AI_sys_integral | mL |
| AI_dias_integral | mL |
| AI_IFI | - |

## 6) Ductus Venosus

| Biomarker | Unit |
|---|---|
| DV_S_peak | mL/s |
| DV_D_peak | mL/s |
| DV_a_wave | mL/s |
| DV_PIv | - |
| DV_a_wave_reversed | 0/1 |

## 7) Peripheral Resistance - UA

| Biomarker | Unit |
|---|---|
| PSV_UA | mL/s |
| EDV_UA | mL/s |
| RI_UA | - |

## 8) Peripheral Resistance - MCA

| Biomarker | Unit |
|---|---|
| PSV_MCA | mL/s |
| EDV_MCA | mL/s |
| RI_MCA | - |

## 9) Myocardial Performance (MPI)

| Biomarker | Unit |
|---|---|
| MPI_LV | - |
| MPI_RV | - |

## Note on Doppler Units vs Model Units

In this model, flow-like peak quantities are reported in `mL/s`.
In clinical Doppler, related peak quantities are often reported as velocities (for example, `cm/s`).

For ratio/index biomarkers, the units cancel, so the quantity is adimensional and mathematically unchanged:

- `PI = (PSV - EDV) / mean` -> unitless
- `RI = (PSV - EDV) / PSV` -> unitless
- `E_A = E_peak / A_peak` -> unitless
- `CPR = PI_MCA / PI_UA` -> unitless

Therefore, even if absolute peak magnitudes are expressed with different physical units
between model outputs and Doppler measurements, these ratios remain directly comparable as
dimensionless biomarkers.

## Converting Flow Peaks (mL/s) to Velocity (cm/s)

### Core relation

Velocity is flow divided by cross-sectional area:

- v = Q / A

When Q is in mL/s and A is in cm^2, v is directly in cm/s because 1 mL = 1 cm^3.

### Geometry available directly in the model

From `Parameters.cellml`, annular/section areas (UnitA) are:

- Aao = 0.410 cm^2 (aortic valve)
- Apv = 0.493 cm^2 (pulmonary valve)
- Ami = 0.553 cm^2 (mitral valve)
- Atr = 0.596 cm^2 (tricuspid valve)
- Adv = 0.0157 cm^2 (ductus venosus)

### Exact conversion paths supported by current equations

1. Ductus venosus (DV):
	 - The model already defines a velocity variable for DV in `Bifurcation_1in_2out_nonlinear3.cellml`:
		 - v1 = Qo1 / (0.7 * A1)
	 - In `Main.cellml`, A1 is mapped to Adv.
	 - Therefore, for DV peaks:
		 - DV_velocity_peak (cm/s) = DV_flow_peak (mL/s) / (0.7 * 0.0157 cm^2)

2. Valves (AoV, PV, MV, TV):
	 - Valve effective area is dynamic in `Heart_cavities.cellml`:
		 - Aeff = Aann * xi + 0.0001
	 - The physically consistent conversion is:
		 - v(t) = Q(t) / Aeff(t)
	 - If xi is not being exported, a practical approximation is to use annular area:
		 - v_peak_approx = Q_peak / Aann
	 - This gives:
		 - AoV: v_peak_approx = Q_peak_AoV / 0.410
		 - PV:  v_peak_approx = Q_peak_PV  / 0.493
		 - MV:  v_peak_approx = Q_peak_MV  / 0.553
		 - TV:  v_peak_approx = Q_peak_TV  / 0.596

### Biomarkers without direct area in current parameter set

For AI, DA, UA, and MCA, the present model formulation is mostly lumped R/C/L for those segments,
without explicit fixed cross-sectional area variables in the same way as valves/DV.

So, to convert their mL/s peaks to cm/s, one of the following is needed:

- explicit vessel area/diameter from model variables, or
- external anatomical diameter assumptions (gestational-age dependent), then A = pi * (D/2)^2.

### Impact on ratio biomarkers

If both numerator and denominator are converted using the same unit-consistent approach,
ratios remain unchanged (dimensionless): PI, RI, E/A, CPR, IFI, MPI.
