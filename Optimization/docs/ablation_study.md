> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Physiological Penalty Ablation Study Reference Guide

This document describes the design, execution, and structure of the **Physiological Penalty Ablation Study** for the fetal cardiovascular computational model calibration pipeline.

---

## 1. What is the Ablation Study?

During calibration, the optimizer fits parameters to match patient-specific Doppler and cardiac timing biomarkers (the primary loss function $L_{\text{primary}}$). Because multiple combinations of model parameters can satisfy clinical target metrics while remaining physically unrealistic, the loss function is augmented with soft physiological constraints (regularization penalties).

The **Ablation Study** evaluates the impact of each soft penalty by running calibrations where **one specific penalty is disabled (ablated) at a time**. By comparing the ablated runs against a control run (where all penalties are active), researchers can:
* Quantify how much each constraint prevents unphysiological drift (e.g., ventricular pressure drifting from $35\ \text{mmHg}$).
* Measure the impact of each penalty on optimizer convergence speed and numerical stability.
* Identify if disabling specific penalties leads to model singularities (solver crashes).

---

## 2. Penalty Ablation Registry

The ablatable penalties are registered in [constraints.py](constraints.py#L1204) in `PENALTY_REGISTRY`:

| Ablation Code (`--exclude_penalty`) | Target Constraint | Description |
|:---|:---|:---|
| `penalty_cco` | **Combined Cardiac Output** | Penalizes deviations of Combined Cardiac Output from the GA-derived baseline target. |
| `penalty_cor` | **Coronary Flow Fraction** | Penalizes deviations of the coronary flow fraction from its physiological target (default $3\%$). |
| `penalty_dom` | **RV/LV Dominance** | Enforces the target ratio of Right Ventricular (RV) to Left Ventricular (LV) output. |
| `penalty_pressure` | **Inter-Atrial Pressure** | Enforces mean LA pressure to stay below mean RA pressure. |
| `penalty_sv` | **Stroke Volume (LV/RV)** | Enforces LV and RV stroke volumes to match baseline targets. |
| `penalty_vent_p` | **Ventricular Pressure** | Keeps LV/RV peak pressures near $35\ \text{mmHg}$ and cycle waveforms close to baseline. |
| `penalty_sarc` | **Sarcomere Drift** | Penalizes deviations and drift of sarcomere lengths from normal ranges. |
| `penalty_reg` | **Parameter Regularization** | Sensitivity-weighted L2 penalty preventing overfitting of insensitive parameters. |
| `penalty_brain` | **Brain Symmetry** | Enforces parameter symmetry between equivalent left and right carotid/cerebral parameters. |
| `penalty_ga` | **Gestational Age Nominals** | Penalizes parameter deviations from Gestational Age-specific nominal values. |
| `penalty_cardiac` | **Cardiac Timing Triplet** | Legacy timing penalty (note: timing intervals are now optimized as part of the primary objective f₃). |

---

## 3. Run Architecture

### Parameter Selection & Bounds
All ablation experiments use **Parameter Subset Selection Set C (K = 29)** to allow maximum model flexibility, and are run with **no hard parameter boundaries** (`--no-parameter-bounds`) to assess how effectively the soft constraints alone can contain parameter drift.

### Scripts

* **Single Run Launcher**: [`scripts/hpc/run_ablation_experiment.sh`](scripts/hpc/run_ablation_experiment.sh)
  Runs a CMA-ES optimization for a specific patient ID with a specific penalty disabled. At the end of the run, it automatically calls `analyze.py` to extract post-hoc validation diagnostics.
* **Batch Orchestrator**: [`scripts/hpc/run_ablation_batch.sh`](scripts/hpc/run_ablation_batch.sh)
  Orchestrates the submission of the full ablation grid: **4 patients** $\times$ **11 penalties** = **44 runs**. It automatically queries `pss_popsize.sh` to adjust CPU allocations and CMA-ES population size ($\lambda$) for Set C.

---

## 4. Run Execution Commands

### A. Run a Single Ablation Run (SLURM)
To run patient `952` with the `penalty_pressure` constraint disabled:
```bash
sbatch --cpus-per-task=14 scripts/hpc/run_ablation_experiment.sh 952 penalty_pressure
```

### B. Run the Full Ablation Grid (SLURM cluster)
To submit all 44 ablation runs to the cluster queue:
```bash
bash scripts/hpc/run_ablation_batch.sh
```

### C. Run the Grid Locally (Sequential)
To run the grid locally without SLURM:
```bash
bash scripts/hpc/run_ablation_batch.sh --local
```

---

## 5. Directory Layout & Output Files

Ablation results are saved in the [`ablation_study/`](ablation_study) directory:

```
Optimization/ablation_study/
├── patient_814/
│   ├── exclude_penalty_cco/
│   │   ├── optimization_results.json   # final fitting error and covariance metrics
│   │   ├── optimization_status.json    # wall time, misfits, and convergence state
│   │   ├── analysis_814.log            # post-run analyze.py validation report
│   │   └── ...
│   ├── exclude_penalty_cor/
│   └── ...
├── patient_924/
├── patient_933/
└── patient_952/
```

### Comparing Ablations to Control
The baseline control run (where all constraints are active) corresponds to the **PSS Set C / Seed 42** runs from the dimensionality benchmark. Its results are stored separately in:
```
Optimization/pss_experiment_results/{patient}_C_seed42/
```
By comparing the `data_misfit_rmse` and the simulated waveforms in `analysis_<id>.log` between the `exclude_penalty_<name>` folder and the control folder, you can evaluate the exact impact of each constraint.

### Thesis-ready aggregates

After all runs complete, generate pooled tables, figures, and discussion bullets:

```bash
python Optimization/generate_ablation_thesis_materials.py
```

Outputs land in `ablation_study/thesis/` (see `ABLATION_THESIS_MATERIALS.md` for the file checklist).
