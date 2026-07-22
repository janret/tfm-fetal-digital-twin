# Fetal haemodynamic digital twin

Patient-specific personalisation of a **0D fetal cardiovascular model** from routine Doppler ultrasound and echocardiographic biomarkers.

This repository is a **public, curated** copy of the master's thesis codebase (UPF, 2025–2026). Clinical patient tables and per-patient optimisation dumps are excluded; aggregate sensitivity-analysis results and the thesis PDF are included.

## Problem

Routine fetal Doppler indices (UA, MCA, DV, cardiac valves, …) are clinically useful but only **indirect** surrogates of placental resistance, cerebral redistribution, and cardiac loading. This project builds a **digital-twin** workflow that:

1. Simulates a gestational-age–scaled 0D lumped-parameter fetal circulation (`model_fetal_36`)
2. Identifies influential parameters via global **sensitivity analysis** (Morris → Sobol)
3. **Personalises** the model to patient biomarkers with constrained CMA-ES / NSGA-II optimisation

## Thesis

- PDF: [`TFM.pdf`](TFM.pdf)
- Title: *Sensitivity-guided optimisation of 0D fetal haemodynamic digital twins from Doppler ultrasound*
- Author: Jan Reglà Torrents  
- Supervisors: Gabriel Bernardino Perez, Inma Villanueva Baxarias

**Main finding (summary):** biomarker selection dominated optimiser choice. Angle-independent Doppler indices were more robust calibration targets than velocity-derived peaks; sensitivity-guided parameter subsets and physiological penalties were essential for plausible twins.

## Repository map

| Path | What it is |
| --- | --- |
| [`model_fetal_36/`](model_fetal_36/) | 0D fetal CellML model (36-week nominal) |
| [`libcellmlSolver/`](libcellmlSolver/) | CellML → SUNDIALS solver (Python bindings) |
| [`SA/`](SA/) | Global sensitivity analysis + included result trees |
| [`Optimization/`](Optimization/) | Patient-specific CMA-ES / adaptive / NSGA-II / PSS pipeline |
| [`tFinal_convergence/`](tFinal_convergence/), [`R_plac_augmentation/`](R_plac_augmentation/) | Supporting numerical experiments |

Start here for deep dives:

- [SA/README.md](SA/README.md) — Morris/Sobol experiments and dashboard
- [Optimization/README.md](Optimization/README.md) — personalisation variants and core modules

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Running simulations requires a working **libCellML** / **SUNDIALS** toolchain for compiling `model_fetal_36`. Full patient optimisation also needs a local clinical workbook (not redistributed—see [Optimization/data/README.md](Optimization/data/README.md)).

## Included vs excluded

**Included**

- Model + solver source
- SA aggregate results (`SA/results_morris_then_sobol`, `SA/results_sobol_only`)
- Optimisation **source and documentation**
- Thesis PDF

**Excluded**

- IMPACT cohort Excel / Doppler image assets
- Per-patient optimisation result trees and HPC logs

## Attribution

Thesis work at Universitat Pompeu Fabra. Code packaging builds on `cellmlProcess` / `libcellmlSolver` utilities. Clinical data from IMPACT BCN (NCT03166332) are **not** redistributed.
