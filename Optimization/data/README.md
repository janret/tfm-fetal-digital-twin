# Clinical data (not redistributed)

Patient-specific optimisation expects a local Excel workbook that is **intentionally excluded** from this public repository.

## Expected file

Place a de-identified copy (if you have research access) at:

```text
Optimization/data/IMPACT_optimisation_patients.xlsx
```

HPC launchers default to this path (`CLINICAL_DATA_XLSX`).

## What the pipeline reads

Typical columns used by `optimise.py` / analysis scripts (names may vary slightly by export):

- Patient code (`Cod`)
- Gestational age at echo (`EG_ecoIMPACT` or equivalent)
- Estimated fetal weight
- Angle-independent Doppler indices (UA/MCA PI, RI, CPR, DV PIv, …)
- Optional velocity peaks (PSV/EDV) and cardiac timing / valve biomarkers

Exact column contracts are documented in the main Optimization README and thesis (`TFM.pdf`).

## Also excluded

- Doppler image folders (`real_images_*`)
- Per-patient `results/` trees and HPC logs
- IAP / spline export helpers that ship with the private clinical workbook

Without this workbook you can still:

- Read the source and docs
- Run baseline simulations on the nominal model (`run_baseline.py`) when the CellML solver is built
- Explore SA results under `../SA/`
