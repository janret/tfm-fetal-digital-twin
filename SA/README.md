# Sensitivity Analysis (SA)

Global sensitivity analysis of the fetal 0D circulation model (`model_fetal_36`): which vascular and cardiac parameters drive clinically relevant Doppler / echo biomarkers?

## Experiments included

| Folder | Method | Role |
| --- | --- | --- |
| [`results_morris_then_sobol/`](results_morris_then_sobol/) | Morris screening → Sobol refinement | Main thesis pipeline (dimensionality reduction then variance decomposition) |
| [`results_sobol_only/`](results_sobol_only/) | Direct Sobol on all active parameters | Baseline comparison without Morris screening |

Both trees contain per-biomarker `sobol_stats_*.csv` / hierarchical aggregates. The Morris→Sobol tree also has `morris_stats_*`, `important_indices.json`, and Morris sample matrices.

## Quick start (explore results)

From the **repository root**:

```bash
pip install -r requirements.txt
python SA/dashboard.py \
  --full-dir SA/results_morris_then_sobol \
  --sobol-dir SA/results_sobol_only
```

Optional plotting:

```bash
python SA/plot_sobol.py --results-dir SA/results_morris_then_sobol --outdir SA/figures
```

## Reproduce (advanced / HPC)

```bash
# Morris then Sobol
sbatch SA/run_sa_morris_then_sobol.sh

# Sobol-only baseline
sbatch SA/run_sa_sobol_only.sh
```

Both scripts call `run_refined_sa.py` with the matching `--output` directory. Local dry-runs need a working `libcellmlSolver` + CellML build of `model_fetal_36`.

## Layout

```
SA/
├── README.md                 ← you are here
├── docs/                     ← technical depth
│   ├── TECHNICAL.md
│   ├── Biomarkers.md
│   ├── parameter_constraints.md
│   └── hierarchical_results_explanation.md
├── run_refined_sa.py         ← CLI entry
├── sa_engine.py              ← Morris / Sobol engine
├── dashboard.py              ← interactive comparison UI
├── model_interface.py        ← libcellmlSolver bridge
├── constraint_*.py / sa_constraints_config.json
├── SA_parameters*.csv
├── results_morris_then_sobol/
└── results_sobol_only/
```

## Dig deeper

- [docs/TECHNICAL.md](docs/TECHNICAL.md) — full methods, module reference, cluster notes
- [docs/Biomarkers.md](docs/Biomarkers.md) — clinical outputs and units
- [docs/parameter_constraints.md](docs/parameter_constraints.md) — physiological sampling constraints
- [docs/hierarchical_results_explanation.md](docs/hierarchical_results_explanation.md) — 4-level Sobol aggregation
- Thesis PDF: [`../TFM.pdf`](../TFM.pdf)

## Notes

- Results are **aggregate model sensitivities**, not patient-identifiable clinical data.
- Cluster scripts may still contain machine-specific conda paths; adjust for your environment.
