# Optimization — patient-specific personalisation

Calibrate the fetal 0D circulation model (`model_fetal_36`) so simulated Doppler / echo biomarkers match a patient, while soft physiological penalties and structural constraints keep the twin plausible.

Clinical Excel workbooks and per-patient result dumps are **not** included — see [`data/README.md`](data/README.md). Figures and summary outcomes are in [`../TFM.pdf`](../TFM.pdf).

## Architecture

```
                    ┌──────────────┐
                    │  optimise.py │  CMA-ES orchestrator
                    └──────┬───────┘
         ┌─────────────────┼─────────────────────────┐
         │                 │                          │
    ┌────▼────┐     ┌──────▼──────┐          ┌───────▼───────┐
    │metrics.py│    │constraints.py│          │  scaling.py   │
    └────┬─────┘     └──────────────┘          └───────────────┘
         │
    ┌────▼────────────┐       ┌──────────────────┐
    │flow_to_velocity │ ──▶ │ compute_radius /  │
    │                 │       │ anatomical_radius │
    └─────────────────┘       └──────────────────┘

    ┌──────────┐     ┌───────────┐
    │analyze.py│     │ moo_run.py│  NSGA-II multi-objective
    └──────────┘     └───────────┘
```

1. Scale the nominal 36-week model to patient gestational age (`scaling.py`)
2. Simulate with `libcellmlSolver` and extract biomarkers (`metrics.py`)
3. Convert flows to Doppler-like velocities when needed (`flow_to_velocity.py`)
4. Apply structural constraints + soft penalties (`constraints.py`)
5. Optimise parameters (CMA-ES or NSGA-II) and analyse fits (`analyze.py`)

## Optimisation variants (same goal, different configs)

All variants personalise the same model. They differ by **algorithm**, **objective grouping**, **parameter subset**, or **penalty schedule**.

| Variant | Engine | Entry point | Guide |
| --- | --- | --- | --- |
| Single-objective CMA-ES | `optimise.py` | [`scripts/hpc/run_optimisation.sh`](scripts/hpc/run_optimisation.sh) | [docs/single_objective_cmaes.md](docs/single_objective_cmaes.md) |
| Adaptive multi-stage | stages over `optimise.py` | [`scripts/hpc/run_adaptive_optimisation.sh`](scripts/hpc/run_adaptive_optimisation.sh) | [docs/adaptive_optimization.md](docs/adaptive_optimization.md) |
| Multi-objective NSGA-II | `moo_run.py` | [`scripts/hpc/run_moo_optimisation.sh`](scripts/hpc/run_moo_optimisation.sh) | [docs/moo_workflow.md](docs/moo_workflow.md) |
| Parameter subset selection (PSS) | PSS + CMA-ES | [`scripts/hpc/run_pss_experiment.sh`](scripts/hpc/run_pss_experiment.sh) | [docs/PSS_CMAES_EXPERIMENT_WORKFLOW.md](docs/PSS_CMAES_EXPERIMENT_WORKFLOW.md) |
| Penalty ablation | CMA-ES, one penalty off | [`scripts/hpc/run_ablation_experiment.sh`](scripts/hpc/run_ablation_experiment.sh) | [docs/ablation_study.md](docs/ablation_study.md) |

Batch submitters (`run_batch_*.sh`) live next to the single-patient scripts under [`scripts/hpc/`](scripts/hpc/).

## Core modules

| Module | Role | Deeper doc |
| --- | --- | --- |
| `optimise.py` | CMA-ES loop, clinical targets, CLI | [docs/single_objective_cmaes.md](docs/single_objective_cmaes.md) |
| `metrics.py` | Model wrapper, biomarker extraction, penalties | — |
| `constraints.py` | CCO, coronary, SA groups, timing, … | [docs/constraints.md](docs/constraints.md) |
| `flow_to_velocity.py` | Q(t) → Doppler peak velocity | [docs/flow_to_velocity.md](docs/flow_to_velocity.md) |
| `scaling.py` | GA allometric scaling | — |
| `analyze.py` | Post-hoc tables, waveforms, reports | — |
| `moo_run.py` / `moo_problem.py` | NSGA-II formulation | [docs/moo_workflow.md](docs/moo_workflow.md) |
| `pss_parameter_selection.py` | Sensitivity-guided subsets A/B/C | [docs/PSS_CMAES_EXPERIMENT_WORKFLOW.md](docs/PSS_CMAES_EXPERIMENT_WORKFLOW.md) |
| `run_baseline.py` | Simulate nominal / GA-scaled model without clinical Excel | — |

## Layout

```
Optimization/
├── README.md              ← you are here
├── docs/                  ← constraints, velocity, CMA-ES, MOO, PSS, ablation, …
├── data/README.md         ← how to supply clinical Excel locally
├── scripts/
│   ├── hpc/               ← SLURM / batch launchers
│   ├── thesis/            ← figure/table generators & compare notebooks
│   ├── moo_export/        ← Pareto export / knee selection helpers
│   ├── pss_ops/           ← PSS job registry & analysis
│   ├── probes/            ← radius / velocity methodology checks
│   └── repair/            ← result-repair utilities
├── tests/
└── *.py                   ← importable core modules
```

## How to run (conceptually)

**Baseline (no patient Excel):**

```bash
# from repository root, with solver built
PYTHONPATH=. python Optimization/run_baseline.py \
  --model model_fetal_36/Main.cellml --tfinal 20.0 --ga 34.1
```

**Full personalisation:** requires `data/IMPACT_optimisation_patients.xlsx` (not in this repo) and typically HPC resources. Example:

```bash
cd Optimization
sbatch scripts/hpc/run_optimisation.sh 952
```

SA totals used for sensitivity-weighted regularisation live in [`../SA/results_morris_then_sobol`](../SA/results_morris_then_sobol/) (defaults in `optimise.py`).

## Documentation index

- [docs/constraints.md](docs/constraints.md) — structural constraints & soft penalties
- [docs/flow_to_velocity.md](docs/flow_to_velocity.md) — vessel radius & Womersley conversion
- [docs/flow_to_velocity_legacy.md](docs/flow_to_velocity_legacy.md) — legacy Poiseuille radii
- [docs/adaptive_optimization.md](docs/adaptive_optimization.md) — λ escalation stages
- [docs/moo_workflow.md](docs/moo_workflow.md) — NSGA-II objectives
- [docs/single_objective_cmaes.md](docs/single_objective_cmaes.md) — CMA-ES workflow
- [docs/PSS_CMAES_EXPERIMENT_WORKFLOW.md](docs/PSS_CMAES_EXPERIMENT_WORKFLOW.md) — subset selection benchmark
- [docs/ablation_study.md](docs/ablation_study.md) — penalty ablation
- [docs/manual_doppler_trace.md](docs/manual_doppler_trace.md) — clinical Doppler trace tool

## Not included

- IMPACT clinical Excel and Doppler images
- Per-patient `results/`, `moo_results/`, `pss_*` experiment trees
- HPC logs

Use the thesis PDF for published figures and cohort summaries.
