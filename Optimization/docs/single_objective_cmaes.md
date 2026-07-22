> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Single-Objective CMA-ES Optimization — Workflow & Experiment Record

This document describes the **single-objective CMA-ES calibration pipeline** used to fit the fetal cardiovascular model to patient-specific Doppler and cardiac timing biomarkers. It also records all experiment batches executed on the HPC cluster as part of the TFM thesis study.

---

## 1. What is the Single-Objective Optimizer?

The single-objective optimizer uses **CMA-ES** (Covariance Matrix Adaptation Evolution Strategy) to minimize a scalar total loss function:

$$J = J_{\text{primary}} + \sum_k \lambda_k J_k$$

Where $J_{\text{primary}}$ is a grouped mean-squared-error over biomarker categories, and each $J_k$ is a soft physiological penalty constraint. The full formulation is described in [constraints.md](constraints.md).

### Primary Loss Grouping

The primary objective uses three biomarker groups (same grouping as MOO objectives f₁/f₂/f₃):

| Group | Metrics | Weight |
|:---|:---|:---|
| **Angle-independent Doppler** | `CPR`, all `PI_*`, all `RI_*` | `λ_dimensionless = 2.0` |
| **Angle-dependent / Velocities** | `PSV_*`, `EDV_*`, `DV_S_peak`, `DV_D_peak`, `DV_a_wave` | `λ_velocity = 1.0` |
| **LV Timing Triplet** | `ICT_LV`, `ET_LV`, `IRT_LV` | `λ_timing = 1.0` |

$$L_{\text{primary}} = \lambda_{\text{dim}} \cdot \text{mean}(J_{\text{dim}}) + \lambda_{\text{vel}} \cdot \text{mean}(J_{\text{vel}}) + \lambda_{\text{timing}} \cdot \text{mean}(J_{\text{timing}})$$

### Variants: Single-Stage vs Adaptive

| Variant | Script | Description |
|:---|:---|:---|
| **Single-stage** | [`scripts/hpc/run_optimisation.sh`](scripts/hpc/run_optimisation.sh) | One CMA-ES run with fixed penalty weights. |
| **Adaptive multi-stage** | [`scripts/hpc/run_adaptive_optimisation.sh`](scripts/hpc/run_adaptive_optimisation.sh) | Sequential CMA-ES stages with inter-stage penalty escalation. See [adaptive_optimization.md](adaptive_optimization.md). |

Batch submission scripts:
- [`scripts/hpc/run_batch_optimisation.sh`](scripts/hpc/run_batch_optimisation.sh) — Batch single-stage SLURM submissions
- [`scripts/hpc/run_batch_adaptive_optimisation.sh`](scripts/hpc/run_batch_adaptive_optimisation.sh) — Batch adaptive SLURM submissions

---

## 2. Biomarker Scope Variants

Each CMA-ES batch was run with one of two **biomarker scopes**:

| Scope | Description | Timing Target |
|:---|:---|:---|
| **All biomarkers** | Angle-independent (PI, RI, CPR) + angle-dependent velocities (PSV, EDV, DV peaks) + LV timing (ICT, ET, IRT) | Included in primary objective |
| **Angle-independent only** | PI, RI, CPR only — velocity and timing targets excluded | Excluded |

Angle-dependent velocities and cardiac timing can be disabled at runtime:
```bash
INCLUDE_VELOCITY_OBJECTIVES=false  # in MOO scripts
--no-velocity-objectives           # CLI flag
--no-cardiac-timing                # exclude ICT/ET/IRT from timing group
```

---

## 3. HPC Configuration (SLURM)

| Parameter | Value |
|:---|:---|
| **Nodes / Tasks** | 1 node, 1 task |
| **CPUs per task** | 13 (single-stage), 14 (adaptive) |
| **Memory** | 48 GB |
| **Wall time** | 8 hours |
| **Partition** | `high` |
| **Excluded nodes** | `node019`–`node026` (no SUNDIALS) |
| **CMA-ES σ₀** | 0.3 |
| **t_final** | 20 s |
| **Seed** | 42 |

---

## 4. Cohort

All batches run on the same 4 IMPACT BCN patients:

| Patient ID | GA (weeks) | EFW (g) |
|:---|:---|:---|
| 814 | 34.2 | — |
| 924 | 34.0 | — |
| 933 | 34.6 | — |
| 952 | 34.1 | — |

Each **batch** covers all patients. Some batches use additional seeds or PSS sets, giving **66 jobs** (e.g. 4 patients × 3 PSS sets × multiple seeds = 66 total).

---

## 5. CMA-ES Experiment Batches — **ALL COMPLETED** ✅

**Total CMA-ES jobs: 264 — All complete, zero failures.**

### Batch 1 — Single-Stage, All Biomarkers
- **SLURM job IDs**: 2258685 – 2258750
- **Total jobs**: 66 / 66 ✅ COMPLETED
- **Description**: Single-stage CMA-ES using the full biomarker objective (angle-independent PI/RI/CPR + angle-dependent PSV/EDV/DV peaks + LV timing triplet ICT/ET/IRT).
- **Script**: `scripts/hpc/run_optimisation.sh` via `scripts/hpc/run_batch_optimisation.sh`

### Batch 2 — Single-Stage, Angle-Independent Only
- **SLURM job IDs**: 2258751 – 2258816
- **Total jobs**: 66 / 66 ✅ COMPLETED
- **Description**: Single-stage CMA-ES restricted to angle-independent biomarkers only (PI, RI, CPR). Velocity and timing objectives excluded.
- **Script**: `scripts/hpc/run_optimisation.sh` with `--no-velocity-objectives --no-cardiac-timing`

### Batch 3 — Adaptive Multi-Stage, All Biomarkers
- **SLURM job IDs**: 2258817 – 2258882
- **Total jobs**: 66 / 66 ✅ COMPLETED
- **Description**: Adaptive multi-stage CMA-ES (up to 5 stages, hard cap 6) using the full biomarker objective. Penalty weights for violated constraints are escalated between stages. Warm-starts from the previous stage's `generation_states/best.json`.
- **Script**: `scripts/hpc/run_adaptive_optimisation.sh` via `scripts/hpc/run_batch_adaptive_optimisation.sh`
- **Reference**: [adaptive_optimization.md](adaptive_optimization.md)

### Batch 4 — Adaptive Multi-Stage, Angle-Independent Only
- **SLURM job IDs**: 2258883 – 2258948
- **Total jobs**: 66 / 66 ✅ COMPLETED
- **Description**: Same adaptive multi-stage pipeline but restricted to angle-independent biomarkers only.
- **Script**: `scripts/hpc/run_adaptive_optimisation.sh` with `--no-velocity-objectives --no-cardiac-timing`

> **No failures or timeouts** were recorded in any of the four CMA-ES batches.

---

## 6. MOO (NSGA-II) Experiment Batches — In Progress ⚠️

**Total MOO jobs: 198 — Timeouts are a significant problem.**

The MOO workflow uses NSGA-II via [moo_run.py](moo_run.py) on a population of 100 (grouped formulation) or 150–200 (per-biomarker). See [moo_workflow.md](moo_workflow.md) for the full architecture.

### Batch 5 — Grouped MOO (Angle-Independent + Angle-Dependent)
- **SLURM job IDs**: 2259080 – 2259145
- **Formulation**: `grouped` — 3 objectives: f₁ = angle-independent, f₂ = velocity, f₃ = cardiac timing
- **Job status**:

| Completed | Running | Pending | Timeout |
|:---:|:---:|:---:|:---:|
| 1 | 6 | 36 | 23 |

- ⚠️ **23 timeouts** are the main issue in this batch. MOO requires more compute per generation than single-objective CMA-ES due to Pareto-front tracking and NSGA-II crossover/mutation.

### Batch 6 — Per-Biomarker MOO (All Biomarkers)
- **SLURM job IDs**: 2259146 – 2259211
- **Formulation**: `per_biomarker` — one objective per active patient target (~10–19 objectives)
- **Job status**:

| Completed | Running | Pending | Timeout |
|:---:|:---:|:---:|:---:|
| 0 | 0 | 66 | 0 |

- **All 66 jobs pending** at time of recording. Per-biomarker runs require larger population size (`POP_SIZE` 150–200 recommended); increased CPU allocation may be needed.

### Batch 7 — Per-Biomarker MOO (Angle-Independent Only)
- **SLURM job IDs**: 2259212 – 2259277
- **Formulation**: `per_biomarker` — restricted to angle-independent biomarkers only
- **Job status**:

| Completed | Running | Pending | Timeout |
|:---:|:---:|:---:|:---:|
| 0 | 0 | 66 | 0 |

- **All 66 jobs pending** at time of recording.

### MOO Summary Table

| Batch | Job IDs | Completed | Running | Pending | Timeout |
|:---|:---|:---:|:---:|:---:|:---:|
| Grouped (angle-indep + angle-dep) | 2259080–2259145 | 1 | 6 | 36 | **23** |
| Per-biomarker (all) | 2259146–2259211 | 0 | 0 | 66 | 0 |
| Per-biomarker (angle-indep) | 2259212–2259277 | 0 | 0 | 66 | 0 |
| **Total** | | **1** | **6** | **168** | **23** |

> ⚠️ **Timeout action needed**: The 23 grouped MOO timeouts suggest the 8-hour wall time is insufficient for some patients/formulations. Options include: increasing wall time (`--time=0-12:00:00`), increasing `EARLY_STOP_PATIENCE` to encourage faster early termination, or using `--requeue` to automatically re-run timed-out jobs.

---

## 7. Results Directory Layout

```
Optimization/results/
├── <patient_id>_<timestamp>/               ← Single-stage single-objective
├── <patient_id>_<timestamp>_adaptive/      ← Adaptive multi-stage
│   ├── adaptive_stage_manifest.json
│   ├── final_stage.json
│   ├── stage_01/ ... stage_0N/
└── ...

Optimization/results/moo/
└── <patient_id>_<timestamp>_moo/           ← MOO runs
    ├── pareto_front.json
    ├── moo_meta.json
    └── optimization_results.json           ← Knee-selected final solution
```

---

## 8. Related Documentation

| Document | Description |
|:---|:---|
| [adaptive_optimization.md](adaptive_optimization.md) | Inter-stage adaptive penalty escalation details |
| [moo_workflow.md](moo_workflow.md) | NSGA-II multi-objective optimization guide |
| [constraints.md](constraints.md) | All penalty terms, formulas, and default weights |
| [PSS_CMAES_EXPERIMENT_WORKFLOW.md](PSS_CMAES_EXPERIMENT_WORKFLOW.md) | Parameter Subset Selection benchmark (dimensionality study) |
| [ablation_study.md](ablation_study.md) | Penalty ablation experiment guide |

---

*Last updated: 2026-06-21 — CMA-ES batches complete (264/264); MOO batches ongoing (198 total, timeouts in grouped formulation).*
