> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Fetal Hemodynamics Biomarker Calibration (NSGA-II) Workflow Guide

This document describes the **biomarker calibration MOO** workflow for patient-specific cardiovascular parameter fitting. The optimizer minimizes clinical biomarker mismatch while physiology is enforced through **hard constraints** and **soft penalties** (not MOO objectives).

The default formulation uses **three grouped objectives**; an optional **per-biomarker** formulation assigns one NSGA-II objective to each active target.

---

## 1. High-Level Architecture

```mermaid
graph TD
    A["CLI Wrapper (optimise.py)"] -->|Loads Patient Data| B["MOO Driver (moo_run.py)"]
    B -->|NSGA-II| C["MOO Problem (moo_problem.py)"]
    C -->|Batch Evaluation| D["Worker Pool"]
    D -->|Simulates 20s| E["CellML Model Solver"]
    E -->|Extracts Metrics| F["metrics.py"]
    F -->|Biomarker objectives + G| C
    B -->|Termination| G["Post-Processing (pareto_utils.py)"]
    G -->|Knee Point| H["optimization_results.json"]
```

---

## 2. Parameter Setup and Bounds

Sobol-selected parameters (typically 12–14) are normalized to `[0, 1]` and mapped to physical values via `normalized_to_absolute()` before each simulation.

---

## 3. Objective Space

Physiology is **not** in the objective vector. Two MOO formulations are supported (CLI: `--moo-objective-formulation`):

### 3a. Grouped formulation (default: `grouped`)

NSGA-II optimizes **three objectives** (`MOO_N_OBJECTIVES = 3`).

| Objective | Group | Metrics | Default weight |
|-----------|-------|---------|----------------|
| **f₁** | Angle-independent Doppler | `CPR`, all `PI_*`, all `RI_*` | `λ_dimensionless = 2.0` |
| **f₂** | Angle-dependent Doppler | `PSV_*`, `EDV_*`, `DV_S_peak`, `DV_D_peak`, `DV_a_wave` | `λ_velocity = 1.0` |
| **f₃** | LV timing triplet | `ICT_LV`, `ET_LV`, `IRT_LV` | `λ_timing = 1.0` |

Per-group formula (mean of active patient targets only):

\[
f_k = \lambda_k \cdot \mathrm{mean}_i \left( w_i \left(\frac{\mathrm{model}_i - \mathrm{target}_i}{\mathrm{scale}_i}\right)^2 \right)
\]

### 3b. Per-biomarker formulation (`per_biomarker`)

Each active patient target becomes its own objective (typically 10–19 objectives depending on the patient row). Category lambdas still apply per metric:

\[
f_i = \lambda_{\mathrm{group}(i)} \cdot w_i \left(\frac{\mathrm{model}_i - \mathrm{target}_i}{\mathrm{scale}_i}\right)^2
\]

Objectives are ordered: angle-independent metrics, then velocity metrics, then timing (`ICT_LV`, `ET_LV`, `IRT_LV`).

Per-biomarker runs may benefit from a larger `POP_SIZE` (e.g. 150–200) because NSGA-II scales with objective count.

### 3c. Velocity objectives toggle

By default, all finite velocity targets in the patient row are included in MOO. To exclude them:

- CLI: `--no-velocity-objectives`
- Slurm: `INCLUDE_VELOCITY_OBJECTIVES=false`

This removes all nine `VELOCITY_TARGET_METRICS` from the optimization target set (same effect as excluding each with `--exclude_target`). Velocity flow-to-Doppler conversion is skipped when no velocity targets are active.

**MPI_LV** is derived from ICT+ET+IRT and is **report-only** (validation metric, never in F).

**Excluded from biomarker objectives:**
- `DOMINANCE_RV_LV_AREA_RATIO_ED` → dominance constraint
- `EFW_ecoIMPACT` → GA-scaling metadata

### Clinical column mapping

| Excel column | Internal metric | Group |
|--------------|-----------------|-------|
| `CPR_calc` | `CPR` | f₁ |
| `UA_ecoIMPACT` | `PI_UA` | f₁ |
| `ACM_ecoIMPACT` | `PI_MCA` | f₁ |
| `DV_ecoIMPACT` | `PI_DV` | f₁ |
| `PI_AoI` | `PI_AoI` | f₁ |
| `RI_UA`, `RI_ACM` | `RI_UA`, `RI_MCA` | f₁ |
| `PSV_*`, `EDV_*`, `S_DV`, `D_DV`, `a_DV` | velocity peaks / EDV | f₂ |
| `ICT`, `ET`, `IRT` | `ICT_LV`, `ET_LV`, `IRT_LV` | f₃ |
| `MPI` | `MPI_LV` | validation only |

Optional metrics are included only when finite in the patient row.

---

## 4. Physiology: Constraints and Penalties (Not Objectives)

### Hard constraints (G ≤ 0)

Defined in `moo_constraints.py`: simulation success, timing extraction validity, CCO, coronary fraction, dominance, atrial pressure ordering, stroke volume, ventricular pressure.

Note: `g_timing` flags **invalid LV interval extraction** (penalty ≥ 1000), not timing mismatch — mismatch is handled in f₃.

### Soft penalties (logged, not in F)

CCO, coronary, dominance, pressure, SV, ventricular pressure, sarcomere, regularization, brain symmetry, and GA penalties are computed for logging and adaptive assessment but **not** added to the MOO objective vector.

---

## 5. Scalar CMA-ES Path (Shared Grouping)

Single-objective runs (`scripts/hpc/run_optimisation.sh`, `scripts/hpc/run_adaptive_optimisation.sh`) use the same three-group primary loss via `compute_grouped_biomarker_loss()` in `optimise.py`. LV timing is in the **primary** objective (`λ_timing`); legacy `λ_cardiac_timing` penalty defaults to `0.0`.

---

## 6. Parallel Evaluation and Termination

- Batch evaluation via multiprocessing (`n_workers` = Slurm CPUs).
- **Patience-only termination:** `MultiObjectiveSpaceTermination` with default patience **10** generations and tolerance **0.001** (`only_feas=True`). There is no max-generation cap.
- Metadata written to `moo_meta.json` with `termination_reason: converged_early`.

---

## 7. Post-Processing and Knee Selection

1. Pareto front → `pareto_front.json` (includes `formulation.mode` and `formulation.objective_names`)
2. Knee selection: closest feasible point to the origin in normalized objective space
3. Export → `optimization_results.json` → `analyze.py`

Selection methods: `knee` (all formulations); `min-angle-independent`, `min-angle-dependent`, `min-timing` (and `min-f1`/`min-f2`/`min-f3` aliases) only for **grouped** formulation.

For per-biomarker or high-dimensional fronts, `analyze_pareto.py` writes pairwise scatter plots and parallel-coordinates plots with metric labels.

---

## 8. Running Jobs

```bash
# Default: grouped MOO with velocity objectives
sbatch scripts/hpc/run_moo_optimisation.sh 952

# Grouped MOO without velocity objectives
INCLUDE_VELOCITY_OBJECTIVES=false sbatch scripts/hpc/run_moo_optimisation.sh 952

# Per-biomarker MOO with velocity
MOO_OBJECTIVE_FORMULATION=per_biomarker sbatch scripts/hpc/run_moo_optimisation.sh 952
```

Environment overrides:

| Variable | Default | Description |
|----------|---------|-------------|
| `MOO_OBJECTIVE_FORMULATION` | `grouped` | `grouped` or `per_biomarker` |
| `INCLUDE_VELOCITY_OBJECTIVES` | `true` | Set to `false` to exclude velocity peaks from MOO |
| `LAMBDA_DIMENSIONLESS` | `2.0` | f₁ / dimensionless metric weight |
| `LAMBDA_VELOCITY` | `1.0` | f₂ / velocity metric weight |
| `LAMBDA_TIMING` | `1.0` | f₃ / timing metric weight |
| `POP_SIZE` | `100` | NSGA-II population |
| `EARLY_STOP_PATIENCE` | `10` | Feasible Pareto stall generations before stop |
| `EARLY_STOP_TOL` | `0.001` | Objective-space convergence tolerance |

---

## 9. Adaptive MOO (Future Work)

Scalar adaptive penalty escalation (`scripts/hpc/run_adaptive_optimisation.sh`) is not yet wired to NSGA-II. MOO runs currently rely on hard G constraints during search. A future `run_adaptive_moo_stages.py` could tighten constraints between MOO stages.

---

## 10. Compatibility Note

Pareto fronts from the previous 2-objective formulation (Doppler vs cardiac homeostasis) are **not** compatible with this 3-group biomarker formulation.
