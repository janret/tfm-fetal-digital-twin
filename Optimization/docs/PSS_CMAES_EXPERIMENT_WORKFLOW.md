> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Parameter Subset Selection (PSS) + CMA-ES Dimensionality Benchmark

**Document purpose:** End-to-end workflow for the master's thesis experiment that benchmarks how optimization dimensionality \(K\) affects CMA-ES performance when calibrating the fetal 0D lumped-parameter cardiovascular model (`model_fetal_36`) against clinical Doppler biomarkers.

**Status:** Completed (all benchmark scripts implemented, 36-run experiment executed, and recommendation compiled).

---

## Table of contents

1. [Scientific motivation](#1-scientific-motivation)
2. [System overview](#2-system-overview)
3. [Key files and directories](#3-key-files-and-directories)
4. [Phase 0 — Prerequisites](#4-phase-0--prerequisites)
5. [Phase 1 — Sensitivity analysis ranking (PSS Step 1)](#5-phase-1--sensitivity-analysis-ranking-pss-step-1)
6. [Phase 2 — Parameter set sizing (PSS Step 2)](#6-phase-2--parameter-set-sizing-pss-step-2)
7. [Phase 3 — CMA-ES benchmark execution (PSS Step 3)](#7-phase-3--cma-es-benchmark-execution-pss-step-3)
8. [Phase 4 — Analysis and recommendation (PSS Step 4)](#8-phase-4--analysis-and-recommendation-pss-step-4)
9. [Parameter normalization (critical)](#9-parameter-normalization-critical)
10. [Cost function and constraints](#10-cost-function-and-constraints)
11. [Invalid-candidate taxonomy](#11-invalid-candidate-taxonomy)
12. [Covariance and identifiability diagnostics](#12-covariance-and-identifiability-diagnostics)
13. [Benchmark grid (36 runs)](#13-benchmark-grid-36-runs)
14. [Decision criteria](#14-decision-criteria)
15. [Troubleshooting](#15-troubleshooting)
16. [Quick command reference](#16-quick-command-reference)
17. [Benchmark Results & Recommendations](#17-benchmark-results--recommendations)

---

## 1. Scientific motivation

### The problem

The fetal cardiovascular model has **129+ tunable parameters** (resistances \(R\), compliances \(C\), inertances \(L\), chamber mechanics, shunt properties). Clinical data provides roughly **19 independent biomarker constraints** per patient (PI, CPR, PSV/EDV, DV waves, cardiac timing). Optimizing too many parameters relative to constraints causes:

- **Unidentifiability** — flat directions in the cost landscape; many parameter combinations produce similar biomarker fits.
- **Slow CMA-ES convergence** — covariance adaptation costs \(O(K^2)\) evaluations per generation.
- **Silent failure modes** — solver crashes or boundary violations masked as a single "invalid" flag.

### The experiment

Use **Sobol sensitivity analysis** to rank parameters, select three nested subsets (Sets A, B, C) with \(K \approx 10\), \(19\), and \(28\), and run **identical CMA-ES calibrations** across four IMPACT patients with three random seeds each. Compare final cost, convergence speed, covariance condition number, and failure modes to choose the best trade-off between **fitting accuracy** and **numerical identifiability**.

---

## 2. System overview

```mermaid
flowchart LR
    subgraph inputs [Inputs]
        SA["SA Sobol results"]
        XLSX["Clinical Excel"]
        MODEL["model_fetal_36"]
    end

    subgraph phase1 [Phase 1 Ranking]
        RANK["pss_rank_parameters.py"]
        RANK --> RCSV["parameter_ranking.csv"]
        RANK --> RJSON["parameter_sets.json"]
    end

    subgraph phase3 [Phase 3 Optimization]
        BATCH["scripts/hpc/run_pss_batch.sh"]
        OPT["optimise.py"]
        BATCH --> OPT
    end

    subgraph phase4 [Phase 4 Analysis]
        ANALYZE["analyze_pss_experiment.py"]
        ANALYZE --> DASH["pss_dashboard.png"]
        ANALYZE --> REC["pss_recommendation.md"]
        ANALYZE --> NULL["null_space_analysis_*.json"]
    end

    SA --> RANK
    RJSON --> BATCH
    XLSX --> OPT
    MODEL --> OPT
    OPT --> RESULTS["pss_experiment_results/"]
    RESULTS --> ANALYZE
```

---

## 3. Key files and directories

| Path | Role |
|------|------|
| `SA/results_sobol_only/` | Sobol \(S_1\), \(S_T\) indices for 56 model outputs × 129 parameters |
| `SA/sa_constraints_config.json` | Per-parameter `bounds_multiplier` and structural constraints |
| `model_fetal_36/Main.cellml` | Fetal 0D closed-loop model (CellML) |
| `Optimization/optimise.py` | CMA-ES optimizer and cost function |
| `Optimization/scaling.py` | Bound-relative \([0,1]\) parameter normalization |
| `Optimization/constraints.py` | Structural SA constraints + penalty terms |
| `Optimization/constraints.md` | Human-readable constraint reference |
| `Optimization/data/IMPACT_optimisation_patients.xlsx` | Clinical targets for patients 814, 952, 933, 924 |
| `Optimization/pss_rank_parameters.py` | SA parsing + parameter ranking |
| `Optimization/scripts/hpc/run_pss_experiment.sh` | Single SLURM job launcher |
| `Optimization/scripts/hpc/run_pss_batch.sh` | 36-job batch submission |
| `Optimization/analyze_pss_experiment.py` | Aggregate results + dashboard |
| `Optimization/pss_results/` | Ranking outputs and final dashboard |
| `Optimization/pss_experiment_results/` | Per-run optimization folders |

---

## 4. Phase 0 — Prerequisites

### Environment

- Python environment with `cma`, `numpy`, `pandas`, `matplotlib`
- SUNDIALS + `libcellmlSolver` (HPC module or conda fallback)
- `PYTHONPATH` includes `Optimization/` and project root (see `scripts/hpc/run_optimisation.sh`)

### Data checks

```bash
# Verify SA results exist
ls SA/results_sobol_only/sobol_stats_PI_UA.csv
ls SA/results_sobol_only/sobol_stats_CPR.csv

# Verify clinical workbook
ls Optimization/data/IMPACT_optimisation_patients.xlsx

# Verify model
ls model_fetal_36/Main.cellml
```

### Patients in this experiment

| Patient ID | GA (weeks) | Notes |
|------------|------------|-------|
| 814 | 34.2 | IMPACT cohort |
| 952 | 34.1 | IMPACT cohort |
| 933 | 34.6 | IMPACT cohort |
| 924 | 34.0 | IMPACT cohort |

All four patients share **N_biomarkers = 19** active optimization targets.

---

## 5. Phase 1 — Sensitivity analysis ranking (PSS Step 1)

### Script

```bash
python Optimization/pss_rank_parameters.py \
    --sa-dir SA/results_sobol_only \
    --sa-config SA/sa_constraints_config.json \
    --output-dir Optimization/pss_results
```

### What it does

1. Loads Sobol total-order indices \(S_{T,ij}\) from `sobol_stats_<metric>.csv` for each **optimization-relevant** biomarker (not all 56 SA outputs).
2. Maps optimizer metric names to SA file names (e.g. `PI_AoI` → `PI_AI`; `PSV_AoI` / `EDV_AoI` → mean of `Qo_mean_AI` and `AI_IFI`).
3. Computes aggregate importance per parameter \(j\):

\[
I_j = \sqrt{\sum_{i=1}^{M} w_i \cdot \bigl(S_{T,ij}\bigr)^2}
\]

4. Ranks all 140 SA-bounded parameters by descending \(I_j\).
5. Writes nested Sets A, B, C (see Phase 2).

### Clinical priority weights \(w_i\)

| Tier | Weight \(w_i\) | SA metrics |
|------|----------------|------------|
| **Dimensionless** | 2.0 | `PI_UA`, `PI_MCA`, `PI_DV`, `PI_AI`, `CPR`, `RI_UA`, `RI_MCA` |
| **Velocity / timing** | 1.0 | `PSV_UA`, `PSV_MCA`, `EDV_UA`, `EDV_MCA`, `DV_S_peak`, `DV_D_peak`, `DV_a_wave`, `Qo_mean_AI`, `AI_IFI`, `MPI_LV` |

Matches `optimise.py`: `lambda_dimensionless=2.0`, `lambda_velocity=1.0`, `lambda_timing=1.0` (MPI_LV is the SA proxy for ICT/ET/IRT).

**Note:** `parameter_sets.json` weights affect **PSS parameter ranking only**. The 36 HPC calibration runs use `optimise.py`'s cost function directly.

### Outputs

| File | Content |
|------|---------|
| `pss_results/parameter_ranking.csv` | Full ranked table: `I_j`, tier contributions, group/subgroup, `in_DEFAULT_OPT` |
| `pss_results/parameter_sets.json` | Nested lists for Sets A (K=10), B (K=19), C (K=28) |
| `pss_results/parameter_ranking.png` | Bar chart of top 30 parameters |

### Manual review checklist

- [ ] Top-ranked parameters are physiologically plausible (placenta, brain, isthmus, shunts dominate).
- [ ] Set C includes expected expansions beyond the current 29-param vector (`Raa`, `Rdtao`, `Vwall_rv`, `Rdaao`, `Che`, …).
- [ ] Symmetric pairs (e.g. `R_L_br` / `R_R_br`) appear consistently when both are in a set.

---

## 6. Phase 2 — Parameter set sizing (PSS Step 2)

### Constraint accounting

**N_biomarkers = 19** per patient:

| Group | Metrics | Count |
|-------|---------|-------|
| Dimensionless | PI_UA, PI_MCA, CPR, RI_UA, RI_MCA, PI_DV, PI_AoI | 7 |
| Velocity | PSV_UA, PSV_MCA, PSV_AoI, EDV_UA, EDV_MCA, EDV_AoI | 6 |
| DV peaks | DV_S_peak, DV_D_peak, DV_a_wave | 3 |
| Cardiac timing | ICT_LV, ET_LV, IRT_LV | 3 |

**N_penalties ≈ 10** soft physiological regularization terms (CCO, coronary fraction, dominance, atrial pressure, SV, ventricular pressure, sensitivity reg, brain symmetry, GA anchor, optional sarc).

Effective constraint count ≈ **29**, comparable to the current full 29-parameter optimizer.

### Three nested sets

| Set | Label | K | Formula | Intent |
|-----|-------|---|---------|--------|
| **A** | Conservative | 10 | `round(N/2)` | High identifiability; may under-fit |
| **B** | Balanced | 19 | `N_biomarkers` | Recommended starting point |
| **C** | Aggressive | 29 | `N + ceil(N/2)` | Maximum SA-driven flexibility; expansion beyond DEFAULT_29 |

Sets are **nested**: every parameter in A is also in B and C.

### Parameter groups preserved

When both members of a coupled group are in the active set, scaling is applied together:

- `Amref_la` ↔ `Amref_ra`
- `C_L_br` ↔ `C_R_br`
- `R_L_br` ↔ `R_R_br`
- `Rivc_la` ↔ `Rivc_ra`

---

## 7. Phase 3 — CMA-ES benchmark execution (PSS Step 3)

### Single run (local or SLURM)

```bash
# After implementation:
sbatch Optimization/scripts/hpc/run_pss_experiment.sh 952 B 42
# Arguments: <patient_id> <set_label A|B|C> <seed>
```

### Full benchmark (36 jobs)

```bash
bash Optimization/scripts/hpc/run_pss_batch.sh
# Submits: 4 patients × 3 sets × 3 seeds

# Submit + wait for queue + auto-resubmit timeouts once (max 2 attempts/job):
bash Optimization/scripts/hpc/run_pss_batch.sh --wait-resubmit
```

### HPC timeout / retry policy (8 h wall time)

Each job has **at most 2 attempts**. Outputs use a **stable directory** per cell:
`pss_experiment_results/<patient>_<set>_seed<seed>/`.

| File | Purpose |
|------|---------|
| `pss_results/pss_job_registry.json` | Status of all 36 jobs (submitted, running, completed, timeout, failed) |
| `pss_results/pss_job_failures.md` | Human-readable list of timeouts and permanent failures |
| `<output_dir>/pss_run_status.json` | Written only when a run finishes successfully |

On SLURM timeout (or incomplete run), the EXIT trap records `timeout` / `incomplete` in the
registry. **Attempt 2** warm-starts from `generation_states/best.json` when available.

```bash
# After the initial batch (manual resubmit round):
bash Optimization/run_pss_resubmit.sh

# Or poll the queue, resubmit once, poll again:
bash Optimization/run_pss_wait_and_resubmit.sh
```

Permanent failures (`status: failed` after 2 attempts) are listed in `pss_job_failures.md`
for manual inspection; they are excluded from benchmark aggregation until fixed.

### Fixed hyperparameters (all runs)

| Setting | Value | Notes |
|---------|-------|-------|
| `sigma0` | 0.3 | Initial CMA-ES step size in normalized space |
| `popsize` (λ) | `4 + floor(3·ln K)` per set | CMA-ES theory default (A:10, B:12, C:14) |
| `n_workers` | = λ | Match CPUs so one parallel wave per generation |
| SLURM CPUs | `sbatch --cpus-per-task=λ` | Set per PSS set in `scripts/hpc/run_pss_batch.sh` |
| `seed` | 42, 123, 456 | Three replicates per cell |
| `t_final` | 20 s | Simulation duration |
| `lambda_dimensionless` | 2.0 | PI, RI, CPR group |
| `lambda_velocity` | 1.0 | PSV, EDV, DV peaks |
| `lambda_timing` | 1.0 | ICT, ET, IRT |
| SA hard bounds | **Off** | `--no-parameter-bounds` (default in PSS scripts) |
| Warm-start | **Off** on attempt 1 | Attempt 2 resumes from `generation_states/best.json` after timeout |
| Max attempts | 2 | Tracked in `pss_job_registry.json` |
| Clinical data | `IMPACT_optimisation_patients.xlsx` | Same for all runs |

### Per-run output directory

```
Optimization/pss_experiment_results/
  952_B_seed42/
    pss_run_status.json          # present only when complete
    optimization_results.json
    generation_states/best.json
    optimization_results.json      # Final metrics + diagnostics
    optimization_log.csv           # Every candidate evaluation
    generation_states/             # Per-generation best snapshots
    nominal_parameter_values.json
    baseline_outputs.json
    terminal_output.log
    analysis_952.log                 # Post-run analyze.py output
```

### What `optimise.py` records (extensions)

In `optimization_results.json` → `optimization.diagnostics`:

- `covariance_condition_number`, `covariance_eigenvalues`, `covariance_matrix`
- `invalid_rate_bounds`, `invalid_rate_solver`
- `penalty_activation_rate`
- `normalization_scheme`, per-parameter `{lo_abs, hi_abs, nominal}`

Each row in `optimization_log.csv` includes `invalid_reason` ∈ `{null, bounds, solver}`.

---

## 8. Phase 4 — Analysis and recommendation (PSS Step 4)

### Script

```bash
python Optimization/analyze_pss_experiment.py \
    --results-dir Optimization/pss_experiment_results \
    --output-dir Optimization/pss_results
```

### Outputs

| File | Description |
|------|-------------|
| `pss_benchmark_summary.csv` | One row per run (36 rows) |
| `pss_benchmark_aggregated.csv` | Mean ± std per (patient, set) across seeds |
| `pss_dashboard.png` | 2×3 comparative panels |
| `pss_recommendation.md` | Auto-generated narrative recommendation |
| `null_space_analysis_*.json` | Eigenvectors for high cond(C) runs |

### Dashboard panels

1. Final cost vs K (error bars = seed std)
2. Generations to converge vs K
3. Covariance condition number vs K (log scale)
4. `invalid_rate_bounds` vs K
5. `invalid_rate_solver` vs K
6. Cross-seed cost variance vs K (reproducibility)

### Null-space analysis (high cond(C) runs)

When `cond(C) > 1e6`:

1. Eigendecompose final CMA-ES covariance matrix \(C = V \Lambda V^\top\).
2. Extract the 3 smallest eigenvalues and eigenvectors.
3. Map components to parameter names — these reveal **which linear combinations are unidentifiable** (the "flat valley" of the cost function).
4. Example interpretation: a dominant eigenvector coupling `Rplac` and `Rua` suggests redundant placental–umbilical resistance tuning.

---

## 9. Parameter normalization (critical)

CMA-ES must **never** receive raw physical parameter values. Parameters span ~15 orders of magnitude (e.g. \(R \sim 10^7\) Pa·s/m³, \(C \sim 10^{-10}\) m³/Pa).

### Transformation (bound-relative \([0, 1]\))

Implemented in `Optimization/scaling.py`:

```
lo_abs = nominal × bounds_multiplier[0]
hi_abs = nominal × bounds_multiplier[1]
x_norm = 0.5                          at nominal
val    = lo_abs + x_norm × (hi_abs - lo_abs)   before simulation
```

- CMA-ES searches in **dimensionless** \(x_\text{norm}\) space.
- \(\sigma_0 = 0.3\) applies uniformly across all \(K\) dimensions.
- Physical values are restored only inside `evaluate_candidate()`, after parameter groups and SA structural constraints.

### Why not \([-1, 1]\)?

The existing optimizer, warm-start JSON format, and nominal center all use \([0, 1]\) with \(x_0 = 0.5\). Switching coordinates would break compatibility without benefit, since \(\sigma_0\) already operates in the correct scale-free space.

### Set C expansion guardrails

Every parameter in `--opt-param-names` must:

1. Have `bounds_multiplier` in `sa_constraints_config.json`.
2. Pass through the same normalization pipeline as the original 29 parameters.
3. Be validated by `Optimization/test_pss_normalization.py` before HPC submission.

### Hard bounds vs regularization (PSS default: no hard bounds)

`bounds_multiplier` in `SA/sa_constraints_config.json` defines the **normalization span**
(\(x_\text{norm}=0\) at `lo_mult`, \(0.5\) at nominal, \(1\) at `hi_mult`). Values may
extrapolate beyond \([0,1]\) when hard bounds are off.

| Mode | Flag | Behaviour |
|------|------|-----------|
| **Hard SA bounds** (legacy) | default in `optimise.py` | Reject candidates outside `bounds_multiplier`; ~40–99% invalid in high‑K PSS runs |
| **No hard bounds** (PSS default) | `--no-parameter-bounds` / `NO_PARAMETER_BOUNDS=1` in `scripts/hpc/run_pss_experiment.sh` | Only enforce \(R,C,V_\text{wall}>0\); drift limited by `lambda_reg` (Sobol-weighted), `lambda_ga` (GA anchor), plus CCO/SV/pressure constraints |

After a benchmark, run `python Optimization/analyze_pss_bound_hits.py` to see which
parameters sit on or outside SA limits at the best solution (`pss_bound_hits_*.csv`).

---

## 10. Cost function and constraints

### Primary biomarker loss

Grouped mean squared error (scale-invariant per metric):

```
L_primary = λ_dim · mean(J_dim) + λ_vel · mean(J_vel) + λ_timing · mean(J_timing)
```

Default: `λ_dim = 2.0`, `λ_vel = 1.0`, `λ_timing = 1.0`.

### Total scalar loss (CMA-ES objective)

```
J = L_primary
  + λ_cco · J_cco           (CCO stability)
  + λ_cor · J_cor           (coronary fraction ≈ 3%)
  + λ_dom · J_dom           (RV/LV dominance)
  + λ_pressure · J_pressure (LA < RA pressure)
  + λ_sv · J_sv             (stroke volume)
  + λ_vent · J_vent         (ventricular pressure waveform)
  + λ_reg · J_reg           (sensitivity-weighted L2)
  + λ_brain · J_brain       (L/R brain symmetry)
  + λ_ga · w_ga · J_ga      (GA-scaled nominal anchor)
```

See `Optimization/constraints.md` for default \(\lambda\) values and formulas.

### Structural constraints (pre-simulation)

Applied in `constraints.py` before each simulation:

- R–C coupling (preserve \(\tau = R \times C\))
- Scale-together groups
- Symmetry averaging
- Hierarchy inequalities
- Temporal sum limits

---

## 11. Invalid-candidate taxonomy

Failed candidates receive `objective = 1e6` but are classified separately:

| `invalid_reason` | Meaning | Typical cause in fetal model |
|------------------|---------|------------------------------|
| `bounds` | Physical/boundary violation | CMA-ES proposed \(x_\text{norm}\) mapping outside SA bounds; negative compliance |
| `solver` | Numerical failure | Limit-cycle solver diverges; timeout; NaN biomarker extraction; extreme shunt configurations |

### Rates tracked

```
invalid_rate_bounds = n_bounds / n_evals
invalid_rate_solver = n_solver / n_evals
```

### Thesis interpretation guide

| Pattern | Interpretation |
|---------|----------------|
| Set C: ↑ solver, stable bounds | CMA-ES finds mathematically singular shunt/resistance combinations |
| Set C: ↑ bounds, stable solver | Search space too wide; tighten bounds or reduce K |
| Set A: low invalid, high cost | Under-parameterized — cannot reach clinical targets |
| All sets: high seed variance | Stochastic instability — do not adopt that set as default |

---

## 12. Covariance and identifiability diagnostics

CMA-ES adapts a covariance matrix \(C\) over generations. At termination:

| Metric | Healthy | Concerning |
|--------|---------|------------|
| `cond(C)` | \(< 10^4\) | \(> 10^6\) — elongated search ellipsoid |
| Smallest eigenvalue | \(\gg 0\) | \(\approx 0\) — null direction exists |
| Cross-seed cost std | \(< 15\%\) of mean | \(> 15\%\) — non-reproducible |

The **condition number** alone flags over-parameterization. **Eigenvectors of the smallest eigenvalues** identify *which* parameters form redundant combinations — essential for defending Set B vs Set C in the thesis.

---

## 13. Benchmark grid (36 runs)

| Dimension | Values |
|-----------|--------|
| Patients | 814, 952, 933, 924 |
| Sets | A (K=10), B (K=19), C (K=28) |
| Seeds | 42, 123, 456 |
| **Total** | **36 runs** |

### SLURM resource estimate (per job)

- Time: 6 h
- CPUs: 13
- Memory: 48 GB
- Partition: `high` (see `scripts/hpc/run_optimisation.sh`)

With full parallel submission, wall-clock ≈ single job duration; total core-hours ≈ 36 × 6 × 13 ≈ 2,808 core-hours.

---

## 14. Decision criteria

### Recommend Set B (K = 19) when

- Mean final cost ≥ 90% of Set C across patients and seeds.
- `cond(C)` substantially lower than Set C.
- `invalid_rate_solver` < 5%.
- Cross-seed cost std < 15% of mean.

### Flag Set C when

- `cond(C) > 1e6` or sharp `invalid_rate_solver` increase with stable `invalid_rate_bounds`.
- Cite null-space eigenvectors in thesis discussion (e.g. redundant `R_plac` / `R_ua` / `R_aa` coupling).

### Flag Set A when

- Mean primary loss > 20% worse than Set B across patients — under-parameterized.

### Forward action

If Set B passes all gates, adopt its parameter list as `PSS_OPT_PARAM_NAMES` for production patient calibration.

---

## 15. Troubleshooting

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| All objectives = 1e6 | SUNDIALS path missing on compute node | Check `SUNDIALS_INCLUDE/LIB` in SLURM log |
| Missing Sobol file warnings | Metric name mismatch | Verify mapping in `pss_rank_parameters.py` |
| Set C only fails | New params lack bounds in SA config | Add `bounds_multiplier` or remove from Set C |
| High cond(C) everywhere | K too large for constraints | Prefer Set A or B |
| High solver invalid, low bounds | Fetal circulation singularities | Review null-space eigenvectors; reduce shunt-related params in set |
| Large seed variance | Stochastic multimodality | Increase seeds or tighten K |

---

## 16. Quick command reference

```bash
# ── Phase 1: Rank parameters ──────────────────────────────────────
python Optimization/pss_rank_parameters.py

# ── Phase 1 review ────────────────────────────────────────────────
head -20 Optimization/pss_results/parameter_ranking.csv
cat Optimization/pss_results/parameter_sets.json | python -m json.tool

# ── Phase 3: Local test (single run) ─────────────────────────────
python Optimization/optimise.py \
    --patient-id 952 \
    --opt-param-names Optimization/pss_results/parameter_sets.json \
    --sa-results-dir SA/results_sobol_only \
    --seed 42 \
    --output Optimization/pss_experiment_results/952_B_seed42_test

# ── Phase 3: HPC batch ────────────────────────────────────────────
bash Optimization/scripts/hpc/run_pss_batch.sh

# ── Phase 4: Analyze ──────────────────────────────────────────────
python Optimization/analyze_pss_experiment.py

# ── Unit test (normalization) ─────────────────────────────────────
python -m pytest Optimization/test_pss_normalization.py -v
```

---

## Execution timeline (recommended order)

```
1. pss_rank_parameters.py     → Review parameter_ranking.csv
2. Implement optimise.py extensions + shell scripts
3. test_pss_normalization.py  → Local pass
4. Single test run (1 patient, 1 set, 1 seed) → Verify diagnostics in JSON
5. scripts/hpc/run_pss_batch.sh           → Submit 36 SLURM jobs
6. analyze_pss_experiment.py    → Dashboard + recommendation
7. Thesis write-up              → Cite null-space eigenvectors + invalid taxonomy
```

---

## 17. Benchmark Results & Recommendations

The 36-run Parameter Subset Selection benchmark was successfully run across both bounded and unbounded configurations:

### A. Unbounded Run Configuration (Default PSS)
* Enforces physical boundaries ($R, C > 0$, etc.) but does not reject parameter adjustments outside hard SA limits.
* **Recommendation**: **Set B (K=19)**
  * **Mean Primary Loss**: `0.9783 ± 0.0759` (excellent convergence and fitting accuracy)
  * **Mean Covariance Condition Number**: `4.08` (exceptionally low, highlighting parameter identifiability)
  * **Mean Solver Invalid Rate**: `2.08%`
  * **Cross-Seed Cost Coefficient of Variation**: `7.8%` (robust across initialization seeds)
* **Rationale**: Set B yields the optimal balance of parameter space freedom, low fitting error, and high numerical stability.

### B. Bounded Run Configuration
* Rejects proposed parameters that step outside the narrow Sobol-derived boundaries.
* **Recommendation**: **Set A (K=10)**
  * **Mean Primary Loss**: `2.6331 ± 0.2075` (higher fitting error due to restricted bounds)
  * **Mean Covariance Condition Number**: `4.12`
  * **Mean Solver Invalid Rate**: `0.20%`
  * **Cross-Seed Cost Coefficient of Variation**: `7.9%`
* **Rationale**: Due to the severe bounds restriction, larger sets (Set B & C) experienced high boundary invalid rates (~98-99%), restricting the optimizer's capability to search efficiently.

---

*Last updated: 2026-06-21 — Updated status to completed, removed file placeholders, and documented finalized benchmark results.*
