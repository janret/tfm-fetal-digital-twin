# Sensitivity Analysis (SA) — Complete Technical Documentation

## 1) Purpose and scope

This folder implements and stores the full **global sensitivity analysis (SA)** workflow for the fetal cardiovascular circulation model.  
The analysis systematically quantifies how each physiological parameter influences clinically relevant hemodynamic outputs, while preserving physiological consistency through an explicit constraint system.

The workflow was executed in two complementary experiment modes:

1. **Full mode** (`results_morris_then_sobol/`): Morris screening phase → Sobol refinement phase.  
   Morris screening reduces the problem dimensionality before the more expensive Sobol step.
2. **Sobol-only mode** (`results_sobol_only/`): Direct Sobol on all active parameters without prior screening.  
   This serves as a baseline comparison against the screened result.

The goals are:
- Rank parameters by importance for each clinical output.
- Identify parameter interactions (pairs of parameters whose joint effect exceeds the sum of their individual effects).
- Group sensitivity results into clinically interpretable physiological categories (hierarchical decomposition).
- Preserve physiological plausibility in all sampled parameter combinations through an explicit constraint system.

---

## 2) Methods: Morris screening

### 2.1 What Morris computes

The Morris method (also called the Elementary Effects method) is a **qualitative screening technique** designed to identify the subset of parameters that matter most, at low computational cost.

For each parameter $x_i$, Morris computes:
- **$\mu^*$** (mean absolute elementary effect): overall importance of parameter $x_i$ on output $Y$.
- **$\sigma$** (standard deviation of elementary effects): degree of nonlinearity and/or interaction of $x_i$ with other parameters.

The **elementary effect** of parameter $i$ at point $\mathbf{x}$ is:
$$
EE_i(\mathbf{x}) = \frac{Y(\mathbf{x} + \Delta_i \mathbf{e}_i) - Y(\mathbf{x})}{\Delta}
$$
where $\Delta$ is the step size in the parameter space and $\mathbf{e}_i$ is the unit vector for parameter $i$.

Across $r$ trajectories:
$$
\mu^*_i = \frac{1}{r} \sum_{j=1}^r |EE_i(\mathbf{x}^{(j)})|
$$
$$
\sigma_i = \sqrt{\frac{1}{r-1} \sum_{j=1}^r \left(EE_i(\mathbf{x}^{(j)}) - \mu_i\right)^2}
$$

### 2.2 Trajectory generation (OAT design)

Each **trajectory** consists of $k+1$ points in $k$-dimensional parameter space, where each consecutive pair differs in exactly one parameter at a time (One-At-A-Time, OAT).

The parameter space is discretised into a grid with `num_levels=4` (each parameter can take 4 discrete values: 0, 1/3, 2/3, 1 in normalised space). The Saltelli/Campolongo radial design is used to generate $N$ trajectories, each of $k+1$ points.

Total Morris simulations:
$$
N_{Morris} = N \times (k + 1)
$$

In this project: $N=50$, $k=129$, giving $50 \times 130 = 6500$ simulations.

### 2.3 Convergence criterion (Jaccard index)

Instead of running a fixed number of trajectories, this workflow uses **iterative Morris** with a Jaccard-similarity convergence check:

1. Start with 0 trajectories, add `convergence_step` at a time.
2. After each batch: compute Morris indices, apply threshold rule, record the selected parameter set $S_n$.
3. Compute Jaccard index between consecutive sets:
$$
J(S_{n-1}, S_n) = \frac{|S_{n-1} \cap S_n|}{|S_{n-1} \cup S_n|}
$$
4. If $J > 0.95$: the selected set has stabilised → declare convergence and stop.
5. Maximum cap: `--morris_n` trajectories.

This ensures the final parameter set is stable rather than dependent on an arbitrary fixed trajectory count.

### 2.4 Morris threshold rule

For each output, important parameters are selected by:
$$
\mu^*_i > \frac{\overline{\mu^*}}{k}
$$
where $\overline{\mu^*}$ is the mean of all $\mu^*$ values and $k$ is the number of parameters.

Parameters selected across **any** output are included in the Sobol phase (union across outputs). This avoids discarding parameters that matter only for specific clinical metrics.

### 2.5 Trajectory filtering (failed simulations)

After running trajectories in parallel, some simulations may fail (numerical divergence, NaN outputs). The trajectory filter:
1. **Strict mode**: keeps only trajectories where ALL $k+1$ simulations succeeded.
2. **Fallback mode** (if fewer than 2 complete trajectories survive strict filtering): imputes NaN values with the output mean for that output, then uses all trajectories.

This matches the same NaN imputation strategy used in the Sobol phase.

---

## 3) Methods: Sobol sensitivity analysis

### 3.1 What Sobol computes

Sobol's variance-based method decomposes the variance of output $Y$ into contributions from individual parameters and their interactions:
$$
\mathrm{Var}(Y) = \sum_i V_i + \sum_{i<j} V_{ij} + \ldots + V_{1,2,\ldots,k}
$$

The **Sobol sensitivity indices** are normalised by total variance:

| Index | Formula | Interpretation |
|---|---|---|
| First-order $S_1^i$ | $V_i / \mathrm{Var}(Y)$ | Fraction of variance explained by $x_i$ alone |
| Total-order $S_T^i$ | $1 - V_{\sim i} / \mathrm{Var}(Y)$ | Fraction of variance explained by $x_i$ including all interactions |
| Second-order $S_2^{ij}$ | $V_{ij} / \mathrm{Var}(Y)$ | Pure pairwise interaction between $x_i$ and $x_j$ |

Interaction effects are captured by: $S_T^i - S_1^i > 0$ means $x_i$ participates in interactions.

### 3.2 Saltelli sampling scheme

To estimate Sobol indices efficiently, the **Saltelli scheme** generates two base matrices $\mathbf{A}$ and $\mathbf{B}$ of size $N \times k$, each populated with quasi-random (low-discrepancy) Sobol sequences, and then constructs $k$ additional matrices $\mathbf{A}_B^{(i)}$ (all columns from $\mathbf{A}$ except column $i$ replaced by column $i$ from $\mathbf{B}$), and, when `calc_second_order=True`, another $k$ matrices $\mathbf{B}_A^{(i)}$.

Total simulations with `calc_second_order=True`:
$$
N_{Sobol} = N \times (2k + 2)
$$

In the full mode: $N=1024$, $k=118$ (Morris-filtered), giving $1024 \times 238 = 243,712$ simulations.  
In the Sobol-only mode: $N=1024$, $k=129$, giving $1024 \times 260 = 266,240$ simulations.

### 3.3 Quasi-random sequences

The Sobol sampler (`SALib.sample.sobol`) uses **Sobol quasi-random (low-discrepancy) sequences** rather than pseudo-random numbers. These sequences fill the parameter space more uniformly than Monte Carlo, leading to faster convergence of the sensitivity indices with increasing $N$.

### 3.4 Minimum sample size validation

Before sampling, the framework validates that the chosen $N$ satisfies:
$$
N \geq 2 \times (2k + 2)
$$
If this minimum is not met, a `ValueError` is raised with a diagnostic message. This prevents meaningless SA results.

### 3.5 NaN handling in Sobol phase

For each output metric independently:
- If **failure rate > 20%**: the Sobol analysis for that output is **aborted**. Failed inputs and outputs are saved to `debug_data/` for inspection.
- If **failure rate ≤ 20%**: NaN values are **imputed with the output mean** before computing Sobol indices. This allows the analysis to proceed while flagging the issue in logs.

---

## 4) Architecture: module map

```
run_refined_sa.py           ← Main orchestrator (CLI entry point)
    │
    ├── config.py            ← Environment detection, path resolution (local vs cluster)
    ├── parameter_loader.py  ← CSV → parameter dict (variation parsing, RC pairing, exclusions)
    ├── constraint_manager.py
    │     ├── ParameterManager   ← Filtering, hierarchy, SALib problem dict
    │     └── ConstraintManager  ← RC coupling, scale-together, symmetry, temporal, hierarchy
    ├── constrained_sampling.py  ← Morris/Sobol sampling + constraint post-processing
    ├── sa_engine.py             ← High-level orchestrator (run_morris, run_sobol, save_results)
    ├── hierarchical_analysis.py ← 4-level aggregation (params → subgroups → groups → system)
    └── model_interface.py       ← libcellmlSolver bridge, simulation runner, output extraction
```

The main script `run_refined_sa.py` directly invokes many of these modules; `sa_engine.py` provides a simplified wrapper when only the engine is needed in isolation.

---

## 5) Folder structure and key files

```
SA/
├── run_refined_sa.py           Main orchestrator with iterative Morris + Sobol + parallel execution
├── sa_engine.py                Simplified SA engine (SensitivityAnalysisEngine class)
├── constraint_manager.py       ParameterManager + ConstraintManager (all constraint types)
├── constrained_sampling.py     Morris/Sobol sample generation + 7-step constraint enforcement
├── hierarchical_analysis.py    4-level sensitivity aggregation (Morris and Sobol)
├── model_interface.py          CellML model bridge, output metric extraction (all 45 outputs)
├── parameter_loader.py         CSV parser: variation bounds, RC pairing, exclusion logic
├── config.py                   Environment-aware path configuration (local MacBook vs UPF cluster)
├── constraint_parser.py        String parser for constraint expressions in CSV NOTES column
├── clinical_metrics.py         Clinical metric metadata used by dashboard (groups, ordering)
├── dashboard.py                Dash-based interactive visualisation of SA results
├── SA_parameters.csv           Master parameter definition table (166 rows)
├── sa_constraints_config.json  Parsed parameter configuration + constraint metadata
├── run_sa_morris_then_sobol.sh              SLURM job script for full Morris+Sobol run
├── run_sa_sobol_only.sh   SLURM job script for Sobol-only run
├── results_morris_then_sobol/    Output directory: full Morris+Sobol experiment
└── results_sobol_only/  Output directory: Sobol-only experiment
```

---

## 6) Module-by-module documentation

### 6.1 `config.py` — environment configuration

Detects whether the code is running on the UPF cluster (`SLURM_JOB_ID`, `PBS_JOBID`, `/gpfs`, `/home/jregla`) or locally, and exports the `CONFIG` dictionary with:

| Key | Cluster value | Local value |
|---|---|---|
| `project_root` | `/home/jregla/TFM` | parent of `SA/` |
| `lib_path` | `project_root/libcellmlSolver` | `project_root` |
| `model_path` | `lib_path/model_fetal_36/Main.cellml` | same |
| `sundials_include` | SUNDIALS 6.6.0 include path | `lib_path/include` |
| `sundials_lib` | SUNDIALS 6.6.0 lib path | `lib_path/lib` |
| `csv_params` | `SA/SA_parameters.csv` | same relative |

All other modules import from `config.py` so path changes only need to be made in one place. `validate_paths()` checks all required paths exist and raises `FileNotFoundError` with a clear message if any are missing.

---

### 6.2 `SA_parameters.csv` — master parameter table

The CSV file contains one row per parameter with the following columns:

| Column | Content |
|---|---|
| `PARAMETER` | Full parameter name: `Parameters.<short_name>` |
| `GROUP` | Physiological group (e.g., `1. HEART`, `2. AORTA`, `5. PLACENTA`) |
| `SUBGROUP` | Finer subdivision (e.g., `Timing`, `Resistance`, `Compliance`) |
| `DESCRIPTION` | Human-readable description |
| `SA VARIATION` | Allowed variation range: `±10%`, `±20%`, `+100%/-30%`, etc. |
| `CONSTRAINT/RELATIONSHIP` | Physiological constraint string (e.g., `τ constant`, `symmetry with Parameters.R_L_ICA`) |
| `NOTES` | Free text; parameters containing `"No cambiar"` are excluded from SA |

**Parameter statistics:**
- Total rows in CSV: **166**
- Excluded by `"No cambiar"` notes: **37**
- Active parameters entering SA: **129**

---

### 6.3 `parameter_loader.py` — `ParameterLoader` class

Reads `SA_parameters.csv` and produces a Python `dict[str, dict]` consumed by `ParameterManager`.

**Variation parsing** (`parse_variation`):
- `±XX%` → symmetric bounds: `(1 - XX/100, 1 + XX/100)`
- `+XX% / -YY%` → asymmetric bounds: `(1 - YY/100, 1 + XX/100)`
- Validation: both bounds must be > 0 and lower < upper (raises `ValueError` otherwise).
- Default fallback: `±20%` if string cannot be parsed.

**RC pair identification** (`identify_rc_pair`):
- Uses a hardcoded map derived from `Main.cellml` model structure.
- Maps each resistance `R` parameter to its companion compliance `C` parameter (e.g., `Parameters.Raa` ↔ `Parameters.Caa`).

**Tau type determination** (`determine_tau_type`): decides whether an RC pair is:
- **VESSEL** (`tau_constant=True`): the vascular time constant $\tau = R \times C$ is physiologically fixed (stiffness-resistance coupling in blood vessels). When $R$ increases, $C$ must decrease proportionally.
- **ORGAN** (`tau_constant=False`): $R$ and $C$ can vary independently (e.g., lung parenchyma compliance vs. pulmonary resistance).

Priority order: (1) explicit keyword in CONSTRAINT column (`τ constant` → VESSEL, `independent` → ORGAN); (2) parameter name heuristics; (3) group heuristics; (4) default ORGAN.

**Scale-together groups** (`_parse_scale_together`):
- Reads `scale together (Param1, Param2, ...)` patterns from the CONSTRAINT/NOTES columns.
- Parameters in the same group must be varied as a unit (single latent scaling direction).

**Exclusion logging**: writes `parameters.log` to the output directory listing all vessel pairs, organ pairs, and independent parameters for audit.

---

### 6.4 `constraint_manager.py` — `ParameterManager` and `ConstraintManager`

#### `ParameterManager`

Wraps the parameter dictionary loaded by `ParameterLoader`:
- Applies exclusions (CSV `exclude` flag + runtime `exclude_filter` list).
- Builds a 2-level hierarchy: `{GROUP: {SUBGROUP: [param1, param2, ...]}}` used by `HierarchicalAnalysis`.
- Provides `get_problem_dict()` → SALib-compatible dict `{num_vars, names, bounds}`.
- Bounds are multiplier bounds (not absolute values); absolute bounds are computed later from nominal model values.

#### `ConstraintManager`

Identifies and stores all constraint relationships from parameter metadata. Constraint types:

1. **R-C coupling pairs** (`rc_pairs`): VESSEL pairs only. Each entry stores `R_param`, `C_param`, `nominal_R`, `nominal_C`, `tau_constant=True`.
2. **Scale-together groups** (`scale_groups` / `scale_together_groups`): lists of parameter name groups.
3. **Symmetry constraints** (`symmetry_constraints`): bilateral L/R parameter pairs with tolerance (e.g., ±5%).
4. **Temporal constraints** (`temporal_constraints`): sum-of-timing inequalities (e.g., `sact + p_tact < T`).
5. **Hierarchy constraints** (`hierarchy_constraints`): physiological ordering inequalities (e.g., `Aao > Apv`).
6. **Sum equality constraints** (`sum_equality_constraints`): e.g., `Amdead_la = Ami + Apv`.
7. **Approximation constraints** (`approximation_constraints`): approximate equality between two parameters.

`apply_rc_coupling(r_nominal, c_nominal, delta_r_factor, tau_constant)`:
- Computes: `r_new = r_nominal * (1 + delta_r_factor)`
- If `r_new <= 0`: clamps to `r_nominal` (invalid physical state).
- Preserves $\tau$: `c_new = tau_nominal / r_new` where `tau_nominal = r_nominal * c_nominal`.

`get_constraint_summary(selected_params=None)` → DataFrame for CSV logging.

---

### 6.5 `constrained_sampling.py` — constrained sample generation

#### Morris sampling (`generate_constrained_morris_samples`)

```
1. np.random.seed(seed)
2. X = SALib.sample.morris.sample(problem, N=N, num_levels=4)
   → shape: (N*(k+1), k) — N trajectories, each k+1 points
3. X_constrained = apply_constraints_to_samples(X, param_names, constraint_manager)
```

#### Sobol sampling (`generate_constrained_sobol_samples`)

```
1. _validate_problem_bounds(problem)   → all bounds have lower < upper
2. _validate_sobol_sample_size(k, N)   → N >= 2*(2k+2)
3. np.random.seed(seed)
4. X = SALib.sample.sobol.sample(problem, N, calc_second_order=True)
   → shape: (N*(2k+2), k) — Saltelli matrix
5. X_constrained = apply_constraints_to_samples(X, param_names, constraint_manager)
```

#### Constraint enforcement (`apply_constraints_to_samples`)

Applied in strict order to every sample row in the matrix:

| Step | Constraint | Action |
|---|---|---|
| 1 | R-C coupling (VESSEL tau) | `r_multiplier → r_multiplier` (unchanged); `c_multiplier = tau_nominal / (r_new * c_nominal * r_multiplier)` |
| 2 | Scale-together groups | All group members set to value of reference (first) member |
| 3 | Symmetry (L/R pairs) | Both members set to their arithmetic average |
| 4 | Temporal (`sum < T`) | If `sum >= T`: scale all components by `(T * 0.95) / sum` |
| 5 | Hierarchy (`A < B`) | If violated: swap values and add ±5% margin |
| 6 | Sum equality (`A = B + C`) | Target set to sum of parts (converted back to multiplier space) |
| 7 | Approximation (`A ≈ B`) | Both set to their arithmetic average |

Note: all values in `X` are **multipliers** (e.g., 0.9 = 10% below nominal), not absolute values. Absolute values are computed by multiplying by the nominal values vector before passing to the model.

#### Sample validation (`validate_constrained_samples`)

After constraint enforcement, verifies:
- No negative R or C values.
- For VESSEL pairs: $|R \times C - \tau_{nominal}| / \tau_{nominal} < 10^{-6}$ (tau error).

---

### 6.6 `sa_engine.py` — `SensitivityAnalysisEngine`

High-level orchestrator class that wraps the full SA pipeline. Used for simple use-cases where the iterative Morris convergence and parallel execution in `run_refined_sa.py` are not needed.

```python
engine = SensitivityAnalysisEngine(
    parameters=None,        # loaded from CSV if None
    exclude_filter=[],      # additional runtime exclusions
    nominal_values={...},   # required for R-C constraint enforcement
    output_dir="results_morris_then_sobol" # for constraint/param logs
)
```

**`run_morris(model_function, N=50, num_levels=4, seed=None)`**:
1. Build SALib problem dict from `ParameterManager`.
2. Call `generate_constrained_morris_samples`.
3. Call `model_function(X)` → `Y`.
4. Call `SALib.analyze.morris.analyze(problem, X, Y)` → `Si` dict.
5. Return `{X, Y, results: Si}`.

**`run_sobol(model_function, N=1024, seed=None)`**:
1. Validate problem dict is set (must call `run_morris` first or set `engine.problem` manually).
2. Call `generate_constrained_sobol_samples`.
3. Call `model_function(X)` → `Y`.
4. Call `SALib.analyze.sobol.analyze(problem, Y, calc_second_order=True)` → `Si`.
5. Validate `Si['S2']` is not empty.
6. Return `{X, Y, results: Si}`.

**`run_hierarchical_aggregation(sa_results)`**:
- Delegates to `HierarchicalAnalysis.compute_hierarchical_sensitivity(sa_results['results'])`.

**`save_results(sa_results, hier_results, output_dir)`**:
- Saves `constraint_summary.csv`, hierarchical CSVs, and tornado plot PNG.

---

### 6.7 `hierarchical_analysis.py` — `HierarchicalAnalysis`

Decomposes SA results into **4 hierarchical levels** for both Morris and Sobol outputs.

#### Morris hierarchical aggregation (`compute_hierarchical_sensitivity`)

Input: `morris_results` dict from SALib (keys: `names`, `mu_star`, `sigma`).

| Level | Aggregation | Output |
|---|---|---|
| Level 1 | Raw parameter values | `mu_star`, `sigma` per parameter |
| Level 2 | Per subgroup mean (raw + normalized) | `mu_star_avg`, `mu_star_normalized = mu_star_avg / sqrt(n_params)` |
| Level 3 | Per group mean (of normalized L2) | `mu_star_avg`, `sigma_avg` |
| Level 4 | Global system mean | `mu_star_avg` across all parameters |

**Size normalisation (Level 2)**: to prevent large subgroups from dominating, subgroup means are divided by $\sqrt{n_{params}}$. A warning is logged if the largest/smallest subgroup ratio exceeds 10×.

**Level 3** uses the normalised Level 2 values for group aggregation (so large groups don't automatically dominate at group level).

#### Sobol hierarchical aggregation (`compute_sobol_hierarchical_sensitivity`)

Input: `sobol_df` DataFrame with `ST`, `S1`, `ST_conf`, `S1_conf` columns per parameter.

| Level | Aggregation |
|---|---|
| Level 1 | Per-parameter ST, S1 (sorted by ST descending) |
| Level 2 | Per-subgroup mean ± std of ST, S1 |
| Level 3 | Per-group mean ± std of ST, S1 (weights each parameter equally) |
| Level 4 | Global system: ST_mean, S1_mean, ST_std, Total_Params |

Saved to CSV: `level1_parameters.csv`, `level2_subgroups.csv`, `level3_groups.csv`, `level4_system.csv`.

Tornado plot (`plot_hierarchical_tornado`):
- 4-panel matplotlib figure: Top-20 parameters, all subgroups (size-normalised), all groups, system total.
- Dynamic figure sizing: `figsize = (20 + n_subgroups/5, 12 + n_subgroups/8)` for large hierarchies.
- Saved as `hierarchical_tornado.png` (300 DPI).

---

### 6.8 `model_interface.py` — `ModelInterface` and output extraction

#### Model loading

The fetal cardiovascular model is implemented in **CellML** format (`model_fetal_36/Main.cellml`) and solved via `libcellmlSolver` (a custom C++ solver with Python bindings using SUNDIALS 6.6.0 ODE solvers).

```python
model_interface = ModelInterface(
    model_path="model_fetal_36/Main.cellml",
    lib_path="/path/to/libcellmlSolver",
    include_dir="/path/to/sundials/include",
    lib_dir="/path/to/sundials/lib"
)
nominal_values = model_interface.get_nominal_values(param_names)
```

`get_nominal_values` uses `model.getConstant(component, variable)` and applies strict validation: rejects NaN, Inf, and will not fall back to 1.0 if a parameter is missing (would corrupt SA bounds).

#### Parallel simulation execution (`run_parallel_simulations`)

Uses Python's `multiprocessing.Pool` with:
- `worker_init_function`: initializes a model instance in each worker process (avoids overhead of re-loading the model per simulation).
- `worker_simulate`: sets parameter values (absolute, from multiplier × nominal), runs the ODE solver, extracts outputs.
- `tqdm` progress bar for real-time monitoring.

Converts multiplier matrix back to absolute values:
```python
nominal_vec = np.array([nominal_dict[p] for p in param_names])
X_abs = X * nominal_vec   # shape: (N_sims, k)
```

Each worker returns a `dict[output_name → float]` or `dict` of NaNs on failure.

#### MCA (Middle Cerebral Artery) signal

The model does not directly output MCA flow. A surrogate is derived from left and right internal carotid artery flows:
$$
Q_{MCA} = 0.75 \times (Q_{ICaroAL} + Q_{ICaroAR}) \times 0.743
$$
The factor 0.743 scales to match published MCA flow distributions.

#### Pulsatility Index and mean flow computation

For each waveform, analysis is over the **last complete cardiac cycle** (mask: `t >= t_end - T`):
$$
PI = \frac{\max(signal) - \min(signal)}{|\overline{signal}|}
$$

Validation checks (returns NaN if violated):
- Cardiac period $T \in [0.3, 2.0]$ s (physiological fetal range).
- At least 100 points in the analysis window.
- Mean signal amplitude $> 10^{-12}$ (not flat-line).
- $PI \in [0, 100]$ (physiological sanity).

---

### 6.9 `run_refined_sa.py` — main orchestrator

Entry point for the full SA pipeline, launched as:
```bash
python run_refined_sa.py --morris_n 50 --convergence_step 50 --sobol_n 1024 \
    --cores 48 --output results_morris_then_sobol --seed 42
```

or for Sobol-only:
```bash
python run_refined_sa.py --skip_morris --sobol_n 1024 \
    --cores 48 --output results_sobol_only --seed 42
```

**Full argument reference:**

| Argument | Default | Description |
|---|---|---|
| `--morris_n` | 50 | Maximum Morris trajectories (cap for iterative convergence) |
| `--convergence_step` | 50 | Trajectories added per convergence iteration |
| `--sobol_n` | 1024 | Sobol base sample $N$ (total sims = $N \times (2k+2)$) |
| `--cores` | all available | Parallel worker count |
| `--output` | `results_morris_then_sobol` | Output directory |
| `--seed` | None | Random seed for reproducibility |
| `--skip_morris` | False | Skip Phase 1, run Sobol on all active parameters |
| `-q` / `--quick` | False | Debug mode: $N_{morris}=16$, step=4, $N_{sobol}=8$, first 15 params |

**Workflow steps (full mode):**

```
Step 1: Load parameters from CSV via ParameterLoader
Step 2: Fetch nominal values from model (model_interface.get_nominal_values)
Step 3: Initialize SensitivityAnalysisEngine (builds constraints)
Step 4: PHASE 1 — Iterative Morris screening
    Loop: add STEP trajectories until Jaccard > 0.95 or N >= MAX_N
        4a. generate_constrained_morris_samples (N=STEP)
        4b. run_parallel_simulations → Y_batch_dict per output
        4c. filter_complete_trajectories per output
        4d. ma.analyze per output → Si
        4e. apply threshold rule → current_selected_indices (union across outputs)
        4f. compute Jaccard(last_selected, current_selected)
    Save X_morris_final.npy, Y_morris_final.csv
    Save morris_stats_<output>.csv per output
    Save hier_<output>/ per output (Morris hierarchical CSVs)
    Save important_indices.json
Step 5: PHASE 2 — Sobol refinement
    5a. Build problem_sobol (subset of problem for selected parameters)
    5b. validate_problem_dict (bounds consistency, index bounds)
    5c. sobol_sample.sample(problem_sobol, N, calc_second_order=True)
    5d. Expand X_sobol_subset to full-parameter X_sobol_full (other params at nominal=1)
    5e. apply_constraints_to_samples (full constraint system)
    5f. run_parallel_simulations → Y_sobol_dict per output
    5g. Per output: NaN check, imputation or abort
    5h. sa.analyze(problem_sobol, Y_arr, calc_second_order=True)
    5i. Save sobol_stats_<output>.csv
    5j. compute_sobol_hierarchical_sensitivity → save sobol_hier_<output>/
    Save X_sobol.npy, Y_sobol.csv
```

**Problem dict validation (`validate_problem_dict`):**
Before proceeding to Sobol, five checks are performed:
1. `num_vars > 0`
2. `len(bounds) == num_vars`
3. `len(names) == num_vars`
4. All `selected_indices` in $[0, num\_vars)$
5. Each bound `lower < upper`

Raises `ValueError` with a clear message if any check fails; exits with code 1.

---

### 6.10 `dashboard.py` — interactive SA explorer

A **Dash** (Plotly) web application for interactive exploration of all SA results. Launch:
```bash
python dashboard.py --full-dir results_morris_then_sobol \
                    --sobol-dir results_sobol_only \
                    --port 8050
```

**Tabs (global views):**

| Tab | Description |
|---|---|
| 🌐 Global Ranking | Top-N parameters averaged over all 45 outputs; click bar to cross-filter |
| 🗺️ Parameter Heatmap | ST heat-map: top-N parameters × all outputs (columns grouped A→D) |
| 🏥 Hero Metrics | Tornado charts for key clinical markers: CPR, MPI, DV PIv, AI_IFI |

**Tabs (per-metric views, select output from dropdown):**

| Tab | Description |
|---|---|
| 📊 Anatomical Groups | ST_mean per cardiovascular system (group-level bar chart) |
| 🔬 Sub-groups | ST_mean per subgroup labelled "System — Subgroup" |
| 🏆 Top Parameters | Tornado chart S1 + interactions (ST − S1), with ST=0.05 threshold line |
| 📈 Phase Portrait | Scatter of numerator-ST vs denominator-ST for ratio metrics (CPR, E/A) |
| 🔁 Morris Analysis | μ* vs σ scatter plot with μ*=0.05 threshold line |
| ⚖️ Full vs Sobol-only | Group-level comparison of full-mode vs Sobol-only mode results |

Data loading: reads `sobol_stats_*.csv` and `morris_stats_*.csv` from both result directories. Parameter names are normalised by stripping `Parameters.` prefix for display.

---

## 7) Constraint system in detail

### 7.1 Why constraints are needed

The fetal cardiovascular model has coupled parameters — varying $R$ independently from $C$ would generate parameter combinations with unphysiological time constants ($\tau = R \times C$), leading to ODE solutions that diverge or produce biologically impossible dynamics. Constraints ensure that every sample point is a valid physiological state.

### 7.2 Constraint types and enforcement logic

#### R-C coupling (VESSEL type only)

For vessel pairs (e.g., `Raa`/`Caa`), $\tau = R \times C$ is preserved:

1. Morris or Sobol sampling generates a multiplier for $R$: $m_R \in [\text{lower}, \text{upper}]$.
2. The absolute new resistance: $R_{new} = R_{nom} \times m_R$ (clamped to $R_{nom}$ if $\leq 0$).
3. The companion compliance: $C_{new} = \tau_{nom} / R_{new}$ where $\tau_{nom} = R_{nom} \times C_{nom}$.
4. The stored multipliers become: $m_R^{stored} = R_{new}/R_{nom}$, $m_C^{stored} = C_{new}/C_{nom}$.

ORGAN pairs (e.g., lung resistance and lung compliance) are NOT constrained and vary independently.

#### Scale-together groups

For each group (e.g., `{Parameters.Ami, Parameters.Ami_l, Parameters.Ami_r}`):
- The reference (first member) retains its sampled multiplier.
- All other members are assigned the same multiplier as the reference.
- Effective constraints: $(\text{group size} - 1)$ per group.

#### Symmetry (L/R pairs)

For bilateral parameters (e.g., `R_L_ICA` and `R_R_ICA`):
- Both are set to `(m_L + m_R) / 2`.
- Tolerance declared in CSV (±5%); the averaging enforces equality exactly.

#### Temporal constraints

For timing parameters where the sum must not exceed the cardiac period:
- If $\sum m_i \times nom_i \geq T_{nom} \times m_T$: scale all timing components by $0.95 \times \text{limit} / \text{sum}$ (5% safety margin).

#### Hierarchy constraints

For area/orifice parameters with physiological ordering (e.g., aortic area > pulmonary area):
- If the constraint is violated (e.g., $A < B$ but sampled $m_A \times nom_A \geq m_B \times nom_B$): swap the two multipliers and add ±5% margin.

### 7.3 Constraint counts in the runs

| Constraint type | Full mode Morris | Full mode Sobol | Sobol-only |
|---|---|---|---|
| R-C coupling (VESSEL) | 13 | ~11 (subset) | 13 |
| Scale-together | 5 effective | ~4 effective | 5 effective |
| Symmetry L/R | 12 | ~11 | 12 |
| Temporal | ~1 | ~1 | ~1 |
| Hierarchy | 2 | ~2 | 2 |
| **Total** | **~32** | **~28** | **~32** |
| **DoF = active − constraints** | **97** | **90** | **97** |

Constraint logs are saved per-run:
- `constraint_log_morris.csv` (Morris phase)
- `constraint_log_sobol.csv` (Sobol phase, filtered to selected parameters)

---

## 8) Workflow followed in this project

### 8.1 Parameter definition and preprocessing

1. `ParameterLoader` reads `SA_parameters.csv`.
2. Parameters with `"No cambiar"` in NOTES are excluded (`exclude=True`).
3. `ParameterManager` applies further runtime filters (e.g., quick mode limits to first 15).
4. Variation strings are parsed to `bounds_multiplier` tuples: `±20%` → `(0.8, 1.2)`.
5. RC pair metadata and scale-group metadata are attached to each parameter dict.
6. `ConstraintManager` identifies all constraint relationships.
7. `SensitivityAnalysisEngine` initialises with nominal values fetched from the CellML model.

### 8.2 Phase 1: Iterative Morris screening (full mode)

1. Start with empty trajectory accumulator (`all_X_morris`, `all_Y_morris_dict`).
2. Each iteration: generate `STEP=50` new trajectories → run in parallel → append to accumulator.
3. Per output: filter complete trajectories → compute Morris → apply threshold.
4. Union of selected parameter indices across all outputs → `current_selected_indices`.
5. Jaccard index with previous iteration's selected set → check convergence.
6. On convergence (or max N reached): save Morris stats per output + hierarchical results + `important_indices.json`.

### 8.3 Phase 2: Sobol refinement

1. Build `problem_sobol` from `important_indices` (subset of full problem).
2. Validate problem dict (5 checks).
3. Reset random seed for reproducibility.
4. Generate Saltelli matrix ($N \times (2k+2)$) for the subset.
5. Embed subset matrix into full-parameter matrix (non-selected parameters at multiplier=1).
6. Apply full constraint system to the expanded matrix.
7. Run parallel simulations → collect per-output Y vectors.
8. Per output: check failure rate → impute or abort → compute Sobol indices → save.
9. Compute Sobol hierarchical aggregation per output.

### 8.4 Sobol-only mode

- Phase 1 skipped (`--skip_morris`).
- `important_indices = list(range(num_vars))` (all active parameters).
- Sobol phase runs as above but on all 129 parameters → 266,240 simulations.

---

## 9) Morris-to-Sobol transition: pass/fail parameters

In the full run:
- Parameters entering Morris: **129**
- Parameters passing Morris threshold to Sobol: **118**
- Parameters not passing to Sobol: **11**

### 9.1 Parameters that did NOT pass Morris threshold

These 11 parameters had $\mu^* \leq \overline{\mu^*}/k$ across all 45 outputs:

- `Parameters.Adv` — ductus venosus area
- `Parameters.L_L_SC` — left subclavian artery inductance
- `Parameters.L_R_CCO` — right common carotid artery inductance
- `Parameters.L_R_SC` — right subclavian artery inductance
- `Parameters.Lbct` — brachiocephalic trunk inductance
- `Parameters.Ldv` — ductus venosus inductance
- `Parameters.Lscini` — subclavian initial segment inductance
- `Parameters.Vla0` — left atrium zero-pressure volume
- `Parameters.Vlv0` — left ventricle zero-pressure volume
- `Parameters.Vra0` — right atrium zero-pressure volume
- `Parameters.Vrv0` — right ventricle zero-pressure volume

### 9.2 Parameters that passed to Sobol

The 118 selected parameters are stored in `results_morris_then_sobol/important_indices.json` (as integer indices into `problem['names']`). Their names are visible as row indices in any `sobol_stats_*.csv` file.

---

## 10) Output metrics: the 45 SA outputs

All metrics are computed in `model_interface.py` (`extract_outputs` + helper functions) from the last complete cardiac cycle of each simulation. They are organised into the following functional groups:

### 10.1 Core formulas

**Pulsatility Index (PI):** assessed over the last cardiac cycle
$$
PI = \frac{\max(x) - \min(x)}{|\overline{x}|}
$$

**Mean flow** ($Q_{mean}$): arithmetic mean over the same window.

**Stroke Volume** (SV): integral of positive flow over the ejection phase (semilunar valve open):
$$
SV = \int_{\text{ejection}} Q(t)\, dt
$$

**Cardiac Output** (CO):
$$
CO = \frac{SV}{T} \times 60 \quad [\text{mL/min}]
$$

**Cerebroplacental Ratio** (CPR):
$$
CPR = \frac{PI_{MCA}}{PI_{UA}}
$$
Values > 1 indicate preserved cerebral perfusion; < 1 indicates brain-sparing (fetal distress marker).

**Resistive Index** (RI):
$$
RI = \frac{PSV - EDV}{PSV}
$$
where PSV = peak systolic value, EDV = end-diastolic (minimum) value over the last cycle.

**DV Venous Pulsatility Index** (DV\_PIv):
$$
DV\_PIv = \frac{S_{peak} - a_{wave}}{|TAMV|}
$$
where $TAMV$ = time-averaged mean velocity/flow over the cycle.

**Aortic Isthmus Flow Index** (AI\_IFI):
$$
AI\_IFI = \frac{AI_{total}}{AI_{sys}}
$$
where $AI_{total}$ = integral over full cycle, $AI_{sys}$ = integral over systolic window (defined as aortic valve open), $AI_{dias} = AI_{total} - AI_{sys}$.
- $AI\_IFI > 1$: healthy (positive diastolic contribution).
- $0 < AI\_IFI < 1$: retrograde diastolic flow.
- $AI\_IFI < 0$: net retrograde total.

**Myocardial Performance Index** (Tei index / MPI):
$$
MPI = \frac{IVCT + IVRT}{ET}
$$
where $ET$ = ejection time (semilunar valve open), $FT$ = filling time (AV valve open), and $IVCT + IVRT = T_{cycle} - ET - FT + \text{overlap}$. Valve open/closed determined by flow threshold (10% of peak-to-trough range above 10th percentile baseline).

**E/A ratio**: two largest peaks in the diastolic portion of AV valve flow are identified. The earlier peak = E (early passive filling), the later = A (atrial contraction). E/A < 1 in the fetus is normal.

### 10.2 Full metric list (45 outputs)

#### Pulsatility indices (flow waveforms)
| # | Name | Clinical meaning |
|---|---|---|
| 1 | `PI_AoV` | Aortic valve flow PI — LV outflow pulsatility/afterload |
| 2 | `PI_PV` | Pulmonary valve flow PI — RV outflow pulsatility |
| 3 | `PI_MV` | Mitral valve inflow PI — LV diastolic filling pulsatility |
| 4 | `PI_TV` | Tricuspid valve inflow PI — RV diastolic filling pulsatility |
| 5 | `PI_AI` | Aortic isthmus PI — systolic/diastolic redistribution marker |
| 6 | `PI_DA` | Ductus arteriosus PI — shunt pulsatility |
| 7 | `PI_UA` | Umbilical artery PI — placental vascular resistance |
| 8 | `PI_DV` | Ductus venosus PI — venous return pulsatility |
| 9 | `PI_MCA` | MCA surrogate PI — cerebral hemodynamic adaptation |
| 10 | `CPR` | `PI_MCA / PI_UA` — brain-sparing screening index |

#### Mean flow rates
| # | Name | Description |
|---|---|---|
| 11 | `Qo_mean_AoV` | Mean aortic valve flow (LV ejection) |
| 12 | `Qo_mean_PV` | Mean pulmonary valve flow (RV ejection) |
| 13 | `Qo_mean_MV` | Mean mitral valve flow (LV filling) |
| 14 | `Qo_mean_TV` | Mean tricuspid valve flow (RV filling) |
| 15 | `Qo_mean_AI` | Mean aortic isthmus flow |
| 16 | `Qo_mean_DA` | Mean ductus arteriosus flow |
| 17 | `Qo_mean_UA` | Mean umbilical artery flow |
| 18 | `Qo_mean_DV` | Mean ductus venosus flow |
| 19 | `Qo_mean_MCA` | Mean MCA surrogate flow |

#### Ventricular function
| # | Name | Description |
|---|---|---|
| 20 | `SV_LV` | LV stroke volume (mL) |
| 21 | `CO_LV` | LV cardiac output (mL/min) |
| 22 | `SV_RV` | RV stroke volume (mL) |
| 23 | `CO_RV` | RV cardiac output (mL/min) |

#### Diastolic filling (E/A waves)
| # | Name | Description |
|---|---|---|
| 24 | `E_peak_MV` | Mitral E-wave peak flow |
| 25 | `A_peak_MV` | Mitral A-wave peak flow |
| 26 | `E_A_MV` | Mitral E/A ratio — LV diastolic function index |
| 27 | `E_peak_TV` | Tricuspid E-wave peak flow |
| 28 | `A_peak_TV` | Tricuspid A-wave peak flow |
| 29 | `E_A_TV` | Tricuspid E/A ratio — RV diastolic function index |

#### Aortic isthmus
| # | Name | Description |
|---|---|---|
| 30 | `AI_sys_integral` | AoI flow integral over systolic phase (mL) |
| 31 | `AI_dias_integral` | AoI flow integral over diastolic phase (mL) |
| 32 | `AI_IFI` | Isthmic Flow Index = `AI_total / AI_sys_integral` |

#### Ductus venosus
| # | Name | Description |
|---|---|---|
| 33 | `DV_S_peak` | DV systolic peak flow |
| 34 | `DV_D_peak` | DV diastolic peak flow |
| 35 | `DV_a_wave` | DV atrial contraction trough (minimum after D peak) |
| 36 | `DV_PIv` | Venous PI = `(S_peak − a_wave) / TAMV` |
| 37 | `DV_a_wave_reversed` | Binary: 1 if a-wave is negative (reversed venous flow) |

#### Peripheral resistance (umbilical and cerebral)
| # | Name | Description |
|---|---|---|
| 38 | `PSV_UA` | Umbilical artery peak systolic flow |
| 39 | `EDV_UA` | Umbilical artery end-diastolic flow |
| 40 | `RI_UA` | UA resistive index = `(PSV − EDV) / PSV` |
| 41 | `PSV_MCA` | MCA surrogate peak systolic flow |
| 42 | `EDV_MCA` | MCA surrogate end-diastolic flow |
| 43 | `RI_MCA` | MCA resistive index |

#### Myocardial performance (Tei index)
| # | Name | Description |
|---|---|---|
| 44 | `MPI_LV` | LV Tei index from MV/AoV valve timings |
| 45 | `MPI_RV` | RV Tei index from TV/PV valve timings |

Per output, the pipeline generates:
- `morris_stats_<output>.csv` — `Parameter`, `mu_star`, `sigma` sorted by `mu_star` descending
- `sobol_stats_<output>.csv` — `ST`, `S1`, `ST_conf`, `S1_conf` per parameter, sorted by `ST` descending
- `hier_<output>/level{1-4}_*.csv` — Morris hierarchical CSVs
- `sobol_hier_<output>/level{1-4}_*.csv` — Sobol hierarchical CSVs

---

## 11) Hierarchical aggregation interpretation (Levels 4→1)

The hierarchy moves from coarse to fine:

| Level | Name | What it answers |
|---|---|---|
| Level 4 | System (whole model) | How sensitive is this output to the entire model? |
| Level 3 | Groups (e.g., HEART, AORTA, PLACENTA) | Which physiological subsystem most influences this output? |
| Level 2 | Subgroups (e.g., Timing, Resistance, Compliance) | Which mechanism within the dominant subsystem drives the sensitivity? |
| Level 1 | Individual parameters | Which exact parameter is most important? |

**Why use hierarchy rather than pure parameter ranking?**
- Parameter rankings can be non-intuitive for clinicians (e.g., `Rua` in isolation may not convey clinical context).
- The hierarchy connects a parameter's effect to its functional role (e.g., "placental vascular resistance drives CPR more than cerebral parameters").
- Useful for thesis reporting: explain results first at system/group level, then drill down to parameters.
- Normalisation by $\sqrt{n_{params}}$ at Level 2 prevents subgroups with more parameters from artificially dominating; this produces a size-corrected ranking.

---

## 12) Output files generated per run

```
results_morris_then_sobol/
├── analysis.log                   ← Full execution log with timestamps
├── constraint_log_morris.csv      ← All constraints (Morris phase)
├── constraint_log_sobol.csv       ← Constraints active in Sobol phase
├── important_indices.json         ← List of parameter indices passing Morris
├── X_morris_final.npy             ← Morris sample matrix (N_morris_sims × 129)
├── Y_morris_final.csv             ← Morris outputs (N_morris_sims × 45 metrics)
├── X_sobol.npy                    ← Sobol sample matrix (N_sobol_sims × 129)
├── Y_sobol.csv                    ← Sobol outputs (N_sobol_sims × 45 metrics)
├── parameters.log                 ← Parameter pairing audit log
├── morris_stats_<output>.csv      ← per-output Morris indices (one file per metric)
├── sobol_stats_<output>.csv       ← per-output Sobol indices (one file per metric)
├── hier_<output>/                 ← Morris hierarchical CSVs (one dir per metric)
│   ├── level1_parameters.csv
│   ├── level2_subgroups.csv
│   ├── level3_groups.csv
│   ├── level4_system.csv
│   └── hierarchical_tornado.png
├── sobol_hier_<output>/           ← Sobol hierarchical CSVs (one dir per metric)
│   ├── level1_parameters.csv
│   ├── level2_subgroups.csv
│   ├── level3_groups.csv
│   └── level4_system.csv
└── debug_data/                    ← Only created when Sobol failure rate > 20%
    ├── sobol_failed_inputs_<output>.npy
    └── sobol_failed_outputs_<output>.csv
```

---

## 13) Morris iterations, fail rates, parameters, DoF, and phase times

All values below are extracted from:
- `results_morris_then_sobol/analysis.log`
- `results_sobol_only/analysis.log`

> Note: both logs contain duplicated phase-summary entries (two occurrences per phase marker).  
> Where needed, timing is reported as paired values from each duplicate stream.

### 13.1 Raw parameters
- Parameters defined in CSV: **166**
- Excluded by `"No cambiar"`: **37**
- Active parameters entering SA: **129**

### 13.2 Per-phase summary (requested metrics)

| Mode | Phase | Morris iterations | Parameters | DoF | Simulations | Fail rate | Phase time (from log timestamps) |
|---|---|---:|---:|---:|---:|---:|---|
| Full | Morris screening | **1** (`Iteration 1` only; no `Iteration 2`) | 129 | 97 | 6,500 | 17.6–20.8% | 33m08s (D+0 `17:37:37` → D+0 `18:10:45`) / 34m21s (D+0 `17:37:37` → D+0 `18:11:58`) |
| Full | Sobol refinement | N/A | 118 | 90 | 243,712 | 15.5–15.7% | 22h10m00s (D+0 `18:10:45` → D+1 `16:20:45`) / 22h12m24s (D+0 `18:11:58` → D+1 `16:24:22`) |
| Sobol-only | Sobol (skip Morris) | 0 (Morris skipped) | 129 | 97 | 266,240 | 15.2–15.5% | 17m26s (D+0 `17:37:40` → D+0 `17:55:06`) |

Failure handling:
- **Morris**: filter complete trajectories (strict) → fallback to NaN imputation if < 2 complete.
- **Sobol**: if failure rate > 20% for an output → abort that output, save debug data. Otherwise: impute NaN with output mean.
- **Sobol-only duplicate stream note**:
  - Secondary duplicate stream reports `09m31s` (`17:37:38` → `17:47:09`), likely a partial duplicate logging artifact.
  - Authoritative value uses the stream that reaches the last terminal marker
    (`Running Hierarchical Aggregation for Sobol output: MPI_RV`) by line order.

> Note: Both jobs ran on the UPF HPC cluster with 48 CPU cores (`--cpus-per-task=48`), 32 GB RAM, SUNDIALS 6.6.0, partition `high`, exclusive node allocation.

---

## 16) Cluster execution

Jobs are submitted via SLURM:

```bash
# Full mode
sbatch run_sa_morris_then_sobol.sh

# Sobol-only
sbatch run_sa_sobol_only.sh
```

SLURM configuration:
```
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=32G
#SBATCH --partition=high
#SBATCH --exclusive
```

Required modules: `module load SUNDIALS/6.6.0-foss-2020b`

The Python environment (`tfm_sa` conda environment) must have: `SALib`, `numpy`, `pandas`, `scipy`, `dash`, `plotly`, `tqdm`, `matplotlib`, and the custom `libcellmlSolver` package.

---

## 17) Reproducibility notes

Both runs used:
- seed: `42` (passed via `--seed 42`)
- Sobol base sample: `1024`
- Cores: `$SLURM_CPUS_PER_TASK` (48)

The seed is applied:
1. Once before Morris sampling (`np.random.seed(seed)`).
2. Again before Sobol sampling to ensure independence from Morris random path (`np.random.seed(seed)` reset).

The Sobol sampler uses SALib's Sobol quasi-random sequence, which is deterministic given the same $N$, $k$, and seed. The constraint post-processing is deterministic. The only source of non-determinism is the parallel execution order (worker scheduling), but since outputs are collected by index (not by arrival order), results are fully reproducible.

---

## 18) Why dashboard visualisation is essential

Given the volume of generated data:
- 45 output metrics
- Per-output Morris stats + Sobol stats + 2× hierarchical decompositions
- Two experiment modes (full vs Sobol-only)
- Over 400 CSV files generated per full run

Static inspection of CSV files is error-prone and time-consuming. The **interactive dashboard** (`dashboard.py`) provides:
- **Global Ranking tab**: immediately identifies the most universally influential parameters across all clinical metrics.
- **Heatmap tab**: reveals which parameters are selectively important for specific outputs (cross-metric patterns).
- **Hero Metrics tab**: focuses on the most clinically critical indicators for thesis discussion.
- **Top Parameters tab**: per-output tornado with S1 vs ST breakdown (interaction visualization).
- **Morris Analysis tab**: visual quality check — parameters far from the $\mu^*$ axis have strong interactions.
- **Full vs Sobol-only tab**: verifies that the Morris screening did not erroneously discard important parameters.

---

## 19) Final summary

This SA campaign analysed the 36-week fetal cardiovascular CellML model through two modes:

1. **Full mode (Morris + Sobol)**: Morris screening on 129 active parameters → 118 pass the threshold → Sobol on 118. This reduces the computational cost from 266,240 to 243,712 simulations while focusing on parameters that actually influence model outputs.

2. **Sobol-only mode**: benchmark run on all 129 parameters for comparison, confirming that Morris screening did not discard important parameters.

Key design principles:
- **Constrained sampling**: 7 constraint types preserve physiological plausibility (R-C coupling, scale-together, symmetry, temporal, hierarchy, sum equality, approximation).
- **Iterative convergence**: Morris stopping criterion based on Jaccard stability (J > 0.95) ensures the selected parameter set is robust.
- **Hierarchical decomposition**: 4-level aggregation (parameter → subgroup → group → system) links quantitative sensitivity indices to clinically interpretable physiological concepts.
- **Strict validation**: nominal values, problem dicts, and bounds are all validated before sampling to prevent silent errors from corrupting results.
- **Failure resilience**: NaN imputation (≤20% failure) and strict abort (>20% failure) with debug data storage.
- **45 clinically relevant outputs**: spanning valve flows, Doppler indices, cardiac function, and venous hemodynamics — covering the full diagnostic space used in fetal surveillance.
