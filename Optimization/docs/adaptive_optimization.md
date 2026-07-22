> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Adaptive Multi-Stage Optimization (Option 2B)

This document describes the **inter-stage adaptive constraint scaling** pipeline added alongside the existing single-stage optimizer in [`optimise.py`](optimise.py). It implements a sequential penalty / augmented-Lagrangian-style workflow: each stage runs CMA-ES on a **fixed** loss landscape, physiological violations are assessed **between** stages, penalty weights are escalated selectively, and the next stage warm-starts from the previous best solution.

The single-stage production path ([`scripts/hpc/run_optimisation.sh`](scripts/hpc/run_optimisation.sh)) is unchanged. Use the adaptive path when you want the optimizer to explore freely at low penalty weights early, then systematically force the solution back into a physiological domain.

---

## Why inter-stage adaptation (not mid-run)

Changing $\lambda$ penalty weights **inside** an active CMA-ES run alters the objective landscape while the solver is still updating its covariance matrix and step-size control ($\sigma$). That behaves like random landscape shifting and can break convergence.

The adaptive pipeline avoids this by:

1. Running a full optimization stage with **static** $\lambda$ values.
2. Reading simulated state metrics from the stage output.
3. Escalating only the $\lambda$ values tied to **violated** constraints.
4. Restarting CMA-ES with the previous stage’s best normalized parameters as $x_0$.

Each stage therefore sees a stable loss function, which preserves the mathematical assumptions of CMA-ES.

---

## Components

| File | Role |
|------|------|
| [`run_adaptive_stages.py`](run_adaptive_stages.py) | Main orchestrator: stage loop, manifest, analysis hook |
| [`adaptive_stage_utils.py`](adaptive_stage_utils.py) | Violation assessment, lambda escalation, snapshot validation |
| [`run_stage_wrapper.py`](run_stage_wrapper.py) | Single-stage subprocess entry (memory isolation) |
| [`scripts/hpc/run_adaptive_optimisation.sh`](scripts/hpc/run_adaptive_optimisation.sh) | SLURM wrapper for cluster jobs (mirrors `scripts/hpc/run_optimisation.sh`) |
| [`scripts/hpc/run_batch_adaptive_optimisation.sh`](scripts/hpc/run_batch_adaptive_optimisation.sh) | Batch `sbatch` launcher (mirrors `scripts/hpc/run_batch_optimisation.sh`) |
| [`optimise.py`](optimise.py) | Core engine; supports `--warm-start-json` and `warm_start_json=` API |

Regularization lambdas (`lambda_reg`, `lambda_sarc`, `lambda_brain`, `lambda_ga`) are **not** auto-escalated—they stabilize the search rather than enforce hard physiology.

---

## High-level flow

```mermaid
flowchart TD
    start[Configure patient once] --> stage1[Stage 1: nominal x0, initial lambdas]
    stage1 --> runOpt[run_optimization per stage]
    runOpt --> snap[Write generation_states/best.json]
    snap --> validate[validate_best_snapshot]
    validate --> assess[assess_stage_violations]
    assess --> ok{All constraints OK?}
    ok -->|yes| final[Write final_stage.json + manifest]
    ok -->|no| limit{Stage limit reached?}
    limit -->|yes| warn[Exit with violations logged]
    limit -->|no| escalate[Escalate violated lambdas only]
    escalate --> warm[Warm-start from best.json]
    warm --> sigma[Update sigma0 per decay mode]
    sigma --> stageN[Stage N+1]
    stageN --> runOpt
    final --> analyze[analyze.py on final stage dir]
```

---

## Per-stage execution

### Stage 1

- **Initial guess:** nominal normalized parameters (same as standard `optimise.py`).
- **Penalty weights:** CLI / environment defaults (e.g. `lambda_ventricular_pressure=5.0`).
- **CMA-ES:** `sigma0` from `--sigma0` (default `0.3`).

### Stages 2+

- **Initial guess:** `parameters.normalized` from the prior stage’s `generation_states/best.json`, passed via `--warm-start-json`.
- **Penalty weights:** only escalated $\lambda$ values for constraints that failed assessment.
- **CMA-ES:** `sigma0` updated according to `--sigma-decay-mode` (see below).

### Subprocess vs in-process

| Mode | Flag | When to use |
|------|------|-------------|
| **Subprocess** (default) | *(none)* | Cluster / production. Each stage is a fresh Python process via `run_stage_wrapper.py`, avoiding memory accumulation from repeated CellML/SUNDIALS runs. |
| **In-process** | `--inprocess-stages` | Local debugging; faster startup, but risk of memory growth across stages. |

On the cluster, [`scripts/hpc/run_adaptive_optimisation.sh`](scripts/hpc/run_adaptive_optimisation.sh) sets `SUBPROCESS_STAGES=1` by default.

---

## Warm-start

Warm-start is implemented **natively** in `optimise.py`:

```python
run_optimization(..., warm_start_json="/path/to/stage_01/generation_states/best.json")
```

CLI equivalent:

```bash
python optimise.py --patient-id 924 --output ./stage_02 --warm-start-json ./stage_01/generation_states/best.json
```

The loader (`load_warm_start_from_json` in `adaptive_stage_utils.py`):

1. Reads `generation_states/best.json`.
2. Validates structure and numeric content (see [Snapshot validation](#snapshot-validation)).
3. Builds the CMA vector in `parameters.optimized_names` order (matches deterministic `DEFAULT_OPT_PARAM_NAMES` in `optimise.py`).

---

## Violation assessment

After each stage, the orchestrator reads `best_candidate_record` from `generation_states/best.json` and checks enabled constraints. Only **escalatable** constraints trigger $\lambda$ increases.

### Ventricular pressure

- **Gate:** `max(LV peak, RV peak) > peak_target + peak_tolerance`
- **Defaults:** target `35.0` mmHg, tolerance `5.0` mmHg → gate at **40 mmHg**
- **Fields:** `lv_p_max_mmHg`, `rv_p_max_mmHg`, `ventricular_peak_target_mmHg`
- **Escalates:** `lambda_ventricular_pressure`

### Combined cardiac output (CCO)

- **Gate:** relative error `|cco_sim - cco_target| / cco_target > 5%` (configurable)
- **Fallback:** if metrics missing, `cco_penalty > eps`
- **Escalates:** `lambda_cco`

### Coronary flow fraction

- **Gate:** `|coronary_fraction_sim - coronary_target| > 0.01` (absolute)
- **Escalates:** `lambda_cor`

### RV/LV dominance

- **Gate:** relative error vs `dominance_target` > `10%`
- **Escalates:** `lambda_dom`

### Atrial pressure ordering

- **Gate:** `pressure_penalty > 0` (mean LA must stay below mean RA)
- **Escalates:** `lambda_pressure`

### Stroke volume (LV / RV)

- **Gate:** per-ventricle relative SV error > `10%`, or `sv_penalty > eps` when metrics unavailable
- **Escalates:** `lambda_sv`

### Violation → lambda mapping

| Violation key | Lambda escalated | Default ceiling |
|---------------|------------------|-----------------|
| `ventricular_pressure` | `lambda_ventricular_pressure` | 500 |
| `cco` | `lambda_cco` | 100 |
| `coronary` | `lambda_cor` | 250 |
| `dominance` | `lambda_dom` | 250 |
| `atrial_pressure_ordering` | `lambda_pressure` | 500 |
| `stroke_volume` | `lambda_sv` | 500 |

If multiple constraints violate in one stage, **each** corresponding $\lambda$ is scaled independently (multi-constraint mode).

---

## Lambda escalation

For each violated constraint:

$$\lambda_{\text{new}} = \min(\lambda_{\text{old}} \times \text{scale\_factor},\ \lambda_{\text{ceiling}})$$

- **Default scale factor:** `5.0` (`--lambda-scale-factor` / `LAMBDA_SCALE_FACTOR`)
- **Ceilings:** per-lambda caps in `DEFAULT_LAMBDA_CEILINGS` (`adaptive_stage_utils.py`)

Example: `lambda_ventricular_pressure` goes `5 → 25 → 125 → 500` (capped) across successive ventricular violations.

---

## Sigma0 between stages

CMA-ES initial step size (`sigma0`) controls exploration vs refinement. When $\lambda$ jumps sharply, the optimum can move; an overly small $\sigma$ may trap the search.

**`--sigma-decay-mode`** (cluster default: `reset-on-escalation`):

| Mode | Behavior |
|------|----------|
| `reset-on-escalation` | If **any** escalatable $\lambda$ increased → `sigma0 = max(sigma0_initial × 0.5, sigma_min)`. Otherwise → `sigma × sigma_decay`. |
| `always` | Always `sigma × sigma_decay` (default factor `0.7`, floor `0.05`). |
| `never` | Keep `sigma0` unchanged between stages. |

Related flags: `--sigma-decay`, `--sigma-min`, env vars `SIGMA_DECAY`, `SIGMA_DECAY_MODE`.

---

## Stage limits and “ping-pong” extension

Fixing one constraint can worsen another. The orchestrator limits total work but allows a small extension when the violation **set** changes.

| Setting | Default | Meaning |
|---------|---------|---------|
| `--max-stages` | `5` | Planned number of stages |
| `--max-stages-hard-cap` | `6` | Absolute maximum |

**Extension rule:** If stage index reaches `max_stages` but the set of violated constraint names **differs** from the previous stage, `max_stages_effective` increases by 1 (up to hard cap). This gives one extra stage when constraints “ping-pong” without allowing unbounded runs.

Early stop: if all assessed constraints pass, the loop exits immediately (no wasted stages).

---

## Snapshot validation

Missing or corrupt `best.json` must not be warm-started. `validate_best_snapshot()` checks:

- Required keys: `best_candidate_record`, `parameters`, `parameters.optimized_names`, `parameters.normalized`
- Finite `objective` and `global_best_objective` (when present)
- All normalized parameters are finite floats
- Optional `expected_n_params` match (28 optimized parameters)

Failures raise `BestSnapshotError`, mark the stage failed in the manifest, and exit with code `1`.

---

## Output layout

```
results/<patient_id>_<timestamp>_adaptive/
├── adaptive_stage_manifest.json   # full audit trail per stage
├── final_stage.json               # pointer to concluding stage (no symlinks)
├── stage_01/
│   ├── generation_states/best.json
│   ├── optimization_results.json
│   ├── optimization_log.csv
│   └── terminal_output.log
├── stage_02/
│   └── ...
└── stage_0N/
```

### `adaptive_stage_manifest.json`

Records per stage:

- `lambdas_in`, `sigma0`, `init_source`
- `metrics`, `violations`, `all_constraints_satisfied`
- `global_best_objective`
- `status` (`running` / `completed` / `failed`)
- Run-level: `max_stages`, `max_stages_effective`, `completed_with_violations`, timestamps

### `final_stage.json`

```json
{
  "final_stage_dir": "stage_02",
  "final_stage_path": "/absolute/path/to/stage_02"
}
```

Post-run **`analyze.py`** runs on the **final stage directory** (same layout as a normal single-stage result).

---

## Usage

### Local

```bash
cd Optimization

python3 run_adaptive_stages.py \
  --patient-id 924 \
  --max-stages 5 \
  --peak-tolerance-mmhg 5.0 \
  --lambda_ventricular_pressure 5.0
```

**Force escalation smoke test** (patient 924, peaks ~37–39 mmHg):

```bash
python3 run_adaptive_stages.py \
  --patient-id 924 \
  --max-stages 2 \
  --peak-tolerance-mmhg 1.0
```

With tolerance `1.0`, the gate is `36 mmHg`, so ventricular pressure should violate and trigger stage 2 with escalated `lambda_ventricular_pressure`.

**Fast local iteration** (no subprocess isolation):

```bash
python3 run_adaptive_stages.py --patient-id 924 --inprocess-stages
```

### Cluster (SLURM)

Submit a single patient (from the `Optimization/` directory, same as `scripts/hpc/run_optimisation.sh`):

```bash
cd Optimization
sbatch scripts/hpc/run_adaptive_optimisation.sh 924
```

Submit all optimizable workbook patients (default when no IDs are passed):

```bash
cd Optimization
./scripts/hpc/run_batch_adaptive_optimisation.sh
# or pass explicit IDs: ./scripts/hpc/run_batch_adaptive_optimisation.sh 952 933 924 814
```

Patient configure time selects active biomarkers and a matching PSS parameter subset (`K` = number of active targets). The validation line `Optimizing with K=… parameters based on active targets: […]` is written to each stage log and `optimization_results.json`; the adaptive manifest records `active_targets`, `k_parameters`, and `optimization_summary_log`.

**Environment overrides:**

```bash
MAX_STAGES=5 \
MAX_STAGES_HARD_CAP=6 \
PEAK_TOLERANCE_MMHG=5.0 \
LAMBDA_VENTRICULAR_PRESSURE=5.0 \
LAMBDA_SCALE_FACTOR=5.0 \
SIGMA_DECAY_MODE=reset-on-escalation \
SUBPROCESS_STAGES=1 \
sbatch scripts/hpc/run_adaptive_optimisation.sh 924
```

### Single-stage warm-start (without orchestrator)

```bash
python3 optimise.py \
  --patient-id 924 \
  --output ./stage_02_manual \
  --warm-start-json ./stage_01/generation_states/best.json \
  --lambda_ventricular_pressure 25.0
```

---

## Orchestrator CLI reference

### Adaptive-only flags

| Flag | Default | Description |
|------|---------|-------------|
| `--max-stages` | `5` | Planned stage count |
| `--max-stages-hard-cap` | `6` | Absolute upper bound |
| `--lambda-scale-factor` | `5.0` | Multiplier on violated lambdas |
| `--peak-target-mmhg` | `35.0` | Ventricular peak target (also forwarded to optimise) |
| `--peak-tolerance-mmhg` | `5.0` | Added to target for ventricular gate |
| `--cco-relative-tol` | `0.05` | CCO relative error threshold |
| `--coronary-absolute-tol` | `0.01` | Coronary fraction absolute error |
| `--dominance-relative-tol` | `0.10` | Dominance ratio relative error |
| `--sv-relative-tol` | `0.10` | Per-ventricle SV relative error |
| `--sigma-decay` | `0.7` | Decay factor when not resetting |
| `--sigma-min` | `0.05` | Floor for sigma0 |
| `--sigma-decay-mode` | `reset-on-escalation` | `always` / `never` / `reset-on-escalation` |
| `--inprocess-stages` | off | Disable subprocess isolation |
| `--skip-analyze` | off | Skip post-run `analyze.py` |
| `--strict-exit` | off | Exit `1` if max stages reached with remaining violations |

All standard `optimise.py` flags (`--t_final`, `--sigma0`, `--lambda_*`, constraint toggles, etc.) are forwarded unchanged to each stage.

---

## Relationship to single-stage optimization

| Aspect | [`scripts/hpc/run_optimisation.sh`](scripts/hpc/run_optimisation.sh) | [`scripts/hpc/run_adaptive_optimisation.sh`](scripts/hpc/run_adaptive_optimisation.sh) |
|--------|-----------------------------------------------|------------------------------------------------------------------|
| Engine | `optimise.py` | Same `optimise.py` per stage |
| Stages | 1 | 1–6 (adaptive) |
| Lambda tuning | Manual / fixed CLI | Automatic inter-stage escalation |
| Warm-start | Nominal only | Prior stage `best.json` |
| Output dir | `results/<id>_<ts>/` | `results/<id>_<ts>_adaptive/stage_XX/` |
| Analysis | On output dir | On final `stage_XX/` |

Both paths share the same constraint definitions documented in [`constraints.md`](constraints.md).

---

## Failure modes and exit codes

| Condition | Behavior | Exit code |
|-----------|----------|-----------|
| Stage optimization raises | Manifest records `failed`, abort | `1` |
| Missing / invalid `best.json` | `BestSnapshotError`, abort | `1` |
| All constraints satisfied | Early stop, success | `0` |
| Max stages with remaining violations | Warning in manifest, `completed_with_violations: true` | `0` (or `1` with `--strict-exit`) |
| `analyze.py` fails | Logged error | subprocess return code |

---

## Design rationale (summary)

1. **Static landscape per stage** — preserves CMA-ES covariance / $\sigma$ logic.
2. **Selective lambda escalation** — do not over-penalize domains that already satisfy constraints.
3. **Native warm-start** — `--warm-start-json` in `optimise.py` replaces fragile monkey-patching.
4. **Structural snapshot validation** — rejects `NaN` / `inf` warm-starts from failed physics.
5. **Subprocess default on cluster** — limits OOM risk from repeated solver allocations.
6. **`final_stage.json` pointer** — avoids symlink issues on parallel filesystems.
7. **Sigma reset on escalation** — maintains mobility when the loss landscape steepens.
8. **Violation-set extension** — one extra stage when constraints ping-pong, capped at hard limit.

---

## Further reading

- Constraint mathematics: [`constraints.md`](constraints.md)
- Standard optimizer usage: [`README.md`](README.md)
- Core engine: [`optimise.py`](optimise.py) (`run_optimization`, `objective_function`)
