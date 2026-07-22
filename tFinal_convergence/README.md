# tFinal Convergence Analysis

## Purpose

This folder contains the analysis workflow used to determine an appropriate
simulation horizon (`tFinal`) for the fetal cardiovascular model
(**model\_fetal\_36**).  The objective is to select a `tFinal` long enough
for transient dynamics to decay, so the model approaches a periodic steady
state.

The analysis is based on a cardiac cycle period of `T = 0.43 s` (model
parameter `Parameters.T`).

---

## Folder contents

| File / Folder | Description |
|---|---|
| `convergence_checker.py` | Computes the cycle-to-cycle convergence metric for a user-supplied list of `tFinal` values and generates a diagnostic figure. |
| `plateau_detector.py` | Reusable module that implements the **plateau-detection algorithm** — determines programmatically whether the convergence metric has stabilised. |
| `auto_convergence_runner.py` | **Main auto-convergence framework.** Runs model\_fetal\_36 adaptively, growing `tFinal` step by step, and stops automatically once a plateau in the convergence metric is detected. |
| `logs/` | Timestamped terminal logs from every script execution. |
| `plots/` | Output directory for all generated figures. |

---

## Convergence metric

The quantitative metric is:

```text
C(tFinal) = || x(tFinal) − x(tFinal − T) ||₂
```

where:

- `x(t)` is the full model state vector (all ODE states, 112 variables),
- `T = 0.43 s` is the cardiac-cycle period,
- `‖·‖₂` is the Euclidean norm.

Lower values indicate stronger cycle-to-cycle periodicity.  
The metric is computed by `ModelSolver.checkConvergence(tCycle)` in
`libcellmlSolver/model.py`.

---

## Plateau-detection algorithm (`plateau_detector.py`)

### Motivation

A simple fixed threshold (`C < ε`) does not always reliably indicate that
the model has reached its periodic attractor, because the metric can oscillate
non-monotonically.  Plateau detection is more robust: it declares convergence
when the metric **stops changing**, regardless of its absolute value.

### Algorithm

A plateau is declared when the **most recent `window_size` valid data points**
simultaneously satisfy **both** of the following criteria:

1. **Window variability (coefficient of variation, CV)**
   ```text
   std(window) / mean(window)  <  rel_change_threshold
   ```
   The values within the window have bounded oscillation amplitude
   relative to their mean.

2. **Normalised slope**
   ```text
   |slope| × x_range / mean  <  slope_threshold
   ```
   The magnitude of the linear-regression slope through the window,
   normalised by the mean and the horizontal span, is below
   `slope_threshold`.

Both conditions must hold simultaneously to prevent a transient
near-horizontal segment from being misidentified as a true plateau.

### Default parameters

| Parameter | Default | Meaning |
|---|---|---|
| `window_size` | 4 | Number of consecutive valid points required |
| `rel_change_threshold` | 0.35 | Max window variability CV (35 %) |
| `slope_threshold` | 0.35 | Max normalised slope (dimensionless ratio) |

### Public API

```python
from plateau_detector import detect_plateau, plateau_summary, find_best_tFinal

# convergence_dict: {tFinal (float): metric_value (float)}
result = detect_plateau(convergence_dict)

# result fields:
#   result.is_plateau         – bool
#   result.plateau_tFinal     – first tFinal in plateau window (or None)
#   result.plateau_mean       – mean metric value in window (or None)
#   result.window_tFinals     – list of tFinals in the analysis window
#   result.window_values      – list of metric values in the window
#   result.rel_change         – std/mean (CV) for the window
#   result.slope_normalized   – normalised slope
#   result.n_valid            – number of finite positive data points

print(plateau_summary(result))          # human-readable diagnostic
recommended = find_best_tFinal(convergence_dict, result)
```

`find_best_tFinal` returns the first `tFinal` in the plateau window when a
plateau is detected, or the `tFinal` with the lowest metric value otherwise.

---

## Auto-convergence framework (`auto_convergence_runner.py`)

### What it does

1. **Initialises** `model_fetal_36` via the `libcellmlSolver` wrapper.
2. **Runs the model** repeatedly, starting at `T_START` and incrementing by
   `T_STEP`, resetting to initial conditions before each simulation.
3. After every simulation, computes `C(tFinal)` using
   `ModelSolver.checkConvergence(T_CYCLE)`.
4. Once `MIN_RUNS` data points have been collected, calls
   `plateau_detector.detect_plateau` after each new point.
5. **Stops early** the first time a plateau is detected, and reports the
   recommended `tFinal`.
6. If the full range `[T_START, T_MAX]` is exhausted without a plateau,
   reports the `tFinal` with the lowest metric as the best available
   estimate.
7. Saves two plots to `tFinal_convergence/plots/`:
   - `auto_convergence.png` — standard convergence vs `tFinal` (linear + log),
   - `plateau_detail.png` — log-scale plot with the plateau window
     highlighted in orange and the recommended `tFinal` marked in green.

### Configuration constants

All tunable parameters are module-level constants at the top of the file:

| Constant | Default | Description |
|---|---|---|
| `T_START` | 5.0 s | First `tFinal` to simulate |
| `T_STEP` | 5.0 s | Step between successive `tFinal` values |
| `T_MAX` | 100.0 s | Upper bound of the sweep |
| `T_CYCLE` | 0.43 s | Cardiac-cycle period |
| `WINDOW_SIZE` | 4 | Plateau detection window width |
| `REL_CHANGE_THRESHOLD` | 0.35 | Plateau variability threshold (CV) |
| `SLOPE_THRESHOLD` | 0.35 | Plateau normalised-slope threshold |
| `MIN_RUNS` | 4 | Minimum simulations before checking for plateau |

### When to use it

Run `auto_convergence_runner.py` when you need to determine a safe `tFinal`
for **model\_fetal\_36** before:

- running a sensitivity analysis (SA),
- performing parameter optimisation,
- generating reference steady-state waveforms,
- or any task where the model must be at its periodic attractor.

Do **not** modify anything inside `model_fetal_36/`; the framework treats
the model as a black box.

### Usage

```bash
# From the repository root
python3 tFinal_convergence/auto_convergence_runner.py
```

The script prints a detailed log to the terminal **and** to a timestamped
file in `tFinal_convergence/logs/`.

### Example terminal output

```
======================================================================
Auto-Convergence Runner  —  model_fetal_36
======================================================================
Model        : .../model_fetal_36/Main.cellml
Cardiac cycle: 0.43s
Sweep        : 5.0s → 100.0s  step 5.0s
Min runs     : 4

  Running tFinal = 5.0s … metric = 1.074855e+00
  Running tFinal = 10.0s … metric = 5.362618e-02
  Running tFinal = 15.0s … metric = 1.422587e-02
  Running tFinal = 20.0s … metric = 6.676677e-03
  [Plateau check after 4 runs]
  ...
  ✓ PLATEAU DETECTED at tFinal = 20.0s (mean ≈ 1.88e-02)
  ✓ Plateau detected — stopping sweep early.
======================================================================
RESULTS SUMMARY
...
✓ CONVERGED — recommended tFinal: 20.0s
======================================================================
```

---

## Relationship between scripts

```
convergence_checker.py          ← baseline: manual fixed-range sweep
        │
        │  reuses plot_convergence()
        ▼
auto_convergence_runner.py      ← adaptive sweep with auto-stop
        │
        │  imports detect_plateau(), plateau_summary(), find_best_tFinal()
        ▼
plateau_detector.py             ← pure plateau-detection logic (no solver)
```

`plateau_detector.py` has no dependency on the model or the solver and can
be reused in other workflows (e.g., optimisation loops, SA convergence checks).

---

## Convergence metric: observed values (from logs)

The following results are taken from the log file
`logs/convergence_checker_20260401_121036.log`:

| `tFinal` (s) | `C(tFinal)` |
|---:|---:|
| 5  | 1.074855e+00 |
| 10 | 5.362618e-02 |
| 15 | 1.422587e-02 |
| 20 | 6.676677e-03 |
| 25 | 2.058249e-02 |
| 30 | 8.441024e-03 |
| 35 | 6.947360e-03 |
| 40 | 2.324379e-03 |
| 45 | 3.739884e-03 |
| 50 | 7.996955e-03 |

Key observations:

- The metric decreases substantially from `5 s` to `20 s`, then oscillates
  around `~10⁻²–10⁻³` without a clear further downward trend.
- The convergence curve is **not strictly monotonic** (local increases at
  `25 s`, `45 s`, `50 s`), which is why threshold-based detection alone
  can be unreliable.
- Plateau detection on this specific run does **not** fire within `5–50 s`
  (window variability remains above the configured CV threshold due to
  oscillations). The auto-convergence runner extends the sweep
  beyond `50 s` until the metric truly stabilises, then stop automatically.

---

## Reproducibility

```bash
# From repository root

# Option 1 — manual fixed-range sweep
python3 tFinal_convergence/convergence_checker.py

# Option 2 — adaptive auto-convergence (recommended)
python3 tFinal_convergence/auto_convergence_runner.py
```

Expected output artifacts:

| Path | Contents |
|---|---|
| `tFinal_convergence/logs/` | Timestamped `.log` files |
| `tFinal_convergence/plots/convergence_analysis.png` | Standard convergence figure (from `convergence_checker.py`) |
| `tFinal_convergence/plots/auto_convergence.png` | Standard convergence figure (from `auto_convergence_runner.py`) |
| `tFinal_convergence/plots/plateau_detail.png` | Plateau-highlighted figure (from `auto_convergence_runner.py`) |
