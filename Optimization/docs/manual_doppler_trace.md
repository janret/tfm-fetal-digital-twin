> Part of the public Optimization docs. See [../README.md](../README.md) for the variant map and layout.

# Manual Doppler Trace Plotter

This document describes [`plot_manual_doppler_trace.py`](plot_manual_doppler_trace.py), a **standalone** utility for visualising manually annotated Doppler traces exported from the Image Analysis Platform (IAP).

It is intentionally separate from the optimization plotting workflow (`analyze.py`, MOO post-processing, etc.). Use it to inspect raw annotator traces, export time–velocity CSVs, and optionally overlay a simulated waveform for visual comparison.

---

## 1. What It Does

```mermaid
graph LR
    A["IAP *_analysis.json"] --> B["Extract segmentation lines / points"]
    B --> C["Pixel → time_s, velocity_cm_s"]
    C --> D["generateSplinDoppler"]
    D --> E["PNG plot + CSV export"]
    F["Optional --sim-csv"] --> E
```

| Step | Description |
| :--- | :--- |
| **Find JSON** | Locate an IAP `*_analysis.json` by patient code (and optional annotator filter), or pass `--json` directly. |
| **Extract points** | Read `images → segmentation → lines → points` for the requested vessel. |
| **Convert coordinates** | Map pixel `(x, y)` to `time_s` and `velocity_cm_s` using `metadata → flow_region`. |
| **Smooth trace** | Fit a monotonic cubic Hermite spline via `generateSplinDoppler` in [`excels/rkt_spline_module.py`](excels/rkt_spline_module.py) (Fritsch–Butland method). |
| **Save outputs** | Write a PNG plot and a CSV with both sparse points and dense spline samples. |
| **Optional overlay** | Plot a simulated trace from `--sim-csv` or from optimization results via `--results-dir`. |

---

## 1b. Clinical vs Optimized Model Comparison

Pass an optimization results folder to overlay the **last cardiac cycle** of the simulated Doppler velocity trace from the optimized model parameters.

The helper [`simulated_doppler_waveform.py`](simulated_doppler_waveform.py):

- Resolves `optimization_results.json` directly, or follows `final_stage.json` for adaptive runs (e.g. `952_20260609_114856_adaptive` → `stage_06`).
- Re-runs the CellML model with optimized parameters (`t_final` default 20 s).
- Extracts vessel flow using the same signals as [`metrics.py`](metrics.py) (UA flow halved for single-artery Doppler; MCA scaled by `0.75 × 0.743`).
- Converts to velocity with the same vessel configs and viscosity as the optimization pipeline.
- Normalizes the last cycle to `t = 0` for overlay on the clinical trace.

**Note:** Clinical and model traces are aligned to cycle start only — not phase-matched to a specific fiducial (e.g. valve opening). Cycle lengths may differ slightly between annotation and model HR.

---

## 2. Data Source

### Default export root

By default the script searches under:

```
Optimization/excels/export_iap_analysis_impact_gabriel/*/<patient_code>/*/*_analysis.json
```

Override with `--export-root` if exports live elsewhere.

### JSON fields used

| Path | Purpose |
| :--- | :--- |
| `images[].type` | Image/vessel label (used together with line name for matching). |
| `images[].filename` | Source filename (reported in `--list` output). |
| `images[].metadata.flow_region` | Pixel spacing and zero-velocity reference (also accepts `flow regions`). |
| `images[].segmentation[].lines[].name` | Line/vessel name from the annotator. |
| `images[].segmentation[].lines[].pattern` | Trace pattern label (e.g. systolic/diastolic). |
| `images[].segmentation[].lines[].points[]` | Sparse manual points `{x, y}` in image pixels. |

### `flow_region` coordinate mapping

From `metadata.flow_region`:

- `spacing_x` — seconds per pixel (horizontal)
- `spacing_y` — cm/s per pixel (vertical)
- `region_location_min_y` + `reference_y` — pixel row of **zero velocity**
- `region_location_min_x` + `reference_x` — optional region time origin (used when `--time-zero region`)

Conversion (`pixels_to_time_velocity`):

```
time_s         = (pixel_x - zero_time_x) * spacing_x
velocity_cm_s  = (zero_velocity_y - pixel_y) * spacing_y
```

With `--flip-velocity`, the sign of `velocity_cm_s` is inverted. This is useful for vessels such as **DV** when the IAP export orientation yields negative velocities.

**Time zero modes** (`--time-zero`):

| Mode | `zero_time_x` |
| :--- | :--- |
| `first-point` (default) | Minimum `pixel_x` among annotated points |
| `region` | `region_location_min_x + reference_x` |

---

## 3. Vessel Matching

The `--vessel` argument accepts short codes and common aliases:

| Code | Accepted names |
| :--- | :--- |
| `UA` | UA, UMBILICAL ARTERY |
| `MCA` | MCA, ACM, MIDDLE CEREBRAL ARTERY |
| `AoI` / `AI` | AOI, AI, AORTIC ISTHMUS |
| `DV` | DV, DUCTUS VENOSUS |
| `AO` | AO, AAO, AORTA, AORTIC VALVE |

Matching is case-insensitive and checks both the line `name` and the image `type`.

---

## 4. Outputs

Default output directory: [`outputs/manual_doppler/`](outputs/manual_doppler/).

Each run writes two files sharing a prefix:

| File | Contents |
| :--- | :--- |
| `*.png` | Time–velocity plot: red spline, black manual points, optional blue simulated overlay. |
| `*.csv` | Columns `time_s`, `velocity_cm_s`, `pixel_x`, `pixel_y`, `kind` (`point` or `spline`). |

Filename prefix defaults to `{json_stem}_{line_name}_trace{index}`; override with `--output-prefix`.

### Example CSV (patient 952, UA)

```csv
time_s,velocity_cm_s,pixel_x,pixel_y,kind
0,102.17622,135,438,point
0.031111112,86.233828,149,482,point
...
0,102.17622,,,spline
0.0022348485,101.02054,,,spline
```

---

## 5. CLI Reference

```
python3 Optimization/plot_manual_doppler_trace.py [options]
```

### Input selection

| Flag | Description |
| :--- | :--- |
| `--json PATH` | Direct path to one `*_analysis.json`. |
| `--patient-code CODE` | Full patient code, e.g. `IMP095228022019`. |
| `--export-root PATH` | Root folder for IAP exports (default: `excels/export_iap_analysis_impact_gabriel`). |
| `--annotator TEXT` | Substring filter on annotator folder/email when multiple JSONs exist. |
| `--first-match` | Use the first match when several JSONs are found (otherwise lists paths and exits). |

### Trace selection

| Flag | Description |
| :--- | :--- |
| `--vessel CODE` | Vessel to extract (default: `UA`). |
| `--trace-index N` | Index among matching traces (default: `0`). |
| `--list` | List matching traces with velocity range; do not plot. |

### Processing options

| Flag | Description |
| :--- | :--- |
| `--time-zero {first-point,region}` | How to define t = 0 (default: `first-point`). |
| `--flip-velocity` | Invert extracted velocity sign (common for DV). |
| `--sim-csv PATH` | Overlay simulated waveform from CSV; accepts `time_s`/`time`/`t` and `velocity_cm_s`/`velocity`/`v` columns. Mutually exclusive with `--results-dir`. |
| `--results-dir PATH` | Optimization results directory (single run or adaptive root). Re-runs the model and overlays the optimized velocity waveform. |
| `--t-final SECONDS` | Simulation length when using `--results-dir` (default: `20`). |
| `--flip-sim-velocity` | Invert simulated velocity sign (independent of `--flip-velocity` for clinical). |
| `--background-image PATH` | Two-panel figure: source image with spline in pixel coordinates + time–velocity plot. |

### Output options

| Flag | Description |
| :--- | :--- |
| `--output-dir PATH` | Output folder (default: `outputs/manual_doppler`). |
| `--output-prefix NAME` | Base name for PNG and CSV files. |

---

## 6. Examples

### Plot umbilical artery (patient 952)

Patient 952 → `IMP095228022019`, annotator `robi`:

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --patient-code IMP095228022019 \
  --annotator robi \
  --vessel UA \
  --trace-index 0
```

### Ductus venosus with flipped velocity

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --patient-code IMP095228022019 \
  --annotator robi \
  --vessel DV \
  --trace-index 0 \
  --flip-velocity
```

### List available traces for a vessel

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --patient-code IMP095228022019 \
  --annotator robi \
  --vessel MCA \
  --list
```

### Direct JSON path with simulated overlay

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --json path/to/analysis.json \
  --vessel DV \
  --sim-csv path/to/simulated_dv.csv \
  --flip-velocity
```

### Custom output prefix

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --patient-code IMP095228022019 \
  --annotator robi \
  --vessel UA \
  --output-prefix patient952_UA_manual
```

### Compare clinical trace with adaptive optimization (patient 952)

Uses the final stage of [`results/952_20260609_114856_adaptive/`](results/952_20260609_114856_adaptive/) (`stage_06` via `final_stage.json`):

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --patient-code IMP095228022019 \
  --annotator robi \
  --vessel UA \
  --trace-index 0 \
  --results-dir Optimization/results/952_20260609_114856_adaptive \
  --output-prefix patient952_UA_vs_model
```

Ductus venosus (clinical flip + optional model flip if needed):

```bash
python3 Optimization/plot_manual_doppler_trace.py \
  --patient-code IMP095228022019 \
  --annotator robi \
  --vessel DV \
  --trace-index 0 \
  --flip-velocity \
  --results-dir Optimization/results/952_20260609_114856_adaptive \
  --output-prefix patient952_DV_vs_model
```

Outputs per comparison:

| File | Contents |
| :--- | :--- |
| `*_vs_model.png` | Red = clinical spline/points, blue = optimized model last cycle |
| `*_vs_model.csv` | Clinical points + spline + simulated rows (`kind` column) |
| `*_vs_model_simulated.csv` | Model waveform only |

---

## 7. Verification (patient 952)

Tested with patient **952** / `IMP095228022019`, annotator **`robi`**.

| Check | Result |
| :--- | :--- |
| Syntax check | Passed |
| Generated vessels | UA, MCA, AoI, DV (plots + CSVs) |
| Visual inspection | UA plot renders correctly |

Generated artifacts are in [`outputs/manual_doppler/`](outputs/manual_doppler/), including:

- `patient952_UA_manual.csv`
- `patient952_MCA_manual.csv`
- `patient952_AoI_manual.csv`
- `patient952_DV_manual.csv`
- `patient952_DV_manual_flipped.csv`

---

## 8. Dependencies

- **Python 3** with `numpy` and `matplotlib`
- [`excels/rkt_spline_module.py`](excels/rkt_spline_module.py) — `generateSplinDoppler` (cubic Hermite spline used in the tutor workflow)
- [`simulated_doppler_waveform.py`](simulated_doppler_waveform.py) + CellML model (`model_fetal_36`) — only when using `--results-dir`

No changes to the optimization or MOO plotting pipeline are required to use this tool.
