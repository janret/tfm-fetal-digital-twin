#!/usr/bin/env python3
"""Plot manual Doppler traces exported from the Image Analysis Platform.

This is intentionally separate from the optimization analysis workflow. It
loads one exported analysis JSON, extracts the sparse manually annotated
Doppler points for a vessel, converts pixel coordinates to time/velocity using
the image metadata, smooths the trace with the provided monotonic spline helper,
and saves a plot plus a CSV.

Examples:
  python Optimization/plot_manual_doppler_trace.py --patient-code IMP095228022019 --vessel UA
  python Optimization/plot_manual_doppler_trace.py --patient-code IMP095228022019 --vessel MCA --list
  python Optimization/plot_manual_doppler_trace.py --json path/to/analysis.json --vessel DV --sim-csv simulated_dv.csv
  python Optimization/plot_manual_doppler_trace.py --patient-code IMP095228022019 --vessel UA \
      --results-dir Optimization/results/952_20260609_114856_adaptive
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
EXCELS_DIR = SCRIPT_DIR / "excels"
DEFAULT_EXPORT_ROOT = EXCELS_DIR / "export_iap_analysis_impact_gabriel"

for path in (str(SCRIPT_DIR), str(EXCELS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from rkt_spline_module import generateSplinDoppler  # noqa: E402


VESSEL_ALIASES = {
    "UA": {"UA", "UMBILICAL ARTERY"},
    "MCA": {"MCA", "ACM", "MIDDLE CEREBRAL ARTERY"},
    "AOI": {"AOI", "AI", "AORTIC ISTHMUS"},
    "AI": {"AOI", "AI", "AORTIC ISTHMUS"},
    "DV": {"DV", "DUCTUS VENOSUS"},
    "AO": {"AO", "AAO", "AORTA", "AORTIC VALVE"},
}


@dataclass
class ManualTrace:
    json_path: Path
    image_index: int
    image_type: str
    filename: str
    line_name: str
    pattern: str
    pixel_x: np.ndarray
    pixel_y: np.ndarray
    time_s: np.ndarray
    velocity_cm_s: np.ndarray
    spline_time_s: np.ndarray
    spline_velocity_cm_s: np.ndarray
    zero_velocity_y_px: float
    spacing_x_s_px: float
    spacing_y_cm_s_px: float
    flip_velocity: bool


def normalize_name(value: object) -> str:
    return str(value or "").strip().upper()


def vessel_matches(requested: str, *values: object) -> bool:
    requested_norm = normalize_name(requested)
    accepted = VESSEL_ALIASES.get(requested_norm, {requested_norm})
    return any(normalize_name(value) in accepted for value in values)


def find_patient_jsons(export_root: Path, patient_code: str) -> list[Path]:
    return sorted(export_root.glob(f"*/{patient_code}/*/*_analysis.json"))


def choose_json_path(args: argparse.Namespace) -> Path:
    if args.json:
        path = Path(args.json)
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    if not args.patient_code:
        raise SystemExit("Provide --json or --patient-code.")

    matches = find_patient_jsons(Path(args.export_root), args.patient_code)
    if not matches:
        raise FileNotFoundError(
            f"No analysis JSON found for {args.patient_code} under {args.export_root}"
        )

    if args.annotator:
        annotator_norm = normalize_name(args.annotator)
        filtered = [p for p in matches if annotator_norm in normalize_name(str(p))]
        if not filtered:
            raise FileNotFoundError(
                f"No JSON for annotator containing {args.annotator!r}. "
                f"Found annotators: {', '.join(sorted({p.parts[-4] for p in matches}))}"
            )
        matches = filtered

    if len(matches) > 1 and not args.first_match:
        print("Multiple JSON files found. Re-run with --json, --annotator, or --first-match:")
        for path in matches:
            print(f"  {path}")
        raise SystemExit(2)

    return matches[0]


def iter_lines(image: dict) -> Iterable[dict]:
    segmentation = image.get("segmentation") or []
    if isinstance(segmentation, dict):
        segmentation = [segmentation]
    for segment in segmentation:
        if not isinstance(segment, dict):
            continue
        for line in segment.get("lines") or []:
            if isinstance(line, dict):
                yield line


def spline_pixel_trace(pixel_x: np.ndarray, pixel_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(pixel_x)
    x = np.asarray(pixel_x[order], dtype=float)
    y = np.asarray(pixel_y[order], dtype=float)

    unique_x, unique_idx = np.unique(x.astype(int), return_index=True)
    x_int = unique_x.astype(int)
    y_unique = y[unique_idx]
    if x_int.size < 2:
        raise ValueError("Need at least two unique x coordinates for a Doppler trace.")

    if int(x_int[-1] - x_int[0]) < 2:
        return x_int.astype(float), y_unique.astype(float)

    spline_x, spline_y = generateSplinDoppler(x_int, y_unique)
    return np.asarray(spline_x, dtype=float), np.asarray(spline_y, dtype=float)


def pixels_to_time_velocity(
    pixel_x: np.ndarray,
    pixel_y: np.ndarray,
    flow_region: dict,
    *,
    time_zero: str,
    flip_velocity: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    spacing_x = float(flow_region["spacing_x"])
    spacing_y = float(flow_region["spacing_y"])
    zero_velocity_y = float(flow_region["region_location_min_y"]) + float(flow_region["reference_y"])
    reference_x = float(flow_region.get("reference_x", 0.0))
    region_min_x = float(flow_region.get("region_location_min_x", 0.0))

    if time_zero == "first-point":
        zero_time_x = float(np.min(pixel_x))
    elif time_zero == "region":
        zero_time_x = region_min_x + reference_x
    else:
        raise ValueError(f"Unknown time_zero mode: {time_zero}")

    time_s = (pixel_x - zero_time_x) * spacing_x
    velocity_cm_s = (zero_velocity_y - pixel_y) * spacing_y
    if flip_velocity:
        velocity_cm_s = -velocity_cm_s
    return time_s, velocity_cm_s, zero_velocity_y, spacing_x, spacing_y


def load_manual_traces(
    json_path: Path,
    vessel: str,
    *,
    time_zero: str,
    flip_velocity: bool,
) -> list[ManualTrace]:
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    traces: list[ManualTrace] = []
    for image_index, image in enumerate(payload.get("images") or []):
        image_type = image.get("type", "")
        metadata = image.get("metadata") or {}
        flow_region = metadata.get("flow_region") or metadata.get("flow regions") or {}
        if not flow_region:
            continue

        for line in iter_lines(image):
            line_name = line.get("name", "")
            if not vessel_matches(vessel, line_name, image_type):
                continue

            points = [
                p for p in (line.get("points") or [])
                if isinstance(p, dict) and "x" in p and "y" in p
            ]
            if len(points) < 2:
                continue

            pixel_x = np.asarray([float(p["x"]) for p in points], dtype=float)
            pixel_y = np.asarray([float(p["y"]) for p in points], dtype=float)
            spline_x, spline_y = spline_pixel_trace(pixel_x, pixel_y)
            time_s, velocity_cm_s, zero_y, sx, sy = pixels_to_time_velocity(
                pixel_x,
                pixel_y,
                flow_region,
                time_zero=time_zero,
                flip_velocity=flip_velocity,
            )
            spline_time_s, spline_velocity_cm_s, _, _, _ = pixels_to_time_velocity(
                spline_x,
                spline_y,
                flow_region,
                time_zero=time_zero,
                flip_velocity=flip_velocity,
            )

            traces.append(
                ManualTrace(
                    json_path=json_path,
                    image_index=image_index,
                    image_type=str(image_type),
                    filename=str(image.get("filename", "")),
                    line_name=str(line_name),
                    pattern=str(line.get("pattern", "")),
                    pixel_x=pixel_x,
                    pixel_y=pixel_y,
                    time_s=time_s,
                    velocity_cm_s=velocity_cm_s,
                    spline_time_s=spline_time_s,
                    spline_velocity_cm_s=spline_velocity_cm_s,
                    zero_velocity_y_px=zero_y,
                    spacing_x_s_px=sx,
                    spacing_y_cm_s_px=sy,
                    flip_velocity=flip_velocity,
                )
            )

    return traces


CLINICAL_SPLINE_LABEL = "Clinical Doppler"
CLINICAL_POINTS_LABEL = "Clinical Doppler points"
SIMULATED_LABEL = "Simulated"


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    std = float(np.std(values))
    if std < 1e-9:
        return values - float(np.mean(values))
    return (values - float(np.mean(values))) / std


def peak_time_s(time_s: np.ndarray, velocity_cm_s: np.ndarray) -> float:
    """Return the time of the maximum velocity sample."""
    time_s = np.asarray(time_s, dtype=float)
    velocity_cm_s = np.asarray(velocity_cm_s, dtype=float)
    mask = np.isfinite(time_s) & np.isfinite(velocity_cm_s)
    if not np.any(mask):
        return 0.0
    idx = int(np.argmax(velocity_cm_s[mask]))
    return float(time_s[mask][idx])


def _rotate_cycle_waveform(
    sim_time_s: np.ndarray,
    sim_velocity_cm_s: np.ndarray,
    shift_s: float,
) -> np.ndarray:
    """Cyclically shift a single-cycle waveform by shift_s."""
    sim_time_s = np.asarray(sim_time_s, dtype=float)
    sim_velocity_cm_s = np.asarray(sim_velocity_cm_s, dtype=float)
    period = float(sim_time_s[-1] - sim_time_s[0])
    if period <= 0.0:
        return sim_velocity_cm_s.copy()
    query_t = (sim_time_s + shift_s) % period
    order = np.argsort(query_t)
    return np.interp(sim_time_s, query_t[order], sim_velocity_cm_s[order])


def _crop_systolic_complex(
    time_s: np.ndarray,
    velocity_cm_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop to the systolic upstroke -> post-peak deceleration window.

  Clinical annotations start at the upstroke, include the peak and
  downtrend, and stop at the diastolic nadir before the next pulse.
  The simulated full cycle is trimmed to the same sequence.
    """
    time_s = np.asarray(time_s, dtype=float)
    velocity_cm_s = np.asarray(velocity_cm_s, dtype=float)
    if time_s.size < 4:
        return time_s - time_s[0], velocity_cm_s

    peak_idx = int(np.argmax(velocity_cm_s))
    onset_idx = int(np.argmin(velocity_cm_s[: peak_idx + 1]))
    end_idx = peak_idx + int(np.argmin(velocity_cm_s[peak_idx:]))
    if end_idx <= onset_idx:
        end_idx = min(peak_idx + 1, time_s.size - 1)

    sl = slice(onset_idx, end_idx + 1)
    return time_s[sl] - time_s[onset_idx], velocity_cm_s[sl]


def prepare_simulated_for_clinical_overlay(
    clinical_time_s: np.ndarray,
    clinical_velocity_cm_s: np.ndarray,
    sim_time_s: np.ndarray,
    sim_velocity_cm_s: np.ndarray,
    *,
    n_phase_samples: int = 400,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Match simulated recording window to the clinical annotation.

  The clinical trace covers upstroke -> peak -> deceleration (not the
  pre-systolic plateau). Search cyclic phase on the simulated cycle,
  crop the same systolic complex, and pick the phase with best shape match.
    """
    clinical_time_s = np.asarray(clinical_time_s, dtype=float)
    clinical_velocity_cm_s = np.asarray(clinical_velocity_cm_s, dtype=float)
    sim_time_s = np.asarray(sim_time_s, dtype=float)
    sim_velocity_cm_s = np.asarray(sim_velocity_cm_s, dtype=float)

    sim_t = sim_time_s - sim_time_s[0]
    period = float(sim_t[-1] - sim_t[0])
    if period <= 0.0 or clinical_time_s.size < 2:
        return sim_t, sim_velocity_cm_s, 0.0, float("nan")

    clin_span = float(clinical_time_s[-1] - clinical_time_s[0])
    if clin_span <= 0.0:
        clin_span = float(np.nanmax(clinical_time_s))
    clin_v_z = _zscore(clinical_velocity_cm_s)
    t_norm_clin = (clinical_time_s - clinical_time_s[0]) / clin_span

    best_score = -np.inf
    best_shift = 0.0
    best_time = sim_t
    best_velocity = sim_velocity_cm_s

    for shift in np.linspace(0.0, period, n_phase_samples, endpoint=False):
        v_rot = _rotate_cycle_waveform(sim_t, sim_velocity_cm_s, float(shift))
        t_seg, v_seg = _crop_systolic_complex(sim_t, v_rot)
        if t_seg.size < 4 or float(t_seg[-1]) <= 0.0:
            continue
        t_norm_seg = t_seg / float(t_seg[-1])
        v_at_clin = np.interp(t_norm_clin, t_norm_seg, v_seg, left=np.nan, right=np.nan)
        mask = np.isfinite(v_at_clin)
        if int(mask.sum()) < max(10, clinical_time_s.size // 4):
            continue
        score = float(np.mean(clin_v_z[mask] * _zscore(v_at_clin[mask])))
        if score > best_score:
            best_score = score
            best_shift = float(shift)
            best_time = t_seg
            best_velocity = v_seg

    return best_time, best_velocity, best_shift, best_score


def read_sim_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row.")
        lower = {name.lower(): name for name in reader.fieldnames}
        time_col = lower.get("time_s") or lower.get("time") or lower.get("t")
        vel_col = (
            lower.get("velocity_cm_s")
            or lower.get("velocity")
            or lower.get("v")
            or lower.get("sim_velocity_cm_s")
        )
        if not time_col or not vel_col:
            raise ValueError(
                f"{path} needs columns time/time_s and velocity/velocity_cm_s."
            )
        rows = [(float(row[time_col]), float(row[vel_col])) for row in reader]
    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1]


def write_trace_csv(
    path: Path,
    trace: ManualTrace,
    *,
    sim_time: np.ndarray | None = None,
    sim_velocity: np.ndarray | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "velocity_cm_s", "pixel_x", "pixel_y", "kind"])
        for t, v, x, y in zip(trace.time_s, trace.velocity_cm_s, trace.pixel_x, trace.pixel_y):
            writer.writerow([f"{t:.8g}", f"{v:.8g}", f"{x:.8g}", f"{y:.8g}", "point"])
        for t, v in zip(trace.spline_time_s, trace.spline_velocity_cm_s):
            writer.writerow([f"{t:.8g}", f"{v:.8g}", "", "", "spline"])
        if sim_time is not None and sim_velocity is not None:
            for t, v in zip(sim_time, sim_velocity):
                writer.writerow([f"{t:.8g}", f"{v:.8g}", "", "", "simulated"])


def plot_trace(
    trace: ManualTrace,
    output_png: Path,
    *,
    sim_time: np.ndarray | None = None,
    sim_velocity: np.ndarray | None = None,
    sim_time_plot: np.ndarray | None = None,
    sim_label: str = SIMULATED_LABEL,
    background_image: Path | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)

    if background_image:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        image_ax, ax = axes
        image = plt.imread(background_image)
        image_ax.imshow(image)
        spline_pixel_x = trace.pixel_x.min() + trace.spline_time_s / trace.spacing_x_s_px
        direction = -1.0 if trace.flip_velocity else 1.0
        spline_pixel_y = trace.zero_velocity_y_px - direction * trace.spline_velocity_cm_s / trace.spacing_y_cm_s_px
        image_ax.plot(spline_pixel_x, spline_pixel_y, color="tab:red", linewidth=2.0, label=CLINICAL_SPLINE_LABEL)
        image_ax.scatter(trace.pixel_x, trace.pixel_y, s=28, color="tab:red", label=CLINICAL_POINTS_LABEL)
        image_ax.axhline(trace.zero_velocity_y_px, color="white", linestyle="--", linewidth=1.0, alpha=0.8)
        image_ax.set_title("Source image coordinates")
        image_ax.legend(loc="lower right", fontsize=8)
        image_ax.set_axis_off()
    else:
        fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)

    ax.plot(
        trace.spline_time_s,
        trace.spline_velocity_cm_s,
        color="tab:red",
        linewidth=2.2,
        label=CLINICAL_SPLINE_LABEL,
    )
    ax.scatter(
        trace.time_s,
        trace.velocity_cm_s,
        color="black",
        s=28,
        zorder=3,
        label=CLINICAL_POINTS_LABEL,
    )

    if sim_time_plot is not None and sim_velocity is not None and sim_velocity.size:
        ax.plot(sim_time_plot, sim_velocity, color="tab:blue", linewidth=1.8, label=sim_label)

    ax.axhline(0.0, color="0.4", linewidth=0.8)
    ax.set_xlabel("Time from cycle start (s)")
    ax.set_ylabel("Velocity (cm/s)")
    ax.set_title(f"{trace.line_name or trace.image_type} Doppler trace")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


def finite_summary(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.min(finite)), float(np.max(finite))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="Path to one *_analysis.json file.")
    parser.add_argument("--patient-code", help="Full patient code, e.g. IMP095228022019.")
    parser.add_argument("--export-root", default=str(DEFAULT_EXPORT_ROOT))
    parser.add_argument("--annotator", help="Substring of annotator folder/email to select when multiple JSONs exist.")
    parser.add_argument("--first-match", action="store_true", help="Use the first matching JSON if several exist.")
    parser.add_argument("--vessel", default="UA", help="Vessel code/name to extract: UA, MCA, AoI/AI, DV, ...")
    parser.add_argument("--trace-index", type=int, default=0, help="Which matching trace to plot if several are present.")
    parser.add_argument("--list", action="store_true", help="List matching traces and exit.")
    parser.add_argument("--time-zero", choices=["first-point", "region"], default="first-point")
    parser.add_argument("--flip-velocity", action="store_true", help="Invert the sign of the extracted manual velocity trace.")
    parser.add_argument("--sim-csv", help="Optional simulated waveform CSV with time and velocity columns.")
    parser.add_argument(
        "--results-dir",
        help="Optimization results directory (single run or adaptive root). "
        "Re-runs the optimized model and overlays the last-cycle simulated velocity trace.",
    )
    parser.add_argument("--t-final", type=float, default=20.0, help="Simulation length when using --results-dir.")
    parser.add_argument(
        "--flip-sim-velocity",
        action="store_true",
        help="Invert the sign of the simulated velocity trace (in addition to --flip-velocity for clinical).",
    )
    parser.add_argument("--background-image", help="Optional source image PNG/JPG for coordinate preview.")
    parser.add_argument(
        "--no-align-peak",
        action="store_true",
        help="Disable cropping/phase-matching the simulated trace to the clinical systolic window.",
    )
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "outputs" / "manual_doppler"))
    parser.add_argument("--output-prefix", help="Filename prefix for generated PNG/CSV.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    json_path = choose_json_path(args)
    traces = load_manual_traces(
        json_path,
        args.vessel,
        time_zero=args.time_zero,
        flip_velocity=args.flip_velocity,
    )
    if not traces:
        raise SystemExit(f"No traces matching {args.vessel!r} found in {json_path}")

    if args.list:
        print(f"Found {len(traces)} trace(s) in {json_path}:")
        for idx, trace in enumerate(traces):
            vmin, vmax = finite_summary(trace.velocity_cm_s)
            print(
                f"  [{idx}] image={trace.image_index} type={trace.image_type!r} "
                f"line={trace.line_name!r} pattern={trace.pattern!r} "
                f"points={trace.pixel_x.size} velocity_range={vmin:.2f}..{vmax:.2f} cm/s"
            )
        return 0

    if args.trace_index < 0 or args.trace_index >= len(traces):
        raise SystemExit(f"--trace-index must be between 0 and {len(traces) - 1}")

    trace = traces[args.trace_index]
    output_dir = Path(args.output_dir)
    prefix = args.output_prefix or f"{json_path.stem}_{trace.line_name or args.vessel}_trace{args.trace_index}"
    output_png = output_dir / f"{prefix}.png"
    output_csv = output_dir / f"{prefix}.csv"

    sim_time: np.ndarray | None = None
    sim_velocity: np.ndarray | None = None
    sim_label = "simulated"
    sim_csv_path = Path(args.sim_csv) if args.sim_csv else None

    if args.results_dir and sim_csv_path:
        raise SystemExit("Use either --results-dir or --sim-csv, not both.")

    if args.results_dir:
        from simulated_doppler_waveform import (
            extract_simulated_velocity_waveform,
            resolve_optimization_results_path,
        )

        results_path = resolve_optimization_results_path(Path(args.results_dir))
        waveform = extract_simulated_velocity_waveform(
            results_path,
            args.vessel,
            t_final=args.t_final,
            flip_velocity=args.flip_sim_velocity,
        )
        sim_time = waveform.time_s
        sim_velocity = waveform.velocity_cm_s
        sim_label = SIMULATED_LABEL
        sim_csv_path = output_dir / f"{prefix}_simulated.csv"
        print(f"Results: {results_path}")
        print(
            f"Model waveform: period={waveform.period_s:.4f}s, hr={waveform.hr_bpm:.2f} bpm, "
            f"vessel_config={waveform.vessel_config_name}"
        )
    elif sim_csv_path:
        sim_time, sim_velocity = read_sim_csv(sim_csv_path)
        sim_label = SIMULATED_LABEL

    align_peak = (
        sim_time is not None
        and sim_velocity is not None
        and sim_time.size
        and not args.no_align_peak
    )

    sim_time_for_output = sim_time
    sim_time_plot: np.ndarray | None = None
    sim_velocity_plot: np.ndarray | None = None
    if sim_time is not None and sim_velocity is not None and sim_time.size:
        if align_peak:
            sim_time_plot, sim_velocity_plot, phase_shift, alignment_score = (
                prepare_simulated_for_clinical_overlay(
                    trace.spline_time_s,
                    trace.spline_velocity_cm_s,
                    sim_time,
                    sim_velocity,
                )
            )
            print(
                f"Systolic-window match: phase_shift={phase_shift:+.4f}s, "
                f"correlation={alignment_score:.3f}, "
                f"sim_duration={float(sim_time_plot[-1]):.4f}s"
            )
        else:
            sim_time_plot = sim_time - sim_time[0]
            sim_velocity_plot = sim_velocity
        sim_time_for_output = sim_time_plot

    plot_trace(
        trace,
        output_png,
        sim_velocity=sim_velocity_plot,
        sim_time_plot=sim_time_plot,
        sim_label=sim_label,
        background_image=Path(args.background_image) if args.background_image else None,
    )
    write_trace_csv(
        output_csv,
        trace,
        sim_time=sim_time_for_output,
        sim_velocity=sim_velocity_plot,
    )

    vmin, vmax = finite_summary(trace.spline_velocity_cm_s)
    print(f"JSON: {json_path}")
    print(f"Trace: image {trace.image_index}, {trace.image_type}, line {trace.line_name}, pattern {trace.pattern}")
    print(f"Spline samples: {trace.spline_time_s.size}, velocity range {vmin:.2f}..{vmax:.2f} cm/s")
    if sim_velocity is not None and sim_velocity.size:
        sim_vmin, sim_vmax = finite_summary(sim_velocity)
        print(f"Simulated samples: {sim_velocity.size}, velocity range {sim_vmin:.2f}..{sim_vmax:.2f} cm/s")
    print(f"Wrote: {output_png}")
    print(f"Wrote: {output_csv}")
    if sim_csv_path and args.results_dir and sim_time_for_output is not None and sim_velocity_plot is not None:
        path = Path(sim_csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", "velocity_cm_s", "kind"])
            for t, v in zip(sim_time_for_output, sim_velocity_plot):
                writer.writerow([f"{t:.8g}", f"{v:.8g}", "simulated"])
        print(f"Wrote: {sim_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
