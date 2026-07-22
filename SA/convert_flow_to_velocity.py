"""convert_flow_to_velocity.py
============================
Post-processing script: convert SA results from mL/s (flow) to cm/s (velocity)
for applicable flow-peak biomarkers.

Background
----------
The fetal cardiovascular model outputs flow signals in mL/s.  Several
clinical Doppler biomarkers are traditionally reported as velocities (cm/s).
The conversion is simply:

    v = Q / A       [mL/s / cm² = cm/s, because 1 mL = 1 cm³]

See SA/Biomarkers.md §"Converting Flow Peaks (mL/s) to Velocity (cm/s)" for
the complete derivation and area sources.

Biomarkers converted
--------------------
Biomarker     Source area               Area (cm²)   Notes
-----------   -----------------------   ----------   -------------------------
DV_S_peak     Adv (ductus venosus)      0.0157       v = Q / (0.7 * Adv)
DV_D_peak     Adv                       0.0157       same formula
DV_a_wave     Adv                       0.0157       same formula
E_peak_MV     Ami (mitral annular)      0.553        annular-area approximation
A_peak_MV     Ami                       0.553
E_peak_TV     Atr (tricuspid annular)   0.596        annular-area approximation
A_peak_TV     Atr                       0.596
PSV_UA        A_UA  (assumed, see --ua-diameter)     gestational-age dependent
EDV_UA        A_UA                                   gestational-age dependent
PSV_MCA       A_MCA (assumed, see --mca-diameter)    proxy signal (see Note 1)
EDV_MCA       A_MCA                                  proxy signal (see Note 1)

Note 1: the MCA signal in the model is a scaled proxy for bilateral ICA flow
        (0.75 * (Q_ICA_L + Q_ICA_R) * 0.743).  Velocity conversion for this
        composite signal uses an assumed vessel diameter and is therefore an
        approximation.

Area sources: model_fetal_36/Parameters.cellml (Adv, Ami, Atr),
              model_fetal_36/Heart_cavities.cellml (Aeff formula),
              model_fetal_36/Bifurcation_1in_2out_nonlinear3.cellml (v1 = Qo1/(0.7·A1)).

Effect on SA indices
--------------------
The output-unit scaling (v = c·Q with c = 1/A) affects SA statistics as follows:

  • Morris mu_star / sigma:  proportional to output magnitude → scaled by c = 1/A.
  • Sobol S1 / ST and their confidence intervals: variance *ratios* → unchanged.
  • Hierarchical Morris (mu_star_avg, sigma_avg, *_normalized): scaled by c.
  • Hierarchical Sobol (ST_mean, S1_mean, *_std, *_conf_mean): unchanged.

Output
------
For each SA result directory (--full-dir, --sobol-dir) the script creates:

  • sobol_stats_v_<biomarker>.csv       (Sobol indices — copied unchanged)
  • morris_stats_v_<biomarker>.csv      (Morris indices — mu_star/sigma scaled)
    [full-dir only]
  • sobol_hier_v_<biomarker>/           (Sobol hierarchical — copied unchanged)
  • hier_v_<biomarker>/                 (Morris hierarchical — mu_star/sigma scaled)
    [full-dir only]
  • Y_morris_final_with_velocity.csv    (raw SA outputs with velocity columns added)
    [full-dir only — written next to Y_morris_final.csv]

Usage
-----
    python SA/convert_flow_to_velocity.py \\
        [--full-dir  <path_to_results_morris_then_sobol>] \\
        [--sobol-dir <path_to_results_sobol_only>] \\
        [--ua-diameter  <float_cm>]   # default 0.30 cm (≈3 mm at 36 wk)
        [--mca-diameter <float_cm>]   # default 0.25 cm (≈2.5 mm at 36 wk)
        [--overwrite]                 # overwrite existing converted files

Author: SA workflow automation
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Area constants from model_fetal_36/Parameters.cellml
# ---------------------------------------------------------------------------

ADV_CM2 = 0.0157   # Ductus venosus cross-sectional area (cm²)
AMI_CM2 = 0.553    # Mitral valve annular area (cm²)
ATR_CM2 = 0.596    # Tricuspid valve annular area (cm²)

# The DV formula uses an effective-area factor of 0.7 (see Bifurcation_1in_2out_nonlinear3.cellml):
#   v1 = Qo1 / (0.7 * A1)
DV_AREA_FACTOR = 0.7

# Default gestational-age-based vessel diameters (36 weeks) for vessels that
# lack an explicit cross-sectional area variable in the lumped-parameter model.
DEFAULT_UA_DIAMETER_CM  = 0.30   # ~3 mm umbilical artery
DEFAULT_MCA_DIAMETER_CM = 0.25   # ~2.5 mm MCA


# ---------------------------------------------------------------------------
# Conversion map
# ---------------------------------------------------------------------------

def _area_from_diameter(diameter_cm: float) -> float:
    """Return cross-sectional area (cm²) from vessel diameter (cm)."""
    return math.pi * (diameter_cm / 2.0) ** 2


def build_conversion_map(
    ua_diameter_cm:  float = DEFAULT_UA_DIAMETER_CM,
    mca_diameter_cm: float = DEFAULT_MCA_DIAMETER_CM,
) -> dict[str, tuple[str, float]]:
    """
    Return ``{source_key: (target_key, scale_factor)}``.

    ``scale_factor`` = 1/A so that  v [cm/s] = flow [mL/s] * scale_factor.
    """
    dv_factor  = 1.0 / (DV_AREA_FACTOR * ADV_CM2)
    mi_factor  = 1.0 / AMI_CM2
    tr_factor  = 1.0 / ATR_CM2
    ua_factor  = 1.0 / _area_from_diameter(ua_diameter_cm)
    mca_factor = 1.0 / _area_from_diameter(mca_diameter_cm)

    return {
        # Ductus venosus
        "DV_S_peak":  ("v_DV_S_peak",  dv_factor),
        "DV_D_peak":  ("v_DV_D_peak",  dv_factor),
        "DV_a_wave":  ("v_DV_a_wave",  dv_factor),
        # Mitral valve (diastolic filling)
        "E_peak_MV":  ("v_E_peak_MV",  mi_factor),
        "A_peak_MV":  ("v_A_peak_MV",  mi_factor),
        # Tricuspid valve (diastolic filling)
        "E_peak_TV":  ("v_E_peak_TV",  tr_factor),
        "A_peak_TV":  ("v_A_peak_TV",  tr_factor),
        # Umbilical artery (assumed diameter)
        "PSV_UA":     ("v_PSV_UA",     ua_factor),
        "EDV_UA":     ("v_EDV_UA",     ua_factor),
        # Middle cerebral artery proxy (assumed diameter)
        "PSV_MCA":    ("v_PSV_MCA",    mca_factor),
        "EDV_MCA":    ("v_EDV_MCA",    mca_factor),
    }


# ---------------------------------------------------------------------------
# File-level conversion helpers
# ---------------------------------------------------------------------------

def _safe_dest(dst: Path, overwrite: bool) -> bool:
    """Return True if *dst* should be written.  Logs a warning if skipping."""
    if dst.exists() and not overwrite:
        logger.warning("  ⏭  Skipping (already exists, use --overwrite): %s", dst)
        return False
    return True


# --- Morris stats (mu_star / sigma scale with output units) ----------------

def convert_morris_stats(src: Path, dst: Path, scale: float, overwrite: bool) -> None:
    """Scale Morris mu_star and sigma columns by *scale* and save to *dst*."""
    if not _safe_dest(dst, overwrite):
        return
    df = pd.read_csv(src)
    df["mu_star"] = df["mu_star"] * scale
    df["sigma"]   = df["sigma"]   * scale
    df.to_csv(dst, index=False)
    logger.info("  ✔  Morris stats  → %s", dst.name)


# --- Sobol stats (S1 / ST are variance ratios → unchanged) -----------------

def copy_sobol_stats(src: Path, dst: Path, overwrite: bool) -> None:
    """Copy Sobol stats file unchanged (indices are dimensionless)."""
    if not _safe_dest(dst, overwrite):
        return
    shutil.copy2(src, dst)
    logger.info("  ✔  Sobol stats   → %s", dst.name)


# --- Hierarchical Morris (mu_star_avg / sigma_avg scale with output units) -

_MORRIS_SCALE_COLS = {
    "level1_parameters.csv": ["mu_star", "sigma"],
    "level2_subgroups.csv":  ["mu_star_avg", "sigma_avg",
                              "mu_star_normalized", "sigma_normalized"],
    "level3_groups.csv":     ["mu_star_avg", "sigma_avg"],
    "level4_system.csv":     ["mu_star_avg", "sigma_avg"],
}


def convert_hier_morris(src_dir: Path, dst_dir: Path, scale: float, overwrite: bool) -> None:
    """
    Copy a Morris hierarchical directory and scale the mu_star / sigma columns.
    """
    if not src_dir.is_dir():
        logger.warning("  ⚠  Morris hier source not found: %s", src_dir)
        return
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname, cols in _MORRIS_SCALE_COLS.items():
        src_file = src_dir / fname
        dst_file = dst_dir / fname
        if not src_file.exists():
            logger.debug("     hier file not found, skipping: %s", src_file)
            continue
        if not _safe_dest(dst_file, overwrite):
            continue
        df = pd.read_csv(src_file)
        for col in cols:
            if col in df.columns:
                df[col] = df[col] * scale
        df.to_csv(dst_file, index=False)

    logger.info("  ✔  Morris hier   → %s/", dst_dir.name)


# --- Hierarchical Sobol (all dimensionless → copy) -------------------------

def copy_hier_sobol(src_dir: Path, dst_dir: Path, overwrite: bool) -> None:
    """
    Copy a Sobol hierarchical directory unchanged (all indices are dimensionless).
    """
    if not src_dir.is_dir():
        logger.warning("  ⚠  Sobol hier source not found: %s", src_dir)
        return
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("level1_parameters.csv", "level2_subgroups.csv",
                  "level3_groups.csv", "level4_system.csv"):
        src_file = src_dir / fname
        dst_file = dst_dir / fname
        if not src_file.exists():
            logger.debug("     sobol hier file not found, skipping: %s", src_file)
            continue
        if not _safe_dest(dst_file, overwrite):
            continue
        shutil.copy2(src_file, dst_file)

    logger.info("  ✔  Sobol hier    → %s/", dst_dir.name)


# --- Y matrix (raw SA outputs, flow columns → add velocity columns) --------

def convert_Y_morris(src: Path, dst: Path, conv_map: dict[str, tuple[str, float]],
                     overwrite: bool) -> None:
    """
    Read Y_morris_final.csv, add velocity columns, write *dst*.

    The file sometimes contains duplicate header rows (artefact of multi-chunk
    concatenation).  These are dropped before processing.
    """
    if not _safe_dest(dst, overwrite):
        return

    # Read raw CSV; drop rows that are exact copies of the header line
    df_raw = pd.read_csv(src, header=0, dtype=str)
    header_mask = df_raw.apply(
        lambda row: (row == df_raw.columns).all(), axis=1
    )
    df_raw = df_raw[~header_mask].reset_index(drop=True)

    # Convert all columns to float where possible
    df = df_raw.apply(pd.to_numeric, errors="coerce")

    added = []
    for src_key, (tgt_key, scale) in conv_map.items():
        if src_key in df.columns:
            df[tgt_key] = df[src_key] * scale
            added.append(tgt_key)
        else:
            logger.warning("     Y column not found, skipping: %s", src_key)

    df.to_csv(dst, index=False)
    logger.info("  ✔  Y matrix      → %s  (%d velocity columns added: %s)",
                dst.name, len(added), ", ".join(added))


# ---------------------------------------------------------------------------
# Directory-level conversion
# ---------------------------------------------------------------------------

def process_full_dir(results_dir: Path, conv_map: dict, overwrite: bool) -> None:
    """
    Process a *full* SA results directory (Morris + Sobol).

    Expects: morris_stats_*.csv, sobol_stats_*.csv,
             hier_*/,  sobol_hier_*/,  Y_morris_final.csv
    """
    logger.info("=== Processing FULL results dir: %s ===", results_dir)

    for src_key, (tgt_key, scale) in conv_map.items():

        # --- Morris stats ---
        morris_src = results_dir / f"morris_stats_{src_key}.csv"
        morris_dst = results_dir / f"morris_stats_{tgt_key}.csv"
        if morris_src.exists():
            convert_morris_stats(morris_src, morris_dst, scale, overwrite)
        else:
            logger.warning("  ⚠  No morris_stats file for: %s", src_key)

        # --- Sobol stats ---
        sobol_src = results_dir / f"sobol_stats_{src_key}.csv"
        sobol_dst = results_dir / f"sobol_stats_{tgt_key}.csv"
        if sobol_src.exists():
            copy_sobol_stats(sobol_src, sobol_dst, overwrite)
        else:
            logger.warning("  ⚠  No sobol_stats file for: %s", src_key)

        # --- Morris hierarchical ---
        hier_src = results_dir / f"hier_{src_key}"
        hier_dst = results_dir / f"hier_{tgt_key}"
        convert_hier_morris(hier_src, hier_dst, scale, overwrite)

        # --- Sobol hierarchical ---
        sobol_hier_src = results_dir / f"sobol_hier_{src_key}"
        sobol_hier_dst = results_dir / f"sobol_hier_{tgt_key}"
        copy_hier_sobol(sobol_hier_src, sobol_hier_dst, overwrite)

    # --- Y matrix ---
    y_src = results_dir / "Y_morris_final.csv"
    y_dst = results_dir / "Y_morris_final_with_velocity.csv"
    if y_src.exists():
        convert_Y_morris(y_src, y_dst, conv_map, overwrite)
    else:
        logger.warning("  ⚠  Y_morris_final.csv not found in: %s", results_dir)


def process_sobol_dir(results_dir: Path, conv_map: dict, overwrite: bool) -> None:
    """
    Process a *Sobol-only* SA results directory.

    Expects: sobol_stats_*.csv,  sobol_hier_*/
    """
    logger.info("=== Processing SOBOL-only results dir: %s ===", results_dir)

    for src_key, (tgt_key, _scale) in conv_map.items():

        # --- Sobol stats ---
        sobol_src = results_dir / f"sobol_stats_{src_key}.csv"
        sobol_dst = results_dir / f"sobol_stats_{tgt_key}.csv"
        if sobol_src.exists():
            copy_sobol_stats(sobol_src, sobol_dst, overwrite)
        else:
            logger.warning("  ⚠  No sobol_stats file for: %s", src_key)

        # --- Sobol hierarchical ---
        sobol_hier_src = results_dir / f"sobol_hier_{src_key}"
        sobol_hier_dst = results_dir / f"sobol_hier_{tgt_key}"
        copy_hier_sobol(sobol_hier_src, sobol_hier_dst, overwrite)


# ---------------------------------------------------------------------------
# Summary printout
# ---------------------------------------------------------------------------

def print_conversion_summary(conv_map: dict,
                              ua_diam: float, mca_diam: float) -> None:
    """Log a human-readable table of all conversions that will be applied."""
    logger.info("")
    logger.info("Conversion parameters:")
    logger.info("  UA  diameter  : %.3f cm  →  A_UA  = %.5f cm²",
                ua_diam,  _area_from_diameter(ua_diam))
    logger.info("  MCA diameter  : %.3f cm  →  A_MCA = %.5f cm²",
                mca_diam, _area_from_diameter(mca_diam))
    logger.info("")
    logger.info("%-15s  →  %-15s  scale (1/A)", "Source", "Target")
    logger.info("-" * 52)
    for src, (tgt, scale) in conv_map.items():
        logger.info("%-15s  →  %-15s  %.4f", src, tgt, scale)
    logger.info("")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--full-dir",
        default=str(here / "results_morris_then_sobol"),
        help="Path to SA results directory containing both Morris and Sobol "
             "results (default: SA/results_morris_then_sobol).",
    )
    parser.add_argument(
        "--sobol-dir",
        default=str(here / "results_sobol_only"),
        help="Path to Sobol-only SA results directory "
             "(default: SA/results_sobol_only).",
    )
    parser.add_argument(
        "--ua-diameter",
        type=float,
        default=DEFAULT_UA_DIAMETER_CM,
        metavar="D_CM",
        help=f"Assumed umbilical artery internal diameter in cm, used to compute "
             f"A_UA = π(D/2)².  Default: {DEFAULT_UA_DIAMETER_CM} cm (≈3 mm, 36 wk).",
    )
    parser.add_argument(
        "--mca-diameter",
        type=float,
        default=DEFAULT_MCA_DIAMETER_CM,
        metavar="D_CM",
        help=f"Assumed MCA internal diameter in cm, used to compute "
             f"A_MCA = π(D/2)².  Default: {DEFAULT_MCA_DIAMETER_CM} cm (≈2.5 mm, 36 wk).  "
             f"Note: MCA signal is a bilateral ICA proxy; this is an approximation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite already-converted files.  By default existing files are skipped.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    conv_map = build_conversion_map(
        ua_diameter_cm=args.ua_diameter,
        mca_diameter_cm=args.mca_diameter,
    )

    print_conversion_summary(conv_map, args.ua_diameter, args.mca_diameter)

    full_dir  = Path(args.full_dir)
    sobol_dir = Path(args.sobol_dir)

    if full_dir.is_dir():
        process_full_dir(full_dir, conv_map, args.overwrite)
    else:
        logger.warning("Full results dir not found, skipping: %s", full_dir)

    if sobol_dir.is_dir():
        process_sobol_dir(sobol_dir, conv_map, args.overwrite)
    else:
        logger.warning("Sobol-only results dir not found, skipping: %s", sobol_dir)

    logger.info("Done.  Run the dashboard to inspect the new velocity biomarkers.")


if __name__ == "__main__":
    main()
