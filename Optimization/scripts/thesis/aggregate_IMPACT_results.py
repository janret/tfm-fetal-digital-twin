"""
Aggregate and analyze optimization results for IMPACT patients.

Usage:
  python3 Optimization/aggregate_IMPACT_results.py --results-root Optimization/results \
      --clinical-file Optimization/excels/IMPACT_optimisation_patients.xlsx \
      --out-dir Optimization/aggregate_outputs

This script parses analysis_*.log files (preferred) or optimization_results.json files
found under the results folders. It extracts optimized parameter values and ratios,
some state variable stats (Min, Max, Mean) and merges with the clinical table
contained in the provided Excel file. It then produces summary CSVs and high-resolution
figures (bars with error bars, combined violin/boxplots, and scatter panels with
regression lines and Pearson R).

Dependencies: pandas, numpy, matplotlib, seaborn, scipy

The parser is defensive: if a .log file lacks expected sections it falls back to
reading the JSON files in the same folder. Exceptions are handled so one bad file
won't stop the whole aggregation.
"""
from __future__ import annotations
import re
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set(style="whitegrid")

# Friendly display names for parameters and metrics
PARAM_FRIENDLY = {
    'Amref_lv': 'Left ventricle reference area',
    'BdAoA': 'Aortic isthmus diameter',
    'Bisthm': 'Isthmus bifurcation coefficient'
}

METRIC_FRIENDLY = {
    'AORTA.Pi': 'Aorta pressure (mmHg)',
    'DA.Pi': 'Ductus arteriosus pressure (mmHg)',
    'LV.Vcav': 'LV cavity volume (mL)'
}


def find_result_folders(results_root: Path) -> List[Path]:
    folders = []
    for p in results_root.iterdir():
        if p.is_dir():
            # consider folders that contain either analysis_*.log or optimization_results.json
            if any(p.glob('analysis_*.log')) or (p / 'optimization_results.json').exists():
                folders.append(p)
    return sorted(folders)


def extract_patient_id_from_text(text: str) -> Tuple[str, str]:
    # Try to find a 'Results dir:' line or fallback to digits in filename
    m = re.search(r'Results dir:\s*(\S+)', text)
    if m:
        path = Path(m.group(1))
        stem = path.name
        pid = stem.split('_')[0]
        return pid, str(path)
    # fallback: try to find folder like /.../123_YYYY...
    m2 = re.search(r'(/[^\s]+/)?(\d{2,4})_\d{8}_?\d*', text)
    if m2:
        return m2.group(2), m2.group(0)
    return '', ''


def parse_parameter_table_from_log(lines: List[str]) -> Dict[str, Dict[str, Any]]:
    """Parse the 'Parameter values table' section in a log file.
    Returns mapping parameter -> {optimized: float, ratio: float}
    """
    out = {}
    joined = '\n'.join(lines)
    # find the section
    sec_match = re.search(r'Parameter values table:\n(.*?)\n\n', joined, re.S)
    block = ''
    if sec_match:
        block = sec_match.group(1)
    else:
        # try more tolerant: find header line and take following 60 lines
        for i, ln in enumerate(lines):
            if 'Parameter values table' in ln:
                block = '\n'.join(lines[i:i+200])
                break

    if not block:
        return out

    # each row looks like: Name  baseline optimized ratiox
    row_re = re.compile(r'^\s*(?P<name>[A-Za-z0-9_.]+)\s+(?P<baseline>[-0-9\.eENaN]+)\s+(?P<opt>[-0-9\.eENaN]+)\s+(?P<ratio>[-0-9\.eENaN]+)x', re.M)
    for m in row_re.finditer(block):
        name = m.group('name')
        try:
            opt = float(m.group('opt'))
        except Exception:
            opt = np.nan
        try:
            ratio = float(m.group('ratio'))
        except Exception:
            ratio = np.nan
        out[name] = {'optimized': opt, 'ratio': ratio}
    return out


def parse_plotted_waveform_stats(lines: List[str]) -> Dict[str, Dict[str, float]]:
    """Parse the 'Plotted waveform stats' table and return requested metrics.
    Returns mapping metric -> {min, max, mean}
    """
    out = {}
    joined = '\n'.join(lines)
    sec_match = re.search(r'Plotted waveform stats.*?:\n(.*?)\n\n', joined, re.S)
    block = ''
    if sec_match:
        block = sec_match.group(1)
    else:
        # fallback find the header and take next 200 lines
        for i, ln in enumerate(lines):
            if 'Plotted waveform stats' in ln:
                block = '\n'.join(lines[i:i+400])
                break

    if not block:
        # try to find the table header directly
        for i, ln in enumerate(lines):
            if re.search(r'^\s*Metric\s+Min\s+Max\s+Mean', ln):
                block = '\n'.join(lines[i:i+400])
                break

    if not block:
        return out

    row_re = re.compile(r'^\s*(?P<metric>[A-Za-z0-9_.]+)\s+(?P<min>[-0-9\.eENaN]+)\s+(?P<max>[-0-9\.eENaN]+)\s+(?P<mean>[-0-9\.eENaN]+)', re.M)
    for m in row_re.finditer(block):
        metric = m.group('metric')
        try:
            mn = float(m.group('min'))
        except Exception:
            mn = np.nan
        try:
            mx = float(m.group('max'))
        except Exception:
            mx = np.nan
        try:
            mean = float(m.group('mean'))
        except Exception:
            mean = np.nan
        out[metric] = {'min': mn, 'max': mx, 'mean': mean}
    return out


def parse_analysis_log(path: Path) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Dict[str, float]]]:
    text = path.read_text(errors='ignore')
    pid, resdir = extract_patient_id_from_text(text)
    lines = text.splitlines()
    params = parse_parameter_table_from_log(lines)
    stats = parse_plotted_waveform_stats(lines)
    return pid, params, stats


def parse_optimization_json(folder: Path) -> Tuple[str, Dict[str, Dict[str, Any]], Dict[str, Dict[str, float]]]:
    jpath = folder / 'optimization_results.json'
    if not jpath.exists():
        return '', {}, {}
    try:
        j = json.loads(jpath.read_text())
    except Exception:
        # some json files may have NaN unquoted; use pandas to read
        j = pd.read_json(jpath, typ='series', convert_dates=False)

    pid = ''
    try:
        pid = str(j.get('patient', {}).get('study_id', ''))
    except Exception:
        pid = ''

    params = {}
    stats = {}

    # parameter_ratios and optimized.parameters structure
    try:
        param_ratios = j.get('optimized', {}).get('parameter_ratios', {}) or j.get('parameter_ratios', {})
        optimized = j.get('optimized', {}).get('parameters', {}) or j.get('optimized', {}).get('parameters_effective_for_simulation', {})
        # param names may be 'Parameters.X'
        for full, ratio in (param_ratios or {}).items():
            name = full.split('.')[-1]
            optval = np.nan
            if optimized:
                optval = optimized.get(full, optimized.get('Parameters.' + name, np.nan))
            params[name] = {'optimized': optval, 'ratio': float(ratio) if ratio is not None else np.nan}
    except Exception:
        pass

    # try to extract some pressure/volume means from outputs
    try:
        outputs = j.get('optimized', {}).get('outputs_with_velocity', {}) or j.get('optimized', {}).get('outputs_raw', {}) or {}
        # map conventional metric names to our expected keys
        mapping = {
            'AORTA.Pi': ['PI_AoV', 'AORTA.Pi'],
            'DA.Pi': ['PI_DA', 'DA.Pi'],
            'LV.Pi': ['PI_MV', 'LV.Pi'],
            'LV.Vcav': ['SV_LV', 'LV.Vcav']
        }
        for key, candidates in mapping.items():
            for c in candidates:
                if c in outputs:
                    # store mean as 'mean'
                    stats[key] = {'min': np.nan, 'max': np.nan, 'mean': float(outputs[c])}
                    break
    except Exception:
        pass

    return pid, params, stats


def aggregate(results_root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    folders = find_result_folders(results_root)
    rows_params = []
    rows_stats = []

    for folder in folders:
        # prefer analysis_*.log
        log_files = list(folder.glob('analysis_*.log'))
        pid = ''
        params = {}
        stats = {}
        if log_files:
            for lf in log_files:
                try:
                    pid, params, stats = parse_analysis_log(lf)
                    if pid:
                        break
                except Exception:
                    continue
        # fallback to JSON
        if not params:
            try:
                pid_j, params_j, stats_j = parse_optimization_json(folder)
                if not pid:
                    pid = pid_j
                # merge
                params.update(params_j)
                for k, v in stats_j.items():
                    stats.setdefault(k, v)
            except Exception:
                pass

        if not pid:
            # try to infer from folder name
            pid = folder.name.split('_')[0]

        for pname, val in params.items():
            rows_params.append({'patient': pid, 'parameter': pname, 'optimized': val.get('optimized', np.nan), 'ratio': val.get('ratio', np.nan)})
        for metric, vv in stats.items():
            rows_stats.append({'patient': pid, 'metric': metric, 'min': vv.get('min', np.nan), 'max': vv.get('max', np.nan), 'mean': vv.get('mean', np.nan)})

    df_params = pd.DataFrame(rows_params)
    df_stats = pd.DataFrame(rows_stats)
    return df_params, df_stats


def merge_with_clinical(df_params: pd.DataFrame, df_stats: pd.DataFrame, clinical_file: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Read clinical file (excel or csv). Expect column 'Cod' for patient id and 'EG_ecoIMPACT'
    if clinical_file.suffix.lower() in ('.xls', '.xlsx'):
        clinical = pd.read_excel(clinical_file)
    else:
        clinical = pd.read_csv(clinical_file)

    # Ensure Cod is string for matching
    clinical['Cod'] = clinical['Cod'].astype(str)
    df_params['patient'] = df_params['patient'].astype(str)
    df_stats['patient'] = df_stats['patient'].astype(str)

    # join params and stats to clinical
    df_params_full = df_params.merge(clinical, left_on='patient', right_on='Cod', how='left')
    df_stats_full = df_stats.merge(clinical, left_on='patient', right_on='Cod', how='left')
    return clinical, df_params_full, df_stats_full


def parameter_ratio_summary(df_params: pd.DataFrame) -> pd.DataFrame:
    grp = df_params.groupby('parameter')['ratio']
    summary = grp.agg(['mean', 'std', 'count']).rename(columns={'mean': 'mean_ratio', 'std': 'sd', 'count': 'n'})
    summary['cv'] = summary['sd'] / summary['mean_ratio']
    return summary.reset_index()


def state_var_summary(df_stats: pd.DataFrame) -> pd.DataFrame:
    # compute mean of 'mean' across patients for each metric
    grp = df_stats.groupby('metric')['mean']
    summary = grp.agg(['mean', 'std', 'count']).rename(columns={'mean': 'mean_of_means', 'std': 'sd', 'count': 'n'})
    summary['cv'] = summary['sd'] / summary['mean_of_means']
    return summary.reset_index()


def pearson_correlations(df_params_full: pd.DataFrame, clinical: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    rows = []
    for param in keys:
        sub = df_params_full[df_params_full['parameter'] == param]
        # dropna for EG and optimized
        sub = sub.dropna(subset=['EG_ecoIMPACT', 'optimized'])
        if len(sub) < 2:
            rows.append({'parameter': param, 'pearson_r': np.nan, 'pvalue': np.nan, 'n': len(sub)})
            continue
        r, p = stats.pearsonr(sub['EG_ecoIMPACT'].astype(float), sub['optimized'].astype(float))
        rows.append({'parameter': param, 'pearson_r': float(r), 'pvalue': float(p), 'n': len(sub)})
    return pd.DataFrame(rows)


def plot_parameter_ratios_bar(summary: pd.DataFrame, outpath: Path):
    # Use matplotlib directly to draw horizontal bars with error bars (sd)
    if summary.empty:
        return
    df_sorted = summary.sort_values('mean_ratio', ascending=True)
    y = np.arange(len(df_sorted))
    means = df_sorted['mean_ratio'].values
    sds = df_sorted['sd'].fillna(0).values
    labels = df_sorted['parameter'].values

    fig, ax = plt.subplots(figsize=(10, max(4, 0.25 * len(summary))))
    ax.barh(y, means, xerr=sds, align='center', color=sns.color_palette('vlag', len(means)))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axvline(1.0, color='k', linestyle='--')
    ax.set_xlabel('Mean Ratio (optimized / baseline)')
    ax.set_ylabel('Parameter')
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def plot_pressures_violin(df_stats_full: pd.DataFrame, outpath: Path):
    # metrics of interest
    metrics = ['AORTA.Pi', 'DA.Pi', 'LV.Vcav']
    df = df_stats_full[df_stats_full['metric'].isin(metrics)][['patient', 'metric', 'mean']].dropna()
    if df.empty:
        return
    df_long = df.copy()
    # replace metric labels with friendly names including units when available
    df_long['metric_label'] = df_long['metric'].map(METRIC_FRIENDLY).fillna(df_long['metric'])
    df_long['metric_label'] = df_long['metric_label'].astype(str)
    plt.figure(figsize=(8, 6))
    ax = sns.violinplot(x='metric_label', y='mean', data=df_long, inner='box', palette='pastel')
    ax.set_xlabel('Metric')
    ax.set_ylabel('Value')
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_eg_scatter_panels(df_params_full: pd.DataFrame, clinical: pd.DataFrame, keys: List[str], outpath: Path):
    n = len(keys)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for idx, param in enumerate(keys):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]
        sub = df_params_full[df_params_full['parameter'] == param].dropna(subset=['EG_ecoIMPACT', 'optimized'])
        if sub.empty:
            title = PARAM_FRIENDLY.get(param, param)
            ax.set_title(f'{title} (no data)')
            continue
        sns.regplot(x='EG_ecoIMPACT', y='optimized', data=sub, ax=ax, scatter_kws={'s': 50})
        try:
            rcoef, pval = stats.pearsonr(sub['EG_ecoIMPACT'].astype(float), sub['optimized'].astype(float))
        except Exception:
            rcoef, pval = np.nan, np.nan
        title = PARAM_FRIENDLY.get(param, param)
        # include both r and p-value in the title
        if np.isfinite(rcoef) and np.isfinite(pval):
            ax.set_title(f'{title} (r={rcoef:.2f}, p={pval:.3f})')
        else:
            ax.set_title(f'{title} (r=n/a, p=n/a)')
        ax.set_xlabel('Gestational Age (weeks)')
        # y label: if we have a friendly metric/unit for this parameter, show it; otherwise generic
        ax.set_ylabel('Optimized value')
    # hide unused axes
    for idx in range(n, rows * cols):
        r = idx // cols
        c = idx % cols
        axes[r][c].axis('off')
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=300)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-root', type=Path, required=True)
    p.add_argument('--clinical-file', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=Path('Optimization/aggregate_outputs'))
    args = p.parse_args()

    outdir = args.out_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print('Scanning results in', args.results_root)
    df_params, df_stats = aggregate(args.results_root)

    clinical, df_params_full, df_stats_full = merge_with_clinical(df_params, df_stats, args.clinical_file)

    # summaries
    param_summary = parameter_ratio_summary(df_params)
    state_summary = state_var_summary(df_stats)

    param_summary.to_csv(outdir / 'parameter_ratios_summary.csv', index=False)
    state_summary.to_csv(outdir / 'state_vars_summary.csv', index=False)

    # correlations for selected geom params
    geom_keys = ['Amref_lv', 'BdAoA', 'Bisthm']
    corr_df = pearson_correlations(df_params_full, clinical, geom_keys)
    corr_df.to_csv(outdir / 'pearson_correlations.csv', index=False)

    # plots
    plot_parameter_ratios_bar(param_summary, outdir / 'parameter_ratios_bar.png')
    plot_pressures_violin(df_stats_full, outdir / 'pressures_violin.png')
    plot_eg_scatter_panels(df_params_full, clinical, geom_keys, outdir / 'eg_scatter_panels.png')

    # Save merged tables
    df_params_full.to_csv(outdir / 'params_merged_clinical.csv', index=False)
    df_stats_full.to_csv(outdir / 'stats_merged_clinical.csv', index=False)

    print('Outputs written to', outdir)


if __name__ == '__main__':
    main()
