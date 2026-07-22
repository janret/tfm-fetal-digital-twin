#!/usr/bin/env python3
"""Carga resultados Sobol y genera gráficos estáticos e interactivos.

Usage:
  python SA/plot_sobol.py --results-dir SA/results_morris_then_sobol --outdir figures

Genera:
  - barras ordenadas para `S1` y `ST` (PNG)
  - heatmap de top-N parámetros por `ST` (PNG)
  - un HTML interactivo con barras Plotly (S1 vs ST)
"""
import argparse
import os
from pathlib import Path
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go


def load_sobol_stats(path):
    """Carga archivos sobol_stats_*.csv desde `path` y devuelve dict{name:df}."""
    files = glob.glob(os.path.join(path, "sobol_stats_*.csv"))
    results = {}
    for f in files:
        name = Path(f).stem.replace('sobol_stats_', '')
        df = pd.read_csv(f, index_col=0)
        # si la tabla tiene columna 'Parameter' (hier) la movemos
        if 'Parameter' in df.columns:
            df = df.set_index('Parameter')
        results[name] = df
    return results


def load_hierarchical(path):
    """Carga carpetas sobol_hier_* y devuelve dataframes de level1 si existen."""
    pattern = os.path.join(path, 'sobol_hier_*', 'level1_parameters.csv')
    dfs = {}
    for f in glob.glob(pattern):
        key = Path(f).parent.name.replace('sobol_hier_', '')
        df = pd.read_csv(f)
        dfs[key] = df
    return dfs


def plot_bars(df, col, title, outpath, top_n=None):
    s = df[col].copy()
    s = s.sort_values(ascending=False)
    if top_n:
        s = s.iloc[:top_n]
    plt.figure(figsize=(8, max(4, len(s) * 0.15)))
    sns.barplot(x=s.values, y=s.index, palette='viridis')
    plt.xlabel(col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def plot_heatmap_top(df, col, outpath, top_n=30):
    s = df[col].abs().sort_values(ascending=False).iloc[:top_n]
    sub = df.loc[s.index]
    # heatmap of S1 and ST
    mat = sub[[ 'S1', 'ST']].fillna(0)
    plt.figure(figsize=(6, max(4, len(mat) * 0.15)))
    sns.heatmap(mat, annot=False, cmap='RdYlBu_r')
    plt.title(f'Top {top_n} parameters by |{col}|')
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def save_interactive_bar(df, outpath, name):
    df2 = df.copy()
    if 'Parameter' in df2.columns:
        df2 = df2.set_index('Parameter')
    df2 = df2.sort_values('S1', ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(name='S1', x=df2.index, y=df2['S1']))
    fig.add_trace(go.Bar(name='ST', x=df2.index, y=df2['ST']))
    fig.update_layout(barmode='group', title=f'Sobol indices ({name})', xaxis={'tickangle':-45})
    fig.write_html(outpath)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', default='SA/results_morris_then_sobol')
    p.add_argument('--outdir', default='figures')
    p.add_argument('--top-n', type=int, default=30)
    args = p.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    stats = load_sobol_stats(args.results_dir)
    hier = load_hierarchical(args.results_dir)

    # Para cada conjunto sobol_stats_*.csv generar gráficos
    for name, df in stats.items():
        base = out / f'sobol_{name}'
        plot_bars(df, 'S1', f'{name} - S1', str(base) + '_S1.png', top_n=args.top_n)
        plot_bars(df, 'ST', f'{name} - ST', str(base) + '_ST.png', top_n=args.top_n)
        plot_heatmap_top(df, 'ST', str(base) + '_heatmap.png', top_n=args.top_n)
        save_interactive_bar(df, str(base) + '_interactive.html', name)

    # Para jerarquías, generar gráficos agrupados por Group/Subgroup
    for key, df in hier.items():
        # espera columnas: Parameter, Group, Subgroup, S1, ST
        base = out / f'sobol_hier_{key}'
        base.mkdir(exist_ok=True)
        try:
            # barras por Group sum(ST)
            grp = df.groupby('Group')['ST'].sum().sort_values(ascending=False)
            plt.figure(figsize=(8, max(4, len(grp) * 0.3)))
            sns.barplot(x=grp.values, y=grp.index, palette='magma')
            plt.title(f'{key} - ST by Group')
            plt.tight_layout()
            plt.savefig(base / 'ST_by_group.png')
            plt.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
