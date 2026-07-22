#!/usr/bin/env python3
"""Interactive Sensitivity Analysis Dashboard for the Fetal Cardiovascular Model.

Launch:
    python SA/dashboard.py [--full-dir <path>] [--sobol-dir <path>] [--port 8050]

Tabs
----
Global / cross-metric views:
  🌐 Global Ranking     — top-N parameters averaged over all 45 outputs (click a bar to cross-filter)
  🗺️  Parameter Heatmap — ST heat-map: top-N parameters x all outputs (columns grouped A→D)
  🏥 Hero Metrics       — tornado charts for key clinical markers (CPR, MPI, DV PIv, AI_IFI)

Per-metric views (select a clinical output):
  📊 Anatomical Groups  — ST_mean per cardiovascular system
  🔬 Sub-groups         — ST_mean per subgroup labelled "System — Subgroup"
  🏆 Top Parameters     — tornado chart S1 + interactions (with ST=0.05 threshold line)
  📈 Phase Portrait     — scatter of numerator-ST vs denominator-ST for ratio metrics
  🔁 Morris Analysis    — mu* vs sigma scatter (with mu*=0.05 threshold line)
  ⚖️  Full vs Sobol-only — group-level comparison
"""

import argparse
import glob
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure SA/ is on sys.path so clinical_metrics can always be found
# whether this file is run as a script or imported as a module.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import dash
import io
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html

from clinical_metrics import (
    METRIC_INFO,
    CATEGORY_ORDER,
    CLINICAL_GROUPS,
    METRIC_CLINICAL_GROUP,
    CLINICAL_GROUP_ORDER,
    HERO_METRICS,
    RATIO_PORTRAITS,
    GROUP_COLORS,
)
# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_sobol_stats(results_dir: str) -> dict:
    out = {}
    for f in glob.glob(os.path.join(results_dir, "sobol_stats_*.csv")):
        name = Path(f).stem.replace("sobol_stats_", "")
        df = pd.read_csv(f, index_col=0)
        if "Parameter" in df.columns:
            df = df.set_index("Parameter")
        df.index = df.index.str.replace("Parameters.", "", regex=False)
        out[name] = df
    return out


def load_morris_stats(results_dir: str) -> dict:
    out = {}
    for f in glob.glob(os.path.join(results_dir, "morris_stats_*.csv")):
        name = Path(f).stem.replace("morris_stats_", "")
        df = pd.read_csv(f)
        if "Parameter" in df.columns:
            df = df.rename(columns={"Parameter": "param"}).set_index("param")
        df.index = df.index.str.replace("Parameters.", "", regex=False)
        out[name] = df
    return out


def load_hier(results_dir: str, level: str) -> dict:
    fname = {"groups": "level3_groups.csv",
             "subgroups": "level2_subgroups.csv"}[level]
    out = {}
    for f in glob.glob(os.path.join(results_dir, "sobol_hier_*", fname)):
        key = Path(f).parent.name.replace("sobol_hier_", "")
        out[key] = pd.read_csv(f)
    return out


def build_param_info(results_dir: str) -> dict:
    files = glob.glob(os.path.join(results_dir, "sobol_hier_*/level1_parameters.csv"))
    if not files:
        return {}
    df = pd.read_csv(files[0])
    info = {}
    for _, row in df.iterrows():
        p = row["Parameter"].replace("Parameters.", "")
        info[p] = {"group": row["Group"], "subgroup": row["Subgroup"]}
    return info


def build_global_df(sobol_full: dict, param_info: dict) -> pd.DataFrame:
    st_dict = {m: df["ST"] for m, df in sobol_full.items() if "ST" in df.columns}
    if not st_dict:
        return pd.DataFrame()
    combined = pd.DataFrame(st_dict)
    mean_st = combined.mean(axis=1).rename("mean_ST")
    res = mean_st.reset_index().rename(columns={"index": "param"})
    res["group"]    = res["param"].map(lambda p: param_info.get(p, {}).get("group", "Unknown"))
    res["subgroup"] = res["param"].map(lambda p: param_info.get(p, {}).get("subgroup", ""))
    return res.sort_values("mean_ST", ascending=False).reset_index(drop=True)


def build_st_matrix(sobol_full: dict, param_info: dict, top_n: int = 25) -> pd.DataFrame:
    global_df = build_global_df(sobol_full, param_info)
    top_params = global_df.head(top_n)["param"].tolist()
    st_dict = {m: df["ST"].reindex(top_params)
               for m, df in sobol_full.items() if "ST" in df.columns}
    return pd.DataFrame(st_dict, index=top_params).fillna(0)



# ---------------------------------------------------------------------------
# Figures -- per-metric
# ---------------------------------------------------------------------------

def fig_group_bar(df_groups: pd.DataFrame, metric: str) -> go.Figure:
    df = df_groups.sort_values("ST_mean", ascending=True)
    colors = [GROUP_COLORS.get(g, "#9e9e9e") for g in df["Group"]]
    fig = go.Figure(go.Bar(
        x=df["ST_mean"],
        y=df["Group"],
        orientation="h",
        error_x=dict(type="data",
                     array=df.get("ST_std", pd.Series([0]*len(df))).fillna(0).tolist()),
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>ST mean: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"Anatomical system sensitivity - {metric}", font_size=14),
        xaxis_title="Mean Total-order Sobol Index (ST)",
        height=max(320, len(df)*30),
        margin=dict(l=180, r=20, t=50, b=50),
        plot_bgcolor="#f9f9f9",
    )
    return fig


def fig_subgroup_bar(df_sub: pd.DataFrame, metric: str) -> go.Figure:
    """
    Subgroup bar chart with labels formatted as 'System - Subgroup'
    so each bar is self-explanatory without a legend lookup.
    """
    df = df_sub.copy()
    groups_col = df.get("Group", pd.Series([""] * len(df)))
    df["label"] = [
        f"{g.strip()} - {s.strip()}" if g else s
        for g, s in zip(groups_col, df["Subgroup"])
    ]
    df = df.sort_values("ST_mean", ascending=True)
    colors = [GROUP_COLORS.get(g, "#9e9e9e")
              for g in df.get("Group", pd.Series([""] * len(df)))]

    fig = go.Figure(go.Bar(
        x=df["ST_mean"],
        y=df["label"],
        orientation="h",
        error_x=dict(type="data",
                     array=df.get("ST_std", pd.Series([0]*len(df))).fillna(0).tolist()),
        marker_color=colors,
        customdata=df[["Group", "Subgroup"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "ST mean: %{x:.4f}<br>"
            "System: %{customdata[0]}<br>"
            "Sub-group: %{customdata[1]}<extra></extra>"
        ),
    ))
    # Invisible legend entries for group colours
    seen = []
    for g, c in GROUP_COLORS.items():
        if g in df["Group"].values and g not in seen:
            fig.add_trace(go.Bar(x=[None], y=[None], name=g,
                                 marker_color=c, showlegend=True))
            seen.append(g)
    fig.update_layout(
        barmode="relative",
        title=dict(text=f"Sub-group sensitivity - {metric}", font_size=14),
        xaxis_title="Mean Total-order Sobol Index (ST)",
        legend=dict(title="System", font_size=10),
        height=max(380, len(df)*26),
        margin=dict(l=260, r=160, t=50, b=50),
        plot_bgcolor="#f9f9f9",
    )
    return fig


def fig_tornado(df_sobol: pd.DataFrame, metric: str, top_n: int = 20) -> go.Figure:
    df = df_sobol.copy()
    df.index = df.index.str.replace("Parameters.", "", regex=False)
    df = df[df["ST"] > 0].nlargest(top_n, "ST").sort_values("ST", ascending=True)

    s1          = df["S1"].clip(lower=0)
    interaction = (df["ST"] - s1).clip(lower=0)
    s1_conf     = df.get("S1_conf", pd.Series([0]*len(df), index=df.index)).fillna(0)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="First-order S1 (direct effect)",
        x=s1.values, y=df.index, orientation="h",
        error_x=dict(type="data", array=s1_conf.values),
        marker_color="#1565c0",
        hovertemplate="<b>%{y}</b><br>S1: %{x:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Interaction (ST - S1)",
        x=interaction.values, y=df.index, orientation="h",
        marker_color="#ef9a9a",
        hovertemplate="<b>%{y}</b><br>Interaction: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        barmode="stack",
        title=dict(text=f"Top-{top_n} parameters - {metric}", font_size=14),
        xaxis_title="Sobol Index (S1 = direct; ST-S1 = interactions)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=max(380, len(df)*26),
        margin=dict(l=170, r=20, t=70, b=50),
        plot_bgcolor="#f9f9f9",
    )
    # Significance threshold: parameters with ST > 0.05 are generally considered influential
    fig.add_vline(
        x=0.05, line_dash="dash", line_color="#b0b0b0", line_width=1,
        annotation_text="ST = 0.05", annotation_position="top",
        annotation_font=dict(size=9, color="#888"),
    )
    return fig


def fig_morris_scatter(df_morris: pd.DataFrame, metric: str, top_n: int = 30) -> go.Figure:
    df = df_morris.copy()
    df.index = df.index.str.replace("Parameters.", "", regex=False)
    df = df[df["mu_star"] > 0].nlargest(top_n, "mu_star")

    fig = go.Figure(go.Scatter(
        x=df["mu_star"], y=df["sigma"],
        mode="markers+text", text=df.index, textposition="top center",
        marker=dict(size=9, color=df["mu_star"], colorscale="Viridis",
                    showscale=True, colorbar=dict(title="mu*")),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "mu* (importance): %{x:.3f}<br>"
            "sigma (interactions): %{y:.3f}<extra></extra>"
        ),
    ))
    max_val = max(df["mu_star"].max(), df["sigma"].max()) * 1.1
    fig.add_shape(type="line", x0=0, x1=max_val, y0=0, y1=max_val,
                  line=dict(color="grey", dash="dash"))
    fig.update_layout(
        title=dict(text=f"Morris: Importance vs Interactions - {metric}", font_size=14),
        xaxis_title="mu* (mean absolute elementary effect - importance)",
        yaxis_title="sigma (std of elementary effects - nonlinearity/interactions)",
        height=520,
        plot_bgcolor="#f9f9f9",
        margin=dict(l=60, r=20, t=60, b=60),
        annotations=[dict(
            x=max_val*0.82, y=max_val*0.82,
            text="sigma = mu* line<br>(linear, no interactions)",
            showarrow=False, font=dict(size=9, color="grey"), xanchor="right",
        )],
    )
    # Significance threshold: mu* > 0.05 generally considered non-negligible influence
    fig.add_vline(
        x=0.05, line_dash="dash", line_color="#ff8f00", line_width=1,
        annotation_text="μ* = 0.05", annotation_position="top right",
        annotation_font=dict(size=9, color="#ff8f00"),
    )
    return fig


def fig_comparison_groups(df_full: pd.DataFrame, df_sobol: pd.DataFrame,
                           metric: str) -> go.Figure:
    merged = df_full.set_index("Group")[["ST_mean"]].rename(columns={"ST_mean": "Full"})
    if df_sobol is not None and len(df_sobol) > 0:
        merged = merged.join(
            df_sobol.set_index("Group")[["ST_mean"]].rename(columns={"ST_mean": "Sobol-only"}),
            how="outer",
        )
    merged = merged.fillna(0).sort_values("Full", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Full (Sobol+Morris)", x=merged["Full"],
                         y=merged.index, orientation="h", marker_color="#1565c0"))
    if "Sobol-only" in merged.columns:
        fig.add_trace(go.Bar(name="Sobol-only", x=merged["Sobol-only"],
                             y=merged.index, orientation="h", marker_color="#ef9a9a"))
    fig.update_layout(
        barmode="group",
        title=dict(text=f"Full vs Sobol-only - group ST - {metric}", font_size=14),
        xaxis_title="Mean Total-order Sobol Index (ST)",
        height=max(320, len(merged)*32),
        margin=dict(l=180, r=20, t=60, b=50),
        plot_bgcolor="#f9f9f9",
    )
    return fig


# ---------------------------------------------------------------------------
# Figures -- global
# ---------------------------------------------------------------------------

def fig_global_ranking(global_df: pd.DataFrame, top_n: int = 30) -> go.Figure:
    df = global_df.head(top_n).sort_values("mean_ST", ascending=True)
    colors = [GROUP_COLORS.get(g, "#9e9e9e") for g in df["group"]]
    labels = [f"{p}  [{g}]" if g else p for p, g in zip(df["param"], df["group"])]
    fig = go.Figure(go.Bar(
        x=df["mean_ST"], y=labels, orientation="h",
        marker_color=colors,
        # Store raw param name as first customdata column so click callbacks can extract it
        customdata=df[["param", "group", "subgroup"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Mean ST (all outputs): %{x:.4f}<br>"
            "System: %{customdata[1]}<br>"
            "Sub-group: %{customdata[2]}<br>"
            "<i>Click bar to explore this parameter</i><extra></extra>"
        ),
    ))
    seen = []
    for g, c in GROUP_COLORS.items():
        if g in df["group"].values and g not in seen:
            fig.add_trace(go.Bar(x=[None], y=[None], name=g,
                                 marker_color=c, showlegend=True))
            seen.append(g)
    fig.update_layout(
        barmode="relative",
        title=dict(text=f"Global parameter importance - top {top_n} (mean ST across all outputs)",
                   font_size=14),
        xaxis_title="Mean Total-order Sobol Index (averaged across all 45 outputs)",
        legend=dict(title="System", font_size=10, x=1.01, y=1, xanchor="left"),
        height=max(420, len(df)*26),
        margin=dict(l=280, r=160, t=60, b=50),
        plot_bgcolor="#f9f9f9",
    )
    return fig


def fig_global_group_bar(global_df: pd.DataFrame) -> go.Figure:
    grp = (
        global_df.groupby("group")["mean_ST"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "total_ST", "count": "n_params"})
        .sort_values("total_ST", ascending=True)
    )
    colors = [GROUP_COLORS.get(g, "#9e9e9e") for g in grp.index]
    fig = go.Figure(go.Bar(
        x=grp["total_ST"], y=grp.index, orientation="h",
        marker_color=colors,
        text=[f"n={n}" for n in grp["n_params"]],
        textposition="outside",
        hovertemplate=(
            "System: <b>%{y}</b><br>"
            "Total ST contribution: %{x:.4f}<br>"
            "(<i>sum of mean-ST across all params in group, all 45 outputs</i>)<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=dict(text="System importance (total ST contribution, all outputs)", font_size=14),
        xaxis_title="Total ST contribution (sum over parameters, 45 outputs)",
        height=max(320, len(grp)*30),
        margin=dict(l=180, r=60, t=60, b=50),
        plot_bgcolor="#f9f9f9",
    )
    return fig


def fig_param_heatmap(st_matrix: pd.DataFrame, param_info: dict) -> go.Figure:
    # Sort columns by clinical group order (A→D), then alphabetically within each group
    def _col_sort_key(col):
        grp = METRIC_CLINICAL_GROUP.get(col, "Z")
        return (grp, col)

    ordered_cols = sorted(st_matrix.columns, key=_col_sort_key)
    # Sort rows by anatomical parameter group, then by mean ST (descending) within each group
    mean_st_per_param = st_matrix.mean(axis=1)
    def _row_sort_key(param):
        grp = param_info.get(param, {}).get("group", "ZZ")
        return (grp, -float(mean_st_per_param.get(param, 0)))
    ordered_rows = sorted(st_matrix.index, key=_row_sort_key)
    st_ordered = st_matrix.loc[ordered_rows, ordered_cols]

    col_labels = []
    col_group_labels = []
    for c in ordered_cols:
        info = METRIC_INFO.get(c, {})
        lbl = info.get("heatmap_label", c)
        col_labels.append(lbl)
        grp_key = METRIC_CLINICAL_GROUP.get(c, "")
        grp_short = CLINICAL_GROUPS.get(grp_key, {}).get("short", grp_key)
        col_group_labels.append(grp_short)

    row_labels = [
        f"{p} [{param_info.get(p, {}).get('subgroup', '')}]"
        for p in ordered_rows
    ]

    fig = go.Figure(go.Heatmap(
        z=st_ordered.values,
        x=col_labels,
        y=row_labels,
        colorscale="Reds",
        colorbar=dict(title="ST"),
        customdata=[[col_group_labels[j] for j in range(len(ordered_cols))]
                    for _ in range(len(ordered_rows))],
        hovertemplate=(
            "Parameter: <b>%{y}</b><br>"
            "Output: <b>%{x}</b><br>"
            "Clinical group: <b>%{customdata}</b><br>"
            "ST: %{z:.4f}<extra></extra>"
        ),
        zmin=0,
    ))

    # Vertical shapes to separate clinical output groups (columns)
    prev_grp = None
    col_shape_xpos = []
    for i, c in enumerate(ordered_cols):
        grp = METRIC_CLINICAL_GROUP.get(c, "Z")
        if grp != prev_grp and prev_grp is not None:
            col_shape_xpos.append(i - 0.5)
        prev_grp = grp

    shapes = [
        dict(type="line", x0=x, x1=x, y0=-0.5, y1=len(ordered_rows) - 0.5,
             line=dict(color="black", width=3))
        for x in col_shape_xpos
    ]

    # Horizontal shapes to separate anatomical parameter groups (rows)
    prev_pgrp = None
    for i, p in enumerate(ordered_rows):
        pgrp = param_info.get(p, {}).get("group", "")
        if pgrp != prev_pgrp and prev_pgrp is not None:
            y_pos = i - 0.5
            shapes.append(dict(
                type="line", x0=-0.5, x1=len(ordered_cols) - 0.5,
                y0=y_pos, y1=y_pos,
                line=dict(color="black", width=3),
            ))
        prev_pgrp = pgrp

    # Border rectangle
    shapes.append(dict(
        type="rect",
        x0=-0.5, x1=len(ordered_cols) - 0.5,
        y0=-0.5, y1=len(ordered_rows) - 0.5,
        line=dict(color="black", width=3),
        fillcolor="rgba(0,0,0,0)",
    ))

    # Column group annotations (A-D labels above each column band)
    grp_annots = []
    start_idx = 0
    prev_grp = None
    for i, c in enumerate(ordered_cols):
        grp = METRIC_CLINICAL_GROUP.get(c, "Z")
        if grp != prev_grp:
            if prev_grp is not None:
                mid = (start_idx + i - 1) / 2
                grp_color = CLINICAL_GROUPS.get(prev_grp, {}).get("color", "#555")
                grp_annots.append(dict(
                    x=mid,
                    y=1.09, yref="paper", xref="x",
                    text=f"<b>{CLINICAL_GROUPS.get(prev_grp, {}).get('short', prev_grp)}</b>",
                    showarrow=False,
                    font=dict(size=10, color="white"),
                    xanchor="center",
                    bgcolor=grp_color,
                    borderpad=3,
                ))
            start_idx = i
            prev_grp = grp
    if prev_grp:
        mid = (start_idx + len(ordered_cols) - 1) / 2
        grp_color = CLINICAL_GROUPS.get(prev_grp, {}).get("color", "#555")
        grp_annots.append(dict(
            x=mid,
            y=1.09, yref="paper", xref="x",
            text=CLINICAL_GROUPS.get(prev_grp, {}).get("short", prev_grp),
            showarrow=False,
            font=dict(size=10, color="white"),
            xanchor="center",
            bgcolor=grp_color,
            borderpad=3,
        ))

    # Row group annotations: one label per anatomical group band on the left margin
    pgrp_annots = []
    start_row = 0
    prev_pgrp = None
    for i, p in enumerate(ordered_rows):
        pgrp = param_info.get(p, {}).get("group", "")
        if pgrp != prev_pgrp:
            if prev_pgrp is not None:
                mid_row = (start_row + i - 1) / 2
                pgrp_annots.append(dict(
                    x=-0.5, xref="x",
                    y=mid_row, yref="y",
                    text=f"<b>{prev_pgrp}</b>",
                    showarrow=False,
                    font=dict(size=8, color="#333"),
                    xanchor="right",
                    align="right",
                ))
            start_row = i
            prev_pgrp = pgrp
    if prev_pgrp and len(ordered_rows) > 0:
        mid_row = (start_row + len(ordered_rows) - 1) / 2
        pgrp_annots.append(dict(
            x=-0.5, xref="x",
            y=mid_row, yref="y",
            text=f"<b>{prev_pgrp}</b>",
            showarrow=False,
            font=dict(size=8, color="#333"),
            xanchor="right",
            align="right",
        ))

    fig.update_layout(
        title=dict(text="Parameter sensitivity heatmap: ST across all output metrics (grouped A→D)",
                   font_size=14),
        xaxis=dict(tickangle=-45, tickfont_size=9),
        yaxis=dict(tickfont_size=9),
        height=max(500, len(st_ordered) * 22),
        margin=dict(l=260, r=60, t=100, b=160),
        shapes=shapes,
        annotations=grp_annots + pgrp_annots,
    )
    return fig


def fig_hero_metrics(sobol_full: dict, param_info: dict,
                     hero_list: list, top_n: int = 10) -> go.Figure:
    """Side-by-side tornado charts for the key clinical 'hero' metrics."""
    available = [m for m in hero_list if m in sobol_full]
    if not available:
        return go.Figure()

    from plotly.subplots import make_subplots
    ncols = min(3, len(available))
    nrows = (len(available) + ncols - 1) // ncols
    subplot_titles = [METRIC_INFO.get(m, {}).get("label", m) for m in available]

    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=subplot_titles,
                        shared_xaxes=False)

    for idx, metric in enumerate(available):
        row = idx // ncols + 1
        col = idx % ncols + 1
        df = sobol_full[metric].copy()
        df.index = df.index.str.replace("Parameters.", "", regex=False)
        df = df[df["ST"] > 0].nlargest(top_n, "ST").sort_values("ST", ascending=True)
        s1 = df["S1"].clip(lower=0)
        interaction = (df["ST"] - s1).clip(lower=0)
        bar_colors = [
            GROUP_COLORS.get(param_info.get(p, {}).get("group", ""), "#1565c0")
            for p in df.index
        ]
        grp_key = METRIC_CLINICAL_GROUP.get(metric, "")
        grp_color = CLINICAL_GROUPS.get(grp_key, {}).get("color", "#555")
        fig.add_trace(go.Bar(
            name=f"S1 ({metric})", legendgroup=metric,
            x=s1.values, y=df.index, orientation="h",
            marker_color=bar_colors, showlegend=False,
            hovertemplate="<b>%{y}</b><br>S1: %{x:.4f}<extra></extra>",
        ), row=row, col=col)
        fig.add_trace(go.Bar(
            name=f"Interaction ({metric})", legendgroup=metric,
            x=interaction.values, y=df.index, orientation="h",
            marker_color="#ef9a9a", showlegend=False,
            hovertemplate="<b>%{y}</b><br>Interaction: %{x:.4f}<extra></extra>",
        ), row=row, col=col)
        # Colour the subplot title by clinical group
        fig.layout.annotations[idx].font = dict(size=11, color=grp_color)

    fig.update_layout(
        barmode="stack",
        title=dict(text="Hero metrics: top influencing parameters for key clinical markers",
                   font_size=14),
        height=max(450, nrows * 300),
        margin=dict(l=160, r=20, t=80, b=50),
        plot_bgcolor="#f9f9f9",
    )
    return fig


def fig_phase_portrait(sobol_full: dict, metric: str, top_n: int = 30) -> go.Figure:
    """Scatter of the two constituent metrics of a ratio, parameter-space sweep using ST."""
    portrait = RATIO_PORTRAITS.get(metric)
    if portrait is None:
        return go.Figure()

    num_key, den_key = portrait
    df_num = sobol_full.get(num_key)
    df_den = sobol_full.get(den_key)
    if df_num is None or df_den is None:
        return go.Figure()

    # Use ST of numerator vs ST of denominator to show which parameters move each component
    shared = df_num.index.intersection(df_den.index)
    x_all = df_num.loc[shared, "ST"].clip(lower=0)
    y_all = df_den.loc[shared, "ST"].clip(lower=0)
    # Keep only parameters with non-zero influence, then limit to top_n by max(x, y)
    mask = (x_all > 0) | (y_all > 0)
    x_all = x_all[mask]
    y_all = y_all[mask]
    # Select top_n by combined importance
    combined_importance = (x_all + y_all).nlargest(top_n)
    x = x_all.reindex(combined_importance.index)
    y = y_all.reindex(combined_importance.index)
    params = combined_importance.index.str.replace("Parameters.", "", regex=False)

    num_lbl = METRIC_INFO.get(num_key, {}).get("heatmap_label", num_key)
    den_lbl = METRIC_INFO.get(den_key, {}).get("heatmap_label", den_key)

    fig = go.Figure(go.Scatter(
        x=x.values, y=y.values,
        mode="markers+text",
        text=params,
        textposition="top center",
        marker=dict(
            size=10,
            color=x.values,
            colorscale="RdBu",
            showscale=True,
            colorbar=dict(title=f"ST {num_lbl}"),
            line=dict(width=0.5, color="grey"),
        ),
        hovertemplate=(
            "<b>%{text}</b><br>"
            f"ST ({num_lbl}): %{{x:.4f}}<br>"
            f"ST ({den_lbl}): %{{y:.4f}}<extra></extra>"
        ),
    ))
    # Diagonal: equal sensitivity to both components
    max_val = max(x.max(), y.max()) * 1.05
    fig.add_shape(type="line", x0=0, x1=max_val, y0=0, y1=max_val,
                  line=dict(color="grey", dash="dash"))
    metric_lbl = METRIC_INFO.get(metric, {}).get("label", metric)
    fig.update_layout(
        title=dict(text=f"Phase portrait for {metric_lbl}", font_size=14),
        xaxis_title=f"ST of numerator: {num_lbl}",
        yaxis_title=f"ST of denominator: {den_lbl}",
        height=520,
        plot_bgcolor="#f9f9f9",
        margin=dict(l=70, r=20, t=70, b=60),
        annotations=[dict(
            x=max_val * 0.85, y=max_val * 0.85,
            text="Equal sensitivity<br>to both components",
            showarrow=False, font=dict(size=9, color="grey"), xanchor="right",
        )],
    )
    return fig


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

_HELP_STYLE = {"fontSize": "12px", "color": "#555", "margin": "0 0 10px 0"}
_CONTROLS_SHOWN_STYLE = {"display": "flex", "gap": "20px", "flexWrap": "wrap",
                          "marginTop": "16px", "marginBottom": "12px", "alignItems": "flex-end"}


def fig_group_top_params(sobol_full: dict, metrics: list, grp_color: str,
                         top_n: int = 10) -> go.Figure:
    """Bar chart showing the most influential parameters across all outputs in a clinical group."""
    # Aggregate ST across all group metrics: mean ST per parameter
    st_parts = []
    for m in metrics:
        if m in sobol_full and "ST" in sobol_full[m].columns:
            st_parts.append(sobol_full[m]["ST"])
    if not st_parts:
        return go.Figure()
    combined = pd.concat(st_parts, axis=1).fillna(0)  # missing metric = zero influence
    mean_st = combined.mean(axis=1).nlargest(top_n).sort_values(ascending=True)
    params = mean_st.index.str.replace("Parameters.", "", regex=False)
    fig = go.Figure(go.Bar(
        x=mean_st.values, y=params, orientation="h",
        marker_color=grp_color,
        hovertemplate="<b>%{y}</b><br>Mean ST across group: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=f"Top-{top_n} parameters (mean ST across group)", font_size=10),
        xaxis_title="Mean ST",
        height=max(140, top_n * 22 + 50),
        margin=dict(l=120, r=10, t=28, b=28),
        plot_bgcolor="#f9f9f9",
        font=dict(size=9),
    )
    return fig


def fig_group_top_outputs(sobol_full: dict, metrics: list, grp_color: str) -> go.Figure:
    """Bar chart showing which output metrics in a clinical group are most affected (highest mean ST)."""
    data = []
    for m in metrics:
        if m in sobol_full and "ST" in sobol_full[m].columns:
            mean_val = float(sobol_full[m]["ST"].mean())
            label = METRIC_INFO.get(m, {}).get("heatmap_label", m)
            data.append({"metric": label, "mean_ST": mean_val})
    if not data:
        return go.Figure()
    df = pd.DataFrame(data).sort_values("mean_ST", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["mean_ST"], y=df["metric"], orientation="h",
        marker_color=grp_color,
        hovertemplate="<b>%{y}</b><br>Mean ST across parameters: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Most affected outputs (mean ST)", font_size=10),
        xaxis_title="Mean ST",
        height=max(140, len(data) * 22 + 50),
        margin=dict(l=110, r=10, t=28, b=28),
        plot_bgcolor="#f9f9f9",
        font=dict(size=9),
    )
    return fig


def fig_global_context(global_df: pd.DataFrame, top_n: int = 30) -> go.Figure:
    """Bar chart: top-N parameters by mean ST across all outputs.

    Simple re-use of the global ranking logic with a cleaner title for
    the dedicated 'Global Context' tab.
    """
    return fig_global_ranking(global_df, top_n=top_n)


def _metric_options(all_metrics: list) -> list:
    """Build dropdown options grouped by clinical group (A-D), then remaining."""
    grp_buckets: dict[str, list] = {k: [] for k in CLINICAL_GROUP_ORDER}
    grp_buckets["Other"] = []
    for m in sorted(all_metrics):
        grp = METRIC_CLINICAL_GROUP.get(m)
        if grp and grp in grp_buckets:
            grp_buckets[grp].append(m)
        else:
            grp_buckets["Other"].append(m)
    opts = []
    for grp_key in CLINICAL_GROUP_ORDER + ["Other"]:
        grp_name = CLINICAL_GROUPS.get(grp_key, {}).get("short", grp_key)
        for m in grp_buckets.get(grp_key, []):
            lbl = METRIC_INFO.get(m, {}).get("label", m)
            opts.append({"label": f"[{grp_name}] {lbl}", "value": m})
    return opts


def build_layout(all_metrics: list, has_morris: bool) -> html.Div:
    opts = _metric_options(all_metrics)
    default = "CO_LV" if "CO_LV" in all_metrics else (all_metrics[0] if all_metrics else None)
    return html.Div(
        style={"fontFamily": "Arial, sans-serif", "padding": "16px",
               "maxWidth": "1500px", "margin": "0 auto"},
        children=[
            html.Div(
                style={"background": "#1565c0", "borderRadius": "8px",
                       "padding": "20px 24px", "marginBottom": "20px"},
                children=[
                    html.H2("Fetal Cardiovascular Model - Sensitivity Analysis Dashboard",
                            style={"color": "white", "margin": 0, "fontSize": "20px"}),
                    html.P(
                        "Explore which model parameters most influence each clinical output. "
                        "Results from the Sensitivity Analysis workflow on model_fetal_36 (36-week fetus).",
                        style={"color": "#bbdefb", "margin": "6px 0 0 0", "fontSize": "13px"},
                    ),
                ],
            ),
            dcc.Tabs(
                id="main-tabs",
                value="tab-outputs",
                children=[
                    dcc.Tab(label="SA Outputs Overview",  value="tab-outputs"),
                    dcc.Tab(label="Global Ranking",       value="tab-global-ranking"),
                    dcc.Tab(label="Global Context",       value="tab-global-context"),
                    dcc.Tab(label="Parameter Heatmap",    value="tab-heatmap"),
                    dcc.Tab(label="Hero Metrics",          value="tab-hero"),
                    dcc.Tab(label="Anatomical Groups",     value="tab-groups"),
                    dcc.Tab(label="Sub-groups",            value="tab-subgroups"),
                    dcc.Tab(label="Top Parameters",        value="tab-tornado"),
                    dcc.Tab(label="Phase Portrait",        value="tab-phase"),
                    dcc.Tab(label="Morris Analysis",       value="tab-morris",
                            disabled=not has_morris),
                    dcc.Tab(label="Full vs Sobol-only",    value="tab-compare"),
                ],
            ),
            html.Div(
                id="per-metric-controls",
                style=_CONTROLS_SHOWN_STYLE,
                children=[
                    html.Div([
                        html.Label("Clinical output metric",
                                   style={"fontWeight": "bold", "fontSize": "13px"}),
                        dcc.Dropdown(id="metric-select", options=opts, value=default,
                                     clearable=False, style={"width": "420px"}),
                    ]),
                    html.Div([
                        html.Label("Top-N parameters",
                                   style={"fontWeight": "bold", "fontSize": "13px"}),
                        dcc.Slider(id="top-n-slider", min=10, max=40, step=5, value=20,
                                   marks={i: str(i) for i in range(10, 45, 5)},
                                   tooltip={"placement": "bottom", "always_visible": False}),
                    ], id="top-n-slider-container", style={"width": "300px"}),
                    html.Div([
                        html.Label("\u00a0", style={"fontSize": "13px"}),
                        html.Button(
                            "\u2b07\ufe0f Export CSV",
                            id="export-csv-btn",
                            style={
                                "background": "#1565c0", "color": "white",
                                "border": "none", "borderRadius": "4px",
                                "padding": "6px 14px", "cursor": "pointer",
                                "fontSize": "13px", "fontFamily": "Arial, sans-serif",
                            },
                        ),
                    ]),
                ],
            ),
            html.Div(id="clinical-info", style={"marginBottom": "12px"}),
            dcc.Loading(
                id="loading-tab-content",
                type="circle",
                color="#1565c0",
                children=html.Div(id="tab-content", style={"paddingTop": "8px"}),
            ),
            # Hidden component for CSV export
            dcc.Download(id="download-csv"),
        ],
    )


# ---------------------------------------------------------------------------
# App factory + callbacks
# ---------------------------------------------------------------------------

def create_app(full_dir: str, sobol_dir: str) -> dash.Dash:
    sobol_full        = load_sobol_stats(full_dir)
    morris_full       = load_morris_stats(full_dir)
    hier_groups_full  = load_hier(full_dir, "groups")
    hier_sub_full     = load_hier(full_dir, "subgroups")
    hier_groups_sobol = load_hier(sobol_dir, "groups")

    param_info = build_param_info(full_dir)
    global_df  = build_global_df(sobol_full, param_info)

    all_metrics = sorted(set(sobol_full.keys()) | set(morris_full.keys()))
    has_morris  = bool(morris_full)

    # Pre-build global figs
    _fig_rank    = fig_global_ranking(global_df, top_n=30)
    _fig_grp     = fig_global_group_bar(global_df)
    _st_mat      = build_st_matrix(sobol_full, param_info, top_n=25)
    _fig_hm      = fig_param_heatmap(_st_mat, param_info)

    app = dash.Dash(__name__, title="Fetal SA Dashboard",
                    suppress_callback_exceptions=True)
    app.layout = build_layout(all_metrics, has_morris)

    @app.callback(
        Output("per-metric-controls", "style"),
        Input("main-tabs", "value"),
    )
    def toggle_controls(tab):
        if tab in {"tab-outputs", "tab-global-ranking", "tab-global-context",
                   "tab-heatmap", "tab-hero"}:
            return {"display": "none"}
        return _CONTROLS_SHOWN_STYLE

    # Tabs where the Top-N slider has no effect: hide it
    _TABS_WITHOUT_SLIDER = {"tab-groups", "tab-subgroups", "tab-compare"}

    @app.callback(
        Output("top-n-slider-container", "style"),
        Input("main-tabs", "value"),
    )
    def toggle_slider(tab):
        if tab in _TABS_WITHOUT_SLIDER:
            return {"display": "none"}
        return {"width": "300px"}

    @app.callback(
        Output("global-context-chart", "figure"),
        Input("global-context-n-slider", "value"),
    )
    def update_global_context(n):
        return fig_global_context(global_df, top_n=n or 30)

    @app.callback(
        Output("clinical-info", "children"),
        Input("metric-select", "value"),
        Input("main-tabs", "value"),
    )
    def update_info(metric, tab):
        if tab in {"tab-outputs", "tab-global-ranking", "tab-global-context", "tab-heatmap", "tab-hero"} or not metric:
            return ""
        info = METRIC_INFO.get(metric, {})
        grp_key = METRIC_CLINICAL_GROUP.get(metric, "")
        grp_name = CLINICAL_GROUPS.get(grp_key, {}).get("name", "")
        return html.Div(
            style={"background": "#e3f2fd", "border": "1px solid #90caf9",
                   "borderRadius": "6px", "padding": "12px 16px", "fontSize": "13px"},
            children=[
                html.Span(f"[{grp_name}]  " if grp_name else "",
                          style={"color": CLINICAL_GROUPS.get(grp_key, {}).get("color", "#1565c0"),
                                 "fontWeight": "bold"}),
                html.Span(info.get("label", metric),
                          style={"fontWeight": "bold", "fontSize": "14px"}),
                html.Span(f"  (units: {info.get('unit', '?')})",
                          style={"color": "#666"}),
                html.Br(),
                html.Span(info.get("description", "")),
                html.Br(),
                html.Span("Clinical relevance: ", style={"fontWeight": "bold"}),
                html.Span(info.get("clinical", "")),
                html.Span("   |   ", style={"color": "#ccc"}),
                html.Span(
                    f"Normal range: {info.get('normal_range', '?')}",
                    style={
                        "background": "#1565c0", "color": "white",
                        "borderRadius": "4px", "padding": "2px 8px",
                        "fontSize": "12px", "fontWeight": "bold",
                        "display": "inline-block", "marginLeft": "4px",
                    },
                ),
            ],
        )

    @app.callback(
        Output("tab-content", "children"),
        Input("main-tabs",    "value"),
        Input("metric-select", "value"),
        Input("top-n-slider",  "value"),
    )
    def render_tab(tab, metric, top_n):

        if tab == "tab-outputs":
            sections = []
            for grp_key in CLINICAL_GROUP_ORDER:
                grp_val = CLINICAL_GROUPS[grp_key]
                metric_rows = []
                for m in grp_val["metrics"]:
                    info = METRIC_INFO.get(m, {})
                    metric_rows.append(html.Tr([
                        html.Td(html.B(info.get("heatmap_label", m)),
                                style={"padding": "4px 8px", "whiteSpace": "nowrap",
                                       "verticalAlign": "top"}),
                        html.Td(info.get("unit", "?"),
                                style={"padding": "4px 8px", "color": "#666",
                                       "whiteSpace": "nowrap", "verticalAlign": "top"}),
                        html.Td(info.get("description", ""),
                                style={"padding": "4px 8px", "fontSize": "11px",
                                       "verticalAlign": "top"}),
                        html.Td(info.get("normal_range", "?"),
                                style={"padding": "4px 8px", "fontSize": "11px",
                                       "whiteSpace": "nowrap", "verticalAlign": "top"}),
                    ], style={"borderBottom": "1px solid #eee"}))
                sections.append(html.Div([
                    html.H4(grp_val["name"],
                            style={"color": grp_val["color"], "margin": "16px 0 4px 0"}),
                    html.P(grp_val["description"],
                           style={"fontSize": "12px", "color": "#444", "margin": "0 0 8px 0"}),
                    html.Table(
                        [html.Thead(html.Tr([
                            html.Th("Metric",       style={"textAlign": "left", "padding": "4px 8px",
                                                           "background": grp_val["color"],
                                                           "color": "white"}),
                            html.Th("Unit",         style={"textAlign": "left", "padding": "4px 8px",
                                                           "background": grp_val["color"],
                                                           "color": "white"}),
                            html.Th("Description",  style={"textAlign": "left", "padding": "4px 8px",
                                                           "background": grp_val["color"],
                                                           "color": "white"}),
                            html.Th("Normal Range", style={"textAlign": "left", "padding": "4px 8px",
                                                           "background": grp_val["color"],
                                                           "color": "white"}),
                        ])),
                         html.Tbody(metric_rows)],
                        style={"borderCollapse": "collapse", "width": "100%",
                               "fontSize": "12px",
                               "border": f"1px solid {grp_val['color']}"},
                    ),
                ]))
            return html.Div([
                html.P(
                    "Overview of all 45 clinical output metrics computed in the Sensitivity Analysis. "
                    "Metrics are organised into four functional groups (A-D) based on clinical expert "
                    "recommendations. Each group represents a distinct aspect of fetal cardiovascular "
                    "physiology.",
                    style=_HELP_STYLE,
                ),
                *sections,
            ])

        if tab == "tab-global-ranking":
            return html.Div([
                html.P(
                    "These views aggregate results across all 45 clinical output metrics. "
                    "A high mean ST means the parameter strongly influences many different outputs; "
                    "these are the most globally influential parameters in the entire model. "
                    "Bars are coloured by anatomical system. "
                    "Click any bar to jump to the Top Parameters view for that parameter's most-sensitive metric.",
                    style=_HELP_STYLE,
                ),
                html.Div(
                    style={"display": "flex", "gap": "12px", "flexWrap": "wrap"},
                    children=[
                        html.Div(dcc.Graph(figure=_fig_grp, config={"displayModeBar": True}),
                                 style={"flex": "1", "minWidth": "340px"}),
                        html.Div(dcc.Graph(id="global-ranking-chart",
                                           figure=_fig_rank, config={"displayModeBar": True}),
                                 style={"flex": "2", "minWidth": "500px"}),
                    ],
                ),
            ])

        if tab == "tab-global-context":
            return html.Div([
                html.P(
                    "Most influential parameters across all 45 clinical outputs. "
                    "Each bar shows the mean Total-order Sobol Index (ST) of that parameter "
                    "averaged over every output metric — the higher the bar, the more that "
                    "parameter drives the model globally. "
                    "Use the slider to control how many parameters are shown. "
                    "Bars are coloured by anatomical system.",
                    style=_HELP_STYLE,
                ),
                html.Div(
                    style={"display": "flex", "alignItems": "center", "gap": "16px",
                           "marginBottom": "12px"},
                    children=[
                        html.Label("Top-N parameters",
                                   style={"fontWeight": "bold", "fontSize": "13px",
                                          "whiteSpace": "nowrap"}),
                        dcc.Slider(
                            id="global-context-n-slider",
                            min=5, max=60, step=5, value=30,
                            marks={i: str(i) for i in range(5, 65, 5)},
                            tooltip={"placement": "bottom", "always_visible": False},
                        ),
                    ],
                ),
                dcc.Graph(
                    id="global-context-chart",
                    figure=fig_global_context(global_df, top_n=30),
                    config={"displayModeBar": True},
                ),
            ])


        if tab == "tab-heatmap":
            return html.Div([
                html.P(
                    "Each cell shows the Total-order Sobol Index (ST) of a parameter (row) "
                    "for a given clinical output metric (column). "
                    "Darker = more influential. "
                    "Rows are grouped by anatomical system (horizontal separators) and sorted by mean ST "
                    "within each system. "
                    "Columns are ordered by clinical group A→D (coloured header labels above each group). "
                    "Use this view to identify which parameters drive many outputs simultaneously.",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(figure=_fig_hm, config={"displayModeBar": True}),
            ])

        if tab == "tab-hero":
            # For each clinical group: full-width description row, then 2 plots side by side
            grp_rows = []
            for grp_key, grp_val in CLINICAL_GROUPS.items():
                fig_params  = fig_group_top_params(sobol_full, grp_val["metrics"], grp_val["color"])
                fig_outputs = fig_group_top_outputs(sobol_full, grp_val["metrics"], grp_val["color"])
                grp_rows.append(html.Div(
                    style={"marginBottom": "20px",
                           "border": f"2px solid {grp_val['color']}",
                           "borderRadius": "6px", "padding": "12px 16px"},
                    children=[
                        # Full-width description
                        html.Div(
                            style={"marginBottom": "10px"},
                            children=[
                                html.B(grp_val["name"],
                                       style={"color": grp_val["color"], "fontSize": "14px"}),
                                html.P(grp_val["description"],
                                       style={"margin": "6px 0 4px 0", "color": "#444",
                                              "fontSize": "12px"}),
                                html.Small(
                                    "Metrics: " + ", ".join(
                                        METRIC_INFO.get(m, {}).get("heatmap_label", m)
                                        for m in grp_val["metrics"][:6]  # show first 6 to keep card compact
                                    ) + ("…" if len(grp_val["metrics"]) > 6 else ""),
                                    style={"color": "#777"},
                                ),
                            ],
                        ),
                        # Two plots side by side
                        html.Div(
                            style={"display": "flex", "gap": "12px"},
                            children=[
                                html.Div(
                                    dcc.Graph(figure=fig_params, config={"displayModeBar": False}),
                                    style={"flex": "1", "minWidth": "260px"},
                                ),
                                html.Div(
                                    dcc.Graph(figure=fig_outputs, config={"displayModeBar": False}),
                                    style={"flex": "1", "minWidth": "220px"},
                                ),
                            ],
                        ),
                    ],
                ))
            return html.Div([
                html.P(
                    "For each clinical group (A-D), the left chart shows the parameters that most influence "
                    "that group's outputs (key parameters to optimise), and the right chart shows which "
                    "output metrics are most sensitive (highest mean ST across all parameters).",
                    style=_HELP_STYLE,
                ),
                html.Div(grp_rows),
            ])


        if not metric:
            return html.P("Select a clinical output metric above.")

        if tab == "tab-groups":
            df = hier_groups_full.get(metric)
            if df is None:
                return html.P(f"No group-level data for {metric}.")
            return html.Div([
                html.P(
                    "This view shows the mean Total-order Sobol Index (ST) aggregated "
                    "by anatomical system for the selected output metric. "
                    "Each bar represents one cardiovascular system; taller bars indicate "
                    "that parameters in that system collectively have a larger influence "
                    "on the output. Error bars show the standard deviation across parameters "
                    "within each system.",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(figure=fig_group_bar(df, metric),
                          config={"displayModeBar": True}),
            ])

        if tab == "tab-subgroups":
            df = hier_sub_full.get(metric)
            if df is None:
                return html.P(f"No sub-group data for {metric}.")
            return html.Div([
                html.P(
                    "Each bar represents a functional sub-group within an anatomical system. "
                    "Labels read as 'System - Sub-group' (e.g. 'Placenta - Resistance') "
                    "so the anatomical context is always explicit. "
                    "Bars are coloured by system (see legend).",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(figure=fig_subgroup_bar(df, metric),
                          config={"displayModeBar": True}),
            ])

        if tab == "tab-tornado":
            df = sobol_full.get(metric)
            if df is None:
                return html.P(f"No Sobol data for {metric}.")
            return html.Div([
                html.P(
                    "Blue bars show the first-order Sobol index S1 (direct, independent effect). "
                    "Red bars show higher-order interactions (ST - S1). "
                    "A large interaction bar means the parameter's effect depends on other parameters. "
                    "The dashed line marks the ST = 0.05 significance threshold.",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(
                    figure=fig_tornado(df, metric, top_n=top_n),
                    config={"displayModeBar": True},
                ),
            ])

        if tab == "tab-morris":
            df = morris_full.get(metric)
            if df is None:
                return html.P(f"No Morris data for {metric}.")
            return html.Div([
                html.P(
                    "X-axis (mu*): mean absolute elementary effect; larger means more important. "
                    "Y-axis (sigma): standard deviation of elementary effects; larger means stronger "
                    "nonlinearity or parameter interactions. "
                    "Parameters near the dashed sigma=mu* line have context-dependent effects "
                    "(interaction-dominated). "
                    "Parameters far right and near the X-axis have a consistent, linear-like influence.",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(figure=fig_morris_scatter(df, metric, top_n=top_n),
                          config={"displayModeBar": True}),
            ])

        if tab == "tab-compare":
            df_full = hier_groups_full.get(metric)
            df_s    = hier_groups_sobol.get(metric)
            if df_full is None:
                return html.P(f"No full-analysis group data for {metric}.")
            return html.Div([
                html.P(
                    "Comparison of group-level Sobol ST between the full analysis "
                    "(Sobol + Morris constrained sampling) and the Sobol-only run. "
                    "Large differences indicate the constraint structure influenced the estimated sensitivities.",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(figure=fig_comparison_groups(df_full, df_s, metric),
                          config={"displayModeBar": True}),
            ])

        if tab == "tab-phase":
            if metric not in RATIO_PORTRAITS:
                eligible = [
                    f"{METRIC_INFO.get(m, {}).get('heatmap_label', m)} ({m})"
                    for m in sorted(RATIO_PORTRAITS.keys())
                ]
                return html.P(
                    f"Phase portrait is only available for ratio metrics: "
                    f"{', '.join(eligible)}. Select one of these in the dropdown above."
                )
            return html.Div([
                html.P(
                    "Each point is a model input parameter. "
                    "X-axis: how strongly that parameter affects the numerator metric. "
                    "Y-axis: how strongly it affects the denominator metric. "
                    "Points on the diagonal line affect both components equally; "
                    "these parameters leave the ratio roughly unchanged. "
                    "Points off-diagonal skew the ratio in one direction "
                    "and are the key drivers of the clinical index.",
                    style=_HELP_STYLE,
                ),
                dcc.Graph(figure=fig_phase_portrait(sobol_full, metric, top_n=top_n),
                          config={"displayModeBar": True}),
            ])

        return html.P("Select a tab.")

    # -----------------------------------------------------------------------
    # Cross-filtering: clicking a bar in the Global Ranking jumps to the
    # Top Parameters tab for the metric most sensitive to that parameter.
    # -----------------------------------------------------------------------
    @app.callback(
        Output("metric-select", "value"),
        Output("main-tabs", "value"),
        Input("global-ranking-chart", "clickData"),
        State("main-tabs", "value"),
        prevent_initial_call=True,
    )
    def crossfilter_from_ranking(click_data, current_tab):
        # Only navigate when the user is actually on the Global Ranking tab
        if current_tab != "tab-global-ranking":
            return dash.no_update, dash.no_update
        if not click_data or not click_data.get("points"):
            return dash.no_update, dash.no_update
        # customdata[0] holds the raw parameter name (see fig_global_ranking)
        try:
            cd = click_data["points"][0].get("customdata")
            if not cd or len(cd) < 1:
                return dash.no_update, dash.no_update
            param = cd[0]
            if not isinstance(param, str) or not param:
                return dash.no_update, dash.no_update
        except (KeyError, IndexError, TypeError):
            return dash.no_update, dash.no_update
        # Find the metric where this parameter has the highest ST
        best_metric = None
        best_st = -1.0
        for m, df in sobol_full.items():
            if param in df.index and "ST" in df.columns:
                raw = df.loc[param, "ST"]
                try:
                    st = float(raw)
                except (TypeError, ValueError):
                    continue
                import math
                if not math.isnan(st) and st > best_st:
                    best_st = st
                    best_metric = m
        if best_metric is None:
            return dash.no_update, dash.no_update
        return best_metric, "tab-tornado"

    # -----------------------------------------------------------------------
    # CSV export: download the Sobol/Morris indices for the selected metric.
    # -----------------------------------------------------------------------
    @app.callback(
        Output("download-csv", "data"),
        Input("export-csv-btn", "n_clicks"),
        State("metric-select", "value"),
        prevent_initial_call=True,
    )
    def export_csv(n_clicks, metric):
        if not metric:
            return dash.no_update
        frames = {}
        if metric in sobol_full:
            df_s = sobol_full[metric].reset_index()
            # The index column may be named "Parameter", "index", or the original index name
            if "Parameter" not in df_s.columns:
                idx_col = df_s.columns[0]
                df_s = df_s.rename(columns={idx_col: "Parameter"})
            frames["sobol"] = df_s
        if metric in morris_full:
            df_m = morris_full[metric].reset_index()
            if "Parameter" not in df_m.columns:
                idx_col = df_m.columns[0]
                df_m = df_m.rename(columns={idx_col: "Parameter"})
            frames["morris"] = df_m
        if not frames:
            return dash.no_update
        buf = io.StringIO()
        for name, df in frames.items():
            buf.write(f"# {name.upper()} indices for {metric}\n")
            df.to_csv(buf, index=False)
            buf.write("\n")
        return dict(
            content=buf.getvalue(),
            filename=f"SA_indices_{metric}.csv",
            type="text/csv",
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    here = Path(__file__).parent
    p = argparse.ArgumentParser(description="Fetal SA interactive dashboard")
    p.add_argument("--full-dir",  default=str(here / "results_morris_then_sobol"))
    p.add_argument("--sobol-dir", default=str(here / "results_sobol_only"))
    p.add_argument("--port",  type=int, default=8050)
    p.add_argument("--host",  default="127.0.0.1")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    app = create_app(args.full_dir, args.sobol_dir)
    print(f"\n  Dashboard running at  http://{args.host}:{args.port}/\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
