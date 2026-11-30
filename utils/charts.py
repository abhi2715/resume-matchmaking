"""
Plotly chart builders, styled to match the app's neutral navy theme.

Colour rule: blue (the one accent) marks what matches; everything else is
neutral grey, so emphasis comes from contrast rather than extra colours.
Each function takes plain numbers/DataFrames and returns a Figure.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

FONT = "Host Grotesk, sans-serif"
MONO = "JetBrains Mono, monospace"
GRID = "#1D2A44"
TEXT = "#E6ECF5"
TEXT_2 = "#C7D1E0"
MUTED = "#94A3B8"
ACCENT = "#4C8DFF"
STATUS_COLORS = {"Matching": ACCENT, "Missing": "#94A3B8", "Additional": "#334155"}


def _base_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": TEXT, "family": FONT}, "x": 0, "xanchor": "left"} if title else None,
        height=height,
        margin={"l": 8, "r": 16, "t": 48 if title else 16, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_2, "family": FONT, "size": 13},
        legend={"orientation": "h", "y": -0.12, "x": 0, "font": {"color": MUTED, "size": 13}},
        hoverlabel={"font": {"family": FONT}},
    )
    return fig


def score_breakdown(semantic_pct: float, coverage_pct: float, overall_pct: float) -> go.Figure:
    """Two bars (semantic, skills) with the overall score marked as their average."""
    labels = ["Semantic similarity", "Skill coverage"]
    values = [semantic_pct, coverage_pct]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={"color": ACCENT},
            width=0.42,
            text=[f"{v:.0f}%" for v in values],
            textposition="outside",
            textfont={"color": TEXT, "family": MONO, "size": 13},
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            cliponaxis=False,
        )
    )
    fig.add_vline(x=overall_pct, line={"color": TEXT, "width": 1.5, "dash": "dot"})
    fig.add_annotation(
        x=overall_pct, y=1.08, yref="paper", showarrow=False,
        text=f"Overall {overall_pct:.0f}%", font={"color": TEXT, "size": 13, "family": FONT},
    )
    fig.update_xaxes(range=[0, 105], showgrid=True, gridcolor=GRID, ticksuffix="%", color=MUTED, zeroline=False, dtick=25)
    fig.update_yaxes(autorange="reversed", color=TEXT_2, showgrid=False)
    fig = _base_layout(fig, height=260, title="How the overall score is built")
    fig.update_layout(margin={"l": 8, "r": 40, "t": 72, "b": 16})
    return fig


def skill_distribution_donut(matching: int, missing: int, additional: int) -> go.Figure:
    """Donut of matching / missing / additional skill counts."""
    labels = ["Matching", "Missing", "Additional"]
    values = [matching, missing, additional]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.68,
            marker={"colors": [STATUS_COLORS[l] for l in labels], "line": {"color": "#0A1324", "width": 3}},
            textinfo="none",
            sort=False,
            direction="clockwise",
            hovertemplate="%{label}: %{value} skills<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<span style='font-size:28px;color:{TEXT}'>{matching}/{matching + missing}</span><br>"
        f"<span style='font-size:13px;color:{MUTED}'>job skills found</span>",
        showarrow=False,
        font={"family": FONT},
    )
    fig = _base_layout(fig, height=260, title="Skills found")
    fig.update_layout(legend={"orientation": "v", "y": 0.5, "x": 1.02, "yanchor": "middle"}, margin={"l": 8, "r": 8, "t": 48, "b": 8})
    return fig


def category_comparison(breakdown: pd.DataFrame) -> go.Figure:
    """Grouped bars: matching vs missing skills per category."""
    fig = go.Figure()
    df = breakdown[breakdown["status"].isin(["Matching", "Missing"])] if not breakdown.empty else breakdown
    if df.empty:
        fig.add_annotation(text="No job skills to compare", showarrow=False, font={"color": MUTED})
        return _base_layout(fig, height=280, title="Matching and missing skills by category")

    pivot = df.pivot_table(index="category", columns="status", values="count", fill_value=0)
    pivot = pivot.reindex(columns=["Matching", "Missing"], fill_value=0)
    pivot = pivot.loc[pivot.sum(axis=1).sort_values().index]  # biggest categories at top

    for status in ["Matching", "Missing"]:
        fig.add_trace(
            go.Bar(
                y=pivot.index,
                x=pivot[status],
                name=status,
                orientation="h",
                marker={"color": STATUS_COLORS[status]},
                hovertemplate=f"%{{y}}, {status.lower()}: %{{x}}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, color=MUTED, dtick=1, zeroline=False)
    fig.update_yaxes(color=TEXT_2, showgrid=False)
    return _base_layout(fig, height=max(280, 44 * len(pivot) + 110), title="Matching and missing skills by category")
