"""Plotly figure builders. All charts share the dark theme registered in ui.theme."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from ui.theme import PALETTE, TONE_COLOR


def _layout(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=24, b=8),
        showlegend=legend,
        hovermode="x unified",
    )
    return fig


def health_trend(reports: list[dict[str, Any]], height: int = 340) -> go.Figure:
    """Smooth cyan line with a violet glow fill, status markers and threshold lines."""
    x = [pd.to_datetime(r["created_at"]) for r in reports]
    y = [float(r["health_score"]) for r in reports]
    colors = [TONE_COLOR.get(r["status"], PALETTE["muted"]) for r in reports]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(color=PALETTE["cyan"], width=3, shape="spline", smoothing=1.1),
            fill="tozeroy",
            fillcolor="rgba(124,58,237,0.20)",
            name="Health",
            hovertemplate="%{y:.1f} / 100<extra>health</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            marker=dict(size=9, color=colors, line=dict(color=PALETTE["bg"], width=2)),
            name="Checks",
            hovertemplate="%{y:.1f}<extra>drift check</extra>",
        )
    )
    fig.add_hline(
        y=80,
        line=dict(color=PALETTE["amber"], dash="dot"),
        annotation_text="warning 80",
        annotation_font_color=PALETTE["amber"],
    )
    fig.add_hline(
        y=60,
        line=dict(color=PALETTE["crimson"], dash="dot"),
        annotation_text="critical 60",
        annotation_font_color=PALETTE["crimson"],
    )
    fig.update_yaxes(range=[0, 105], title=None)
    return _layout(fig, height)


def gauge(value: float | None, height: int = 230) -> go.Figure:
    """Health gauge with threshold colours."""
    current = 0.0 if value is None else float(value)
    color = (
        PALETTE["emerald"]
        if current >= 80
        else PALETTE["amber"]
        if current >= 60
        else PALETTE["crimson"]
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=current,
            number=dict(suffix="", font=dict(size=42, color=PALETTE["text"])),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=PALETTE["muted"]),
                bar=dict(color=color, thickness=0.28),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 60], color="rgba(239,68,68,0.15)"),
                    dict(range=[60, 80], color="rgba(245,158,11,0.15)"),
                    dict(range=[80, 100], color="rgba(16,185,129,0.12)"),
                ],
            ),
        )
    )
    return _layout(fig, height)


def donut(
    labels: list[str], values: list[float], colors: list[str], centre: str, height: int = 230
) -> go.Figure:
    """Ring chart with a centre label."""
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=[max(v, 0.0001) for v in values],
            hole=0.72,
            marker=dict(colors=colors, line=dict(color=PALETTE["panel"], width=3)),
            textinfo="none",
            sort=False,
            hovertemplate="%{label}: %{value:.1f}<extra></extra>",
        )
    )
    fig.add_annotation(text=centre, showarrow=False, font=dict(size=20, color=PALETTE["text"]))
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=True,
        legend=dict(orientation="v", x=1.0, y=0.5),
    )
    return fig


def ring_progress(fraction: float, label: str, height: int = 230) -> go.Figure:
    """Progress ring (teal to violet) for gate readiness."""
    fraction = max(0.0, min(1.0, float(fraction)))
    fig = go.Figure(
        go.Pie(
            values=[fraction, 1 - fraction],
            hole=0.74,
            marker=dict(
                colors=[PALETTE["cyan"], PALETTE["border"]],
                line=dict(color=PALETTE["panel"], width=0),
            ),
            textinfo="none",
            sort=False,
            hoverinfo="skip",
        )
    )
    fig.add_annotation(
        text=f"<b>{fraction * 100:.0f}%</b><br><span style='font-size:11px'>{label}</span>",
        showarrow=False,
        font=dict(size=22, color=PALETTE["text"]),
    )
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def sparkline(values: list[float], height: int = 90) -> go.Figure:
    """Tiny trend line without axes."""
    fig = go.Figure(
        go.Scatter(
            y=values,
            mode="lines",
            line=dict(color=PALETTE["cyan"], width=2.5, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(124,58,237,0.18)",
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def psi_bars(
    psi: dict[str, float | None], warning: float = 0.10, critical: float = 0.25, height: int = 380
) -> go.Figure:
    """Per-feature PSI bars with the warning (0.10) and critical (0.25) lines."""
    items = sorted(((k, v) for k, v in psi.items() if v is not None), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    values = [v for _, v in items]
    colors = [
        PALETTE["crimson"]
        if v >= critical
        else PALETTE["amber"]
        if v >= warning
        else PALETTE["cyan"]
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=warning,
        line=dict(color=PALETTE["amber"], dash="dash"),
        annotation_text="0.10 warn",
        annotation_font_color=PALETTE["amber"],
    )
    fig.add_vline(
        x=critical,
        line=dict(color=PALETTE["crimson"], dash="dash"),
        annotation_text="0.25 critical",
        annotation_font_color=PALETTE["crimson"],
    )
    fig.update_xaxes(title="PSI")
    return _layout(fig, height)


def penalty_bars(
    data: float, prediction: float, performance: float, height: int = 230
) -> go.Figure:
    """Penalty breakdown (0 = healthy, 100 = maximum penalty)."""
    labels = ["Data drift", "Prediction drift", "Performance"]
    values = [data, prediction, performance]
    colors = [PALETTE["cyan"], PALETTE["purple"], PALETTE["amber"]]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:.0f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f}<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 115], showticklabels=False)
    return _layout(fig, height)


def importance_bars(rows: list[dict[str, Any]], height: int = 520) -> go.Figure:
    """Horizontal feature importance, most important on top."""
    ordered = list(reversed(rows[:20]))
    fig = go.Figure(
        go.Bar(
            x=[r["importance"] for r in ordered],
            y=[r["feature"] for r in ordered],
            orientation="h",
            marker=dict(color=PALETTE["cyan"]),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="share of importance")
    return _layout(fig, height)


def leaderboard_bars(rows: list[dict[str, Any]], metric: str, height: int = 320) -> go.Figure:
    """Bar chart of the primary metric per model version, coloured by tag."""
    labels = [f"{r['algo']} v{r['version_id']}" for r in rows]
    values = [r["cv_mean"] or 0.0 for r in rows]
    colors = [
        PALETTE["cyan"]
        if r["tag"] == "champion"
        else PALETTE["purple"]
        if r["tag"] == "challenger"
        else PALETTE["muted"]
        for r in rows
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors),
            error_y=dict(
                type="data", array=[r["cv_std"] or 0.0 for r in rows], color=PALETTE["muted"]
            ),
            hovertemplate="%{x}: %{y:.4f}<extra></extra>",
        )
    )
    fig.update_yaxes(title=f"CV {metric}")
    return _layout(fig, height)


def shap_waterfall(
    base: float, contributions: list[dict[str, Any]], output: float, height: int = 460
) -> go.Figure:
    """SHAP waterfall: base value, each feature's push, then the model output."""
    labels = ["base value"] + [c["label"] for c in contributions] + ["model output"]
    values = [base] + [c["contribution"] for c in contributions] + [output]
    measures = ["absolute"] + ["relative"] * len(contributions) + ["total"]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=labels,
            x=values,
            measure=measures,
            connector=dict(line=dict(color=PALETTE["border"])),
            increasing=dict(marker=dict(color=PALETTE["crimson"])),
            decreasing=dict(marker=dict(color=PALETTE["cyan"])),
            totals=dict(marker=dict(color=PALETTE["purple"])),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="contribution to model output (log-odds for classification)")
    return _layout(fig, height)
