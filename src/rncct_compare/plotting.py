"""Generic aggregate-metric plot: interactive scatter with identity line.

Generalizes src/scripts/summarize_performance.py's matplotlib scatter into
a reusable, interactive Plotly figure driven by the AggregateMetric registry.
Colours follow the dark theme in assets/theme.css.
"""

import plotly.graph_objects as go

# keep in step with the CSS variables in assets/theme.css
_SURFACE = "#161a21"
_GRID = "#262c36"
_TEXT = "#d7dce3"
_MUTED = "#8b94a3"
_ACCENT = "#5cc8e0"
_FONT = '"Inter", "Ubuntu Sans", "Segoe UI", "Noto Sans", system-ui, sans-serif'


def default_scatter(
    case_ids: list[str],
    values_a: list[float],
    values_b: list[float],
    run_a_name: str,
    run_b_name: str,
    metric_label: str,
) -> go.Figure:
    fig = go.Figure()

    if values_a and values_b:
        lo = min(min(values_a), min(values_b))
        hi = max(max(values_a), max(values_b))
        pad = (hi - lo) * 0.05 if hi > lo else 1.0
        lo, hi = lo - pad, hi + pad
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line=dict(color=_MUTED, dash="dash", width=1),
                name="identity",
                hoverinfo="skip",
            )
        )
        fig.update_xaxes(range=[lo, hi])
        fig.update_yaxes(range=[lo, hi])

    fig.add_trace(
        go.Scatter(
            x=values_a,
            y=values_b,
            mode="markers",
            marker=dict(
                size=18,
                color=_ACCENT,
                opacity=0.9,
                line=dict(color=_SURFACE, width=1.5),
            ),
            text=case_ids,
            # short labels; the axis titles name the runs
            hovertemplate=(
                "<b>case %{text}</b><br>x: %{x:.3f}<br>y: %{y:.3f}<extra></extra>"
            ),
            name="cases",
        )
    )

    axis = dict(
        gridcolor=_GRID,
        zerolinecolor=_GRID,
        linecolor=_GRID,
        tickfont=dict(color=_MUTED),
        title_font=dict(color=_TEXT, size=13),
    )
    # Both axes share one range, so the identity line runs corner to corner.
    # The plot is not forced square: it fills the available space instead.
    fig.update_xaxes(
        title_text=f"A · {run_a_name}" if run_a_name else "",
        **axis,
    )
    fig.update_yaxes(
        title_text=f"B · {run_b_name}" if run_b_name else "",
        **axis,
    )
    fig.update_layout(
        title=dict(text=metric_label, font=dict(size=15, color=_TEXT), x=0.01),
        showlegend=False,
        paper_bgcolor=_SURFACE,
        plot_bgcolor=_SURFACE,
        font=dict(family=_FONT, color=_TEXT),
        hoverlabel=dict(
            bgcolor="#222833", bordercolor=_GRID, font=dict(color=_TEXT, size=16)
        ),
        margin=dict(l=70, r=24, t=44, b=56),
        # left drag pans; the wheel zooms at the cursor (scrollZoom in app.py)
        dragmode="pan",
        hovermode="closest",
        autosize=True,
    )
    return fig
