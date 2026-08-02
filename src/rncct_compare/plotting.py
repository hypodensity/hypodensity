"""Generic aggregate-metric plot: interactive scatter with identity line.

Generalizes src/scripts/summarize_performance.py's matplotlib scatter into
a reusable, interactive Plotly figure driven by the AggregateMetric registry.
"""

import plotly.graph_objects as go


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
                line=dict(color="firebrick", dash="dash"),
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
            marker=dict(size=9, color="steelblue"),
            text=case_ids,
            hovertemplate=(
                f"case %{{text}}<br>{run_a_name}: %{{x:.3f}}<br>{run_b_name}: %{{y:.3f}}<extra></extra>"
            ),
            name="cases",
        )
    )

    fig.update_layout(
        xaxis_title=f"{metric_label} -- {run_a_name}",
        yaxis_title=f"{metric_label} -- {run_b_name}",
        showlegend=False,
        template="plotly_white",
        height=650,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig
