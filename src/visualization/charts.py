import numpy as np
import plotly.graph_objects as go


def error_chart(errors, hz, *, selected=None, reference=None, other=None):
    """Compare pointwise displacement errors from exactly the same observation."""
    seconds = np.arange(1, len(errors) + 1) / hz
    fig = go.Figure()
    peak = max(errors)
    if reference is not None:
        peak = max(peak, max(reference))
        fig.add_scatter(
            x=seconds,
            y=reference,
            name=other,
            mode="lines",
            line=dict(color="#bba4ff", width=2, dash="dot"),
            hovertemplate="%{y:.3f} м<extra></extra>",
        )
    fig.add_scatter(
        x=seconds,
        y=errors,
        name=selected,
        mode="lines+markers",
        line=dict(color="#ffae57", width=2),
        marker=dict(size=4),
        fill="tozeroy",
        fillcolor="rgba(255,174,87,.09)",
        hovertemplate="%{y:.3f} м<extra></extra>",
    )
    fig.update_layout(
        height=166,
        margin=dict(l=50, r=22, t=8, b=30),
        showlegend=False,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#abbed4", size=12),
        xaxis=dict(ticksuffix=" с", rangemode="tozero"),
        yaxis=dict(ticksuffix=" м", rangemode="tozero", range=[0, max(0.5, peak * 1.1)]),
    )
    fig.update_xaxes(gridcolor="#273444")
    fig.update_yaxes(gridcolor="#273444")
    return fig
