import numpy as np
import plotly.graph_objects as go


def error_chart(errors, hz):
    fig = go.Figure(
        go.Scatter(
            x=np.arange(1, len(errors) + 1) / hz,
            y=errors,
            mode="lines+markers",
            line=dict(color="#ffae57", width=2),
            marker=dict(size=4),
            fill="tozeroy",
            fillcolor="rgba(255,174,87,.09)",
            hovertemplate="%{x:.1f} с　%{y:.2f} м<extra></extra>",
        )
    )
    fig.update_layout(
        height=166,
        margin=dict(l=50, r=22, t=8, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#abbed4", size=12),
        xaxis=dict(ticksuffix=" с", rangemode="tozero"),
        yaxis=dict(ticksuffix=" м", rangemode="tozero", range=[0, max(0.5, max(errors) * 1.1)]),
    )
    fig.update_xaxes(gridcolor="#273444")
    fig.update_yaxes(gridcolor="#273444")
    return fig
