"""Static comparison for the repository, generated from the numerical tables."""

from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

COLORS = {"CV": "#63798b", "CA": "#cc6e28", "LSTM": "#3561ae", "Interaction LSTM": "#008270"}


def comparison_figure(tables, path):
    curves = tables["horizon"]
    intervals = tables["intervals"].query("metric == 'ADE'").sort_values("delta_m")
    rows = intervals[intervals.kind != "all"]
    overall = intervals[intervals.kind == "all"].iloc[0]
    fig = Figure(figsize=(12, 5.3), facecolor="#f5f8fa")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.04]})
    fig.subplots_adjust(left=0.067, right=0.97, top=0.75, bottom=0.18, wspace=0.44)
    ink = "#162d43"
    fig.text(
        0.037,
        0.913,
        "TrajectoryAI   /   Synthetic highway",
        color=ink,
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.038,
        0.855,
        f"{int(overall.recordings)} test recordings    •    "
        f"{int(overall.training_seeds)} paired training seeds    •    "
        "95% bootstrap intervals",
        color="#455e73",
        fontsize=11,
    )
    for ax in (left, right):
        ax.set_facecolor("#f5f8fa")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#395066", labelsize=10)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    left.set_title(
        "Mean position error by horizon, m", loc="left", color=ink, pad=12, weight="bold"
    )
    left.grid(axis="y", color="#dce4eb")
    for model, color in COLORS.items():
        left.plot(
            curves.seconds,
            curves[model],
            lw=2.3,
            color=color,
            label=model,
            linestyle="--" if model == "LSTM" else "-",
        )
    left.set_xlim(0, curves.seconds.max())
    left.set_ylim(bottom=0)
    left.xaxis.set_major_formatter(FormatStrFormatter("%g s"))
    left.legend(loc="upper left", frameon=False, labelcolor=ink)
    right.set_title("Difference in ADE, m", loc="left", color=ink, pad=12, weight="bold")
    right.grid(axis="x", color="#dce4eb")
    right.axvline(0, color="#96aabc", lw=1)
    names = []
    for i, row in enumerate([*rows.itertuples(), overall]):
        names.append(
            "Overall" if row.kind == "all" else row.kind.replace("_", " ").capitalize()
        )
        color = (
            ink
            if row.kind == "all"
            else COLORS["Interaction LSTM" if row.delta_m < 0 else "CA"]
        )
        right.plot([row.low_m, row.high_m], [i, i], color=color, lw=2.5, solid_capstyle="round")
        right.scatter(
            row.delta_m,
            i,
            color=color,
            s=64 if row.kind == "all" else 38,
            edgecolor="white",
            zorder=3,
        )
    right.set_yticks(range(len(names)), names)
    right.invert_yaxis()
    right.axhline(len(names) - 1.5, color="#cbd8e1", lw=1)
    fig.text(
        0.037,
        0.045,
        "Negative differences favor Interaction LSTM. Positive differences favor LSTM.",
        color="#455e73",
        fontsize=10,
    )
    fig.savefig(path, dpi=150)
