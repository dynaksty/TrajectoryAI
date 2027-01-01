"""One-vs-rest PR curves, per-class scores and horizon-specific confusion matrices."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
)

from src.data.maneuvers import AXES


def classification_scores(y, probabilities, classes):
    y = np.asarray(y)
    p = np.asarray(probabilities)
    labels = np.arange(len(classes))
    if (
        y.ndim != 1
        or len(y) == 0
        or p.shape != (len(y), len(classes))
        or not np.isin(y, labels).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Invalid labels or class probabilities")
    pred = p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y, pred, labels=labels)
    summary = {
        "windows": len(y),
        "accuracy": accuracy_score(y, pred),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "log_loss": log_loss(y, p, labels=labels),
        "always_keep_or_constant_accuracy": float(np.mean(y == 0)),
    }
    rows = []
    for i, name in enumerate(classes):
        pr_auc = ap = np.nan
        if 0 < support[i] < len(y):
            pp, rr, _ = precision_recall_curve(y == i, p[:, i])
            pr_auc = auc(rr, pp)
            ap = average_precision_score(y == i, p[:, i])
        rows.append(
            {
                "class": name,
                "support": support[i],
                "predicted": matrix[:, i].sum(),
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "pr_auc": pr_auc,
                "average_precision": ap,
            }
        )
    return summary, rows, matrix


def evaluate(models, test, cfg, out: Path, *, save_curves=False, source="synthetic test"):
    out.mkdir(exist_ok=True, parents=True)
    summary, detail, confusion = [], [], []
    plots, curves = {}, {}
    motion = []
    for axis, (name, classes) in enumerate(AXES.items()):
        for k in cfg.horizons:
            mask = test.steps == k
            y = test.y[mask, axis]
            p = models[name].probabilities(test.x[mask])
            totals, rows, cm = classification_scores(y, p, classes)
            key = {"axis": name, "horizon_s": k / cfg.hz}
            summary.append({**key, **totals})
            detail.extend([{**key, **r} for r in rows])
            for i, actual in enumerate(classes):
                for j, predicted in enumerate(classes):
                    confusion.append(
                        {**key, "actual": actual, "predicted": predicted, "count": cm[i, j]}
                    )
            if name == "lateral":
                # Does the classifier identify lane transitions when side motion is still small?
                visible = test.peak_abs_vy[mask] >= 0.1
                pred = p.argmax(axis=1)
                for group, select in (
                    ("below_0.1_mps", ~visible),
                    ("at_least_0.1_mps", visible),
                ):
                    for i in (1, 2):
                        positives = int(np.sum(select & (y == i)))
                        hits = int(np.sum(select & (y == i) & (pred == i)))
                        motion.append(
                            {
                                **key,
                                "peak_abs_vy": group,
                                "class": classes[i],
                                "support": positives,
                                "correct": hits,
                                "false_positive": int(np.sum(select & (y != i) & (pred == i))),
                                "recall": hits / positives if positives else np.nan,
                            }
                        )
            if save_curves:
                for i in (1, 2):
                    if 0 < (y == i).sum() < len(y):
                        pp, rr, _ = precision_recall_curve(y == i, p[:, i])
                        # Keep endpoints of vertical segments. Their area is exactly zero.
                        changed = np.diff(rr) != 0
                        keep = np.r_[True, changed] | np.r_[changed, True]
                        curves[f"{classes[i]}_{k}"] = np.stack([rr[keep], pp[keep]])
            if k == cfg.future:
                plots[name] = (cm, y, p)
    table = pd.DataFrame(summary)
    table.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "classes.csv", index=False)
    pd.DataFrame(confusion).to_csv(out / "confusion.csv", index=False)
    pd.DataFrame(motion).to_csv(out / "motion.csv", index=False)
    if save_curves:
        np.savez_compressed(out / "curves.npz", **curves)
    plot_results(plots, cfg.forecast_s, out / "performance.png", source)
    return table


def plot_results(plots, horizon, path, source="synthetic test"):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 7.5), layout="constrained")
    grid = fig.subplots(2, 2)
    fig.suptitle(f"Maneuver prediction  /  {horizon:g} s  /  {source}", fontweight="bold")
    for idx, (name, (cm, y, p)) in enumerate(plots.items()):
        ax, pr = grid[idx]
        labels = ("Keep", "Left", "Right") if idx == 0 else ("Steady", "Accel.", "Decel.")
        fraction = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(fraction, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Prediction",
            ylabel="Actual",
            title=f"{name.capitalize()} · counts by true class",
        )
        for (i, j), value in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if fraction[i, j] > 0.55 else "#243555",
            )
        for i, col in zip((1, 2), ("#1466af", "#bc571a")):
            if 0 < np.sum(y == i) < len(y):
                pp, rr, _ = precision_recall_curve(y == i, p[:, i])
                pr.plot(rr, pp, color=col, lw=2, label=f"{labels[i]}  ·  AUC {auc(rr, pp):.3f}")
        pr.set(
            xlim=(0, 1.01),
            ylim=(0, 1.04),
            xlabel="Recall",
            ylabel="Precision",
            title="Precision–recall · one vs. rest",
        )
        pr.grid(alpha=0.22)
        if pr.lines:
            pr.legend(loc="lower left", frameon=True)
    fig.savefig(path, dpi=130)
