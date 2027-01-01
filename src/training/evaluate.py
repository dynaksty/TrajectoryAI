"""Replay a recorded test split and evaluate the saved model without fitting."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

from src.config import ROOT, Config, Road
from src.data.dataset import windows
from src.data.loader import synthetic_source
from src.inference.network import NeuralForecast
from src.metrics.trajectory_metrics import distances, scores
from src.models import constant_acceleration as ca
from src.models import constant_velocity as cv


def evaluate(
    network,
    test,
    cfg,
    out: Path,
    interaction=None,
    *,
    title="Synthetic highway · held-out scenes",
):
    out.mkdir(exist_ok=True, parents=True)
    t = cfg.future
    hz = cfg.hz
    h = test.history
    batch_size = cfg.training["batch_size"]
    predictors = {
        "CV": lambda i: cv.predict([0, 0], h[i, -1, 2:4], t, hz),
        "CA": lambda i: ca.predict([0, 0], h[i, -1, 2:4], h[i, -1, 4:6], t, hz),
        "LSTM": lambda i: network.batch(h[i]),
    }
    if interaction is not None:
        if test.context is None:
            raise ValueError("Missing test context")
        predictors["Interaction LSTM"] = lambda i: interaction.batch(h[i], test.context[i])
    per_scene = []
    window_errors = {}
    rows, curves = [], {"seconds": np.arange(1, t + 1) / hz}
    for name, predict in predictors.items():
        if name in ("LSTM", "Interaction LSTM"):
            pred = np.concatenate(
                [predict(slice(i, i + batch_size)) for i in range(0, len(h), batch_size)]
            )
        else:
            pred = np.stack([predict(i) for i in range(len(h))])
        metric = scores(pred, test.target, hz)
        for scene in np.unique(test.scenes):
            selected = test.scenes == scene
            per_scene.append(
                {
                    "model": name,
                    "scene": str(scene),
                    "windows": int(selected.sum()),
                    **scores(pred[selected], test.target[selected], hz),
                }
            )
        error = distances(pred, test.target)
        curves[name] = error.mean(axis=0)
        if interaction is not None and name in ("LSTM", "Interaction LSTM"):
            window_errors[f"{name} ADE_m"] = error.mean(axis=1)
            window_errors[f"{name} FDE_m"] = error[:, -1]

        # One item at a time, including normalization and transfers for LSTM.
        def single(i):
            return predict(slice(i, i + 1) if name in ("LSTM", "Interaction LSTM") else i)

        single(0)
        times = []
        for i in range(min(len(h), 100)):
            start = perf_counter()
            single(i)
            times.append((perf_counter() - start) * 1000)
        rows.append(
            {
                "model": name,
                **metric,
                "median_ms": np.median(times),
                "mad_ms": median_abs_deviation(times),
            }
        )
    if window_errors:
        keys = {"scene": test.scenes, "vehicle_id": test.vehicle_ids, "frame": test.frames}
        paired = pd.DataFrame({**keys, **window_errors})
        paired["delta_m"] = paired["Interaction LSTM ADE_m"] - paired["LSTM ADE_m"]
        paired.to_csv(out / "windows.csv", index=False, float_format="%.8f")
    pd.DataFrame(per_scene).to_csv(out / "by_scene.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "horizon.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for name, color in zip(predictors, ["#2369b1", "#bf6611", "#028565", "#923fad"]):
        ax.plot(curves["seconds"], curves[name], color=color, label=name, linewidth=2.2)
    ax.set(
        title=title,
        xlabel="Forecast horizon (s)",
        ylabel="Mean displacement error (m)",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.22)
    fig.savefig(out / "errors.png", dpi=150)
    plt.close(fig)
    return table


def replay(run_path, checkpoint, device, out):
    run = json.loads(run_path.read_text(encoding="utf-8"))
    settings = run["config"]
    cfg = Config(simulation=Road(**settings.pop("simulation")), **settings)
    keys = run["scenes"]["test"]
    net = NeuralForecast(checkpoint, cfg, device)
    if net.seed != cfg.seed:
        raise ValueError("The training run and checkpoint have different seeds.")
    test = windows(synthetic_source(keys, cfg), cfg)
    if len(test.target) != run["windows"]["test"]:
        raise ValueError("Cannot reproduce the expected number of windows")
    return evaluate(net, test, cfg, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "demo/run.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "demo/lstm.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/replay")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(replay(args.run, args.weights, args.device, args.output).to_string(index=False))
