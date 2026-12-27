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


def evaluate(network, test, cfg, out: Path):
    out.mkdir(exist_ok=True, parents=True)
    t = cfg.future
    hz = cfg.hz
    h = test.history
    batch_size = cfg.training["batch_size"]
    predictors = {
        "CV": lambda x: cv.predict([0, 0], x[-1, 2:4], t, hz),
        "CA": lambda x: ca.predict([0, 0], x[-1, 2:4], x[-1, 4:6], t, hz),
        "LSTM": lambda x: network.batch(x[None])[0],
    }
    per_scene = []
    rows, curves = [], {"seconds": np.arange(1, t + 1) / hz}
    for name, predict in predictors.items():
        if name == "LSTM":
            pred = np.concatenate(
                [network.batch(h[i : i + batch_size]) for i in range(0, len(h), batch_size)]
            )
        else:
            pred = np.stack([predict(x) for x in h])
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
        curves[name] = distances(pred, test.target).mean(axis=0)
        # One item at a time, including normalization and transfers for LSTM.
        predict(h[0])
        times = []
        for x in h[:100]:
            start = perf_counter()
            predict(x)
            times.append((perf_counter() - start) * 1000)
        rows.append(
            {
                "model": name,
                **metric,
                "median_ms": np.median(times),
                "mad_ms": median_abs_deviation(times),
            }
        )
    pd.DataFrame(per_scene).to_csv(out / "by_scene.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "horizon.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for name, color in zip(predictors, ["#2369b1", "#bf6611", "#028565"]):
        ax.plot(curves["seconds"], curves[name], color=color, label=name, linewidth=2.2)
    ax.set(
        title="Synthetic highway · held-out scenes",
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
