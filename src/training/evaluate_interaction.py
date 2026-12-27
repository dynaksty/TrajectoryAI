"""Reproduce the paired comparison from its manifest and two saved checkpoints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from src.config import ROOT, Config, Road
from src.data.dataset import windows
from src.data.loader import synthetic_source, synthetic_splits
from src.inference.network import NeuralForecast
from src.training.evaluate import evaluate


def compare_scenes(out):
    """Match the two errors by recording. Negative deltas favor the context model."""
    import matplotlib.pyplot as plt

    rows = pd.read_csv(out / "by_scene.csv")
    paired = rows.pivot(index="scene", columns="model", values="ADE_m")
    paired = paired[["LSTM", "Interaction LSTM"]].copy()
    paired["delta_m"] = paired["Interaction LSTM"] - paired["LSTM"]
    paired.sort_values("delta_m", inplace=True)
    paired.to_csv(out / "ade_difference.csv")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    labels = [scene.removeprefix("synthetic-").rsplit("-", 1)[0] for scene in paired.index]
    values = paired.delta_m
    bars = ax.barh(
        range(len(values)),
        values,
        height=0.6,
        color=["#087e73" if d <= 0 else "#bd5924" for d in values],
    )
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#34435a", linewidth=1)
    ax.bar_label(bars, fmt="%+.3f", padding=4, fontsize=9)
    ax.margins(x=0.19)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set(
        title="Synthetic test recordings  ·  Change in ADE (m)",
        xlabel="Interaction LSTM − LSTM    /    Negative values favor Interaction LSTM",
    )
    fig.savefig(out / "ade_difference.png", dpi=150)
    plt.close(fig)


def replay(run_path, weights, device, out):
    run = json.loads(run_path.read_text(encoding="utf-8"))
    settings = run["config"]
    cfg = Config(simulation=Road(**settings.pop("simulation")), **settings)
    keys = synthetic_splits(cfg)
    # JSON encodes the (scenario, seed) pairs as lists.
    expected = {k: [list(pair) for pair in v] for k, v in keys.items()}
    if run["source"] != "synthetic" or run["scenes"] != expected:
        raise ValueError("Unexpected data source or recording split")

    def load(name):
        path = weights / f"{name}.pt"
        if sha256(path.read_bytes()).hexdigest() != run["models"][name]["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
        network = NeuralForecast(path, cfg, device)
        if network.seed != cfg.seed or network.interaction != (name == "interaction_lstm"):
            raise ValueError(f"Wrong training seed or architecture for {name}")
        return network

    ego, interaction = load("lstm"), load("interaction_lstm")
    test = windows(synthetic_source(keys["test"], cfg), cfg, with_neighbors=True)
    if len(test.target) != run["windows"]["test"]:
        raise ValueError("Unexpected number of test windows")
    table = evaluate(ego, test, cfg, out, interaction)
    compare_scenes(out)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "demo/interaction/run.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "demo")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/interaction_replay")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(replay(args.run, args.weights, args.device, args.output).to_string(index=False))
