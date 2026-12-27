"""Fit both LSTMs on the exact same windows and select each by validation loss."""

import json
from dataclasses import asdict
from hashlib import sha256

import torch

from src.data.dataset import prepare
from src.inference.network import device_for
from src.training.evaluate_interaction import replay
from src.training.train import fit, training_options


def fit_pair(cfg, output):
    device = device_for(cfg.training["device"])
    groups, normalizer, splits = prepare(cfg, with_neighbors=True)
    out = output / "reports/interaction"
    out.mkdir(exist_ok=True, parents=True)
    runs = {}
    for name in ("lstm", "interaction_lstm"):
        print(f"Training {name} on {device}", flush=True)
        path = output / "checkpoints" / f"{name}.pt"
        log, epoch = fit(cfg, groups, normalizer, path, interaction=name == "interaction_lstm")
        log.to_csv(out / f"{name}_training.csv", index=False)
        runs[name] = {"best_epoch": epoch, "sha256": sha256(path.read_bytes()).hexdigest()}
    manifest = {
        "source": "synthetic",
        "config": asdict(cfg),
        "scenes": splits,
        "windows": {k: len(v.history) for k, v in groups.items()},
        "models": runs,
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    (out / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def main():
    cfg, output = training_options(__doc__)
    out = fit_pair(cfg, output)
    table = replay(out / "run.json", output / "checkpoints", cfg.training["device"], out)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
