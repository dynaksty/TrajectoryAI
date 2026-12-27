"""Train one compact ego-history LSTM and compare it with both analytical baselines."""

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import DEFAULT, ROOT, load_config
from src.data.dataset import prepare
from src.data.features import FEATURES, NEIGHBOR_FEATURES, SLOTS
from src.data.preprocessing import NeighborNormalizer
from src.inference.network import CHECKPOINT, NeuralForecast, device_for
from src.models.interaction_lstm import InteractionLSTM
from src.models.lstm import TrajectoryLSTM
from src.training.evaluate import evaluate
from src.training.losses import trajectory_loss


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def epoch_loss(model, loader, device, params, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for x, v, y, *extra in loader:
            x, v, y = x.to(device), v.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = trajectory_loss(
                model(x, v, *(a.to(device) for a in extra)),
                y,
                params["lateral_weight"],
                params["huber_beta"],
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip"])
                optimizer.step()
            total += loss.item() * len(x)
    return total / len(loader.dataset)


def fit(cfg, groups, normalizer, checkpoint, *, interaction=False):
    """Fit on train and select on validation. The test set is never read here."""
    params = cfg.training
    if params["epochs"] < 1 or params["patience"] < 1:
        raise ValueError("epochs and patience must be positive")
    if params["optimizer"] != "AdamW":
        raise ValueError("Supported optimizer: AdamW")
    seed_all(cfg.seed, params["cpu_threads"])
    device = device_for(params["device"])
    neighbor_norm = NeighborNormalizer.fit(groups["train"].context) if interaction else None
    loaders = {
        name: DataLoader(
            groups[name].tensors(normalizer, neighbor_norm),
            batch_size=params["batch_size"],
            shuffle=name == "train",
            num_workers=0,
        )
        for name in ("train", "validation")
    }
    architecture = InteractionLSTM if interaction else TrajectoryLSTM
    model = architecture(cfg.future, cfg.hz, **cfg.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    best, best_epoch, log = float("inf"), 0, []
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, params["epochs"] + 1):
        train_loss = epoch_loss(model, loaders["train"], device, params, optimizer)
        val_loss = epoch_loss(model, loaders["validation"], device, params)
        log.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        print(
            f"epoch {epoch:02d} | train {train_loss:.5f} | validation {val_loss:.5f}",
            flush=True,
        )
        if val_loss < best - params["min_delta"]:
            best, best_epoch = val_loss, epoch
            state = {
                "weights": model.state_dict(),
                "mean": torch.from_numpy(normalizer.mean),
                "scale": torch.from_numpy(normalizer.scale),
                "model": cfg.model,
                "hz": cfg.hz,
                "past": cfg.past,
                "future": cfg.future,
                "seed": cfg.seed,
                "epoch": epoch,
                "features": list(FEATURES),
            }
            if interaction:
                state.update(
                    {
                        "architecture": "interaction",
                        "slots": list(SLOTS),
                        "neighbor_features": list(NEIGHBOR_FEATURES),
                        "neighbor_mean": torch.from_numpy(neighbor_norm.mean),
                        "neighbor_scale": torch.from_numpy(neighbor_norm.scale),
                    }
                )
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(checkpoint)
        elif epoch - best_epoch >= params["patience"]:
            break
    return pd.DataFrame(log), best_epoch


def train(cfg, checkpoint=CHECKPOINT, reports=ROOT / "reports"):
    groups, normalizer, splits = prepare(cfg)
    device = device_for(cfg.training["device"])
    counts = {name: len(g.history) for name, g in groups.items()}
    print(f"Synthetic windows: {counts} | device: {device}", flush=True)
    reports.mkdir(parents=True, exist_ok=True)
    log, best_epoch = fit(cfg, groups, normalizer, checkpoint)
    log.to_csv(reports / "training.csv", index=False)
    metadata = {
        "source": "synthetic",
        "config": asdict(cfg),
        "scenes": splits,
        "windows": counts,
        "best_epoch": best_epoch,
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    (reports / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    network = NeuralForecast(checkpoint, cfg, str(device))
    table = evaluate(network, groups["test"], cfg, reports)
    print(f"Best epoch {best_epoch} | {checkpoint}")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return table


def training_options(description):
    """Read the same experiment options for either training entry point."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--scenes-per-kind", type=int)
    parser.add_argument("--max-cars", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT, help="Directory for checkpoints/ and reports/"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    opts = vars(args)

    def override(data):
        return {k: opts[k] if opts.get(k) is not None else v for k, v in data.items()}

    cfg = replace(cfg, training=override(cfg.training), data=override(cfg.data))
    return cfg, args.output


def main():
    cfg, output = training_options(__doc__)
    train(cfg, output / "checkpoints/lstm.pt", output / "reports")


if __name__ == "__main__":
    main()
