"""Train paired networks on a fixed split, then score them on fresh recordings."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.config import DEFAULT, ROOT, load_config
from src.data.dataset import windows
from src.data.loader import synthetic_source, synthetic_splits
from src.data.maneuvers import expanded_splits
from src.data.preprocessing import Normalizer
from src.inference.network import device_for
from src.simulation.scenarios import SCENARIOS
from src.training.train import fit

STUDY = ROOT / "configs/study.yaml"
DEFAULT_OUTPUT = ROOT / "reports/study"
ARCHITECTURES = {"LSTM": "lstm.pt", "Interaction LSTM": "interaction_lstm.pt"}


def plan(cfg, options):
    """Keep the original train/validation sets. Exclude all earlier scene seeds."""
    seeds = options["training_seeds"]
    count = options["test_per_kind"]
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("At least two distinct training seeds are required")
    if count < 2 or options["bootstrap_draws"] < 100:
        raise ValueError("Use at least two recordings per kind and 100 bootstrap draws")
    parts = synthetic_splits(cfg)
    # Include the bundled experiments even when using a smaller custom split.
    reserved = set()
    for path in (ROOT / "demo/interaction/run.json", ROOT / "demo/maneuvers/run.json"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        reserved.update(seed for group in saved["scenes"].values() for _, seed in group)
    for split in (parts, expanded_splits(cfg)):
        reserved.update(seed for group in split.values() for _, seed in group)
    rng = np.random.default_rng(options["test_seed"])
    test = []
    for kind in SCENARIOS:
        for _ in range(count):
            seed = int(rng.integers(0, 2**31 - 1))
            while seed in reserved:
                seed = int(rng.integers(0, 2**31 - 1))
            reserved.add(seed)
            test.append((kind, seed))
    return {**parts, "test": test}


def train_study(cfg, options, output):
    split = plan(cfg, options)
    device = device_for(cfg.training["device"])
    groups = {
        group: windows(synthetic_source(split[group], cfg), cfg, with_neighbors=True)
        for group in ("train", "validation")
    }
    norm = Normalizer.fit(groups["train"].history)
    logs, models = [], []
    for seed in options["training_seeds"]:
        # Only fit sees this seed. The simulator always uses the fixed split above.
        for model, filename in ARCHITECTURES.items():
            path = output / "checkpoints" / str(seed) / filename
            print(f"Seed {seed} | {model} | {device}", flush=True)
            log, epoch = fit(
                replace(cfg, seed=seed),
                groups,
                norm,
                path,
                interaction=model == "Interaction LSTM",
            )
            logs.append(log.assign(seed=seed, model=model))
            models.append(
                dict(
                    seed=seed,
                    model=model,
                    best_epoch=epoch,
                    sha256=sha256(path.read_bytes()).hexdigest(),
                )
            )
    pd.concat(logs).to_csv(output / "training.csv", index=False)
    manifest = {
        "source": "synthetic",
        "config": asdict(cfg),
        "options": options,
        "scenes": split,
        "models": models,
        "windows": {k: len(v.history) for k, v in groups.items()},
        "device": str(device),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    from src.training.evaluate_study import replay

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"))
    parser.add_argument("--quick", action="store_true", help="Small isolated pipeline check")
    parser.add_argument(
        "--skip-classifiers",
        action="store_true",
        help="Trajectory models only, e.g. for custom sampling rates",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    opts = yaml.safe_load(args.study.read_text(encoding="utf-8"))
    if args.device:
        cfg.training["device"] = args.device
    if args.quick:
        cfg.data.update(scenes_per_kind=3, max_cars=2, stride=9)
        cfg.training.update(epochs=2)
        opts.update(
            training_seeds=opts["training_seeds"][:2], test_per_kind=2, bootstrap_draws=200
        )
    folder = args.output or (ROOT / "reports/study_quick" if args.quick else DEFAULT_OUTPUT)
    train_study(cfg, opts, folder)
    replay(folder, folder, cfg.training["device"], not args.skip_classifiers)


if __name__ == "__main__":
    main()
