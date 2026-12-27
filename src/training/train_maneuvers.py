"""Train two independent maneuver classifiers, then evaluate the saved artifact."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import sklearn

from src.config import DEFAULT, ROOT, load_config
from src.data.loader import synthetic_source
from src.data.maneuvers import examples, expanded_splits
from src.metrics.classification_metrics import evaluate
from src.models.classifier import fit_forests, load_models, save_models


def train(cfg, output):
    splits = expanded_splits(cfg)

    def build(part):
        group = examples(synthetic_source(splits[part], cfg), cfg)
        print(f"{part}: {len(splits[part])} recordings, {len(group.x)} rows", flush=True)
        return group

    training, validation = build("train"), build("validation")
    models = fit_forests(training, validation, cfg)
    path = output / "checkpoints/maneuvers.npz"
    save_models(path, models, cfg)
    print(f"Saved {path} ({path.stat().st_size} bytes)", flush=True)
    test = build("test")
    out = output / "reports/maneuvers"
    out.mkdir(exist_ok=True, parents=True)
    run = {
        "source": "synthetic",
        "config": asdict(cfg),
        "scenes": splits,
        "rows": dict(zip(splits, [len(g.x) for g in (training, validation, test)])),
        "sklearn": sklearn.__version__,
        "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    return evaluate(load_models(path, cfg), test, cfg, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT, type=Path)
    parser.add_argument("--output", default=ROOT, type=Path)
    parser.add_argument("--split-repeats", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.split_repeats is not None:
        cfg = replace(cfg, maneuvers={**cfg.maneuvers, "split_repeats": args.split_repeats})
    print(train(cfg, args.output).to_string(index=False))


if __name__ == "__main__":
    main()
