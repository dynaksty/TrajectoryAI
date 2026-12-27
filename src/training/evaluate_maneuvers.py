"""Reproduce the maneuver tables and plots without fitting any estimators."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from src.config import ROOT, Config, Road
from src.data.loader import synthetic_source
from src.data.maneuvers import examples, expanded_splits
from src.metrics.classification_metrics import evaluate
from src.models.classifier import DEMO_MODEL, load_models


def replay(run_path, weights, output):
    run = json.loads(run_path.read_text(encoding="utf-8"))
    settings = run["config"]
    cfg = Config(simulation=Road(**settings.pop("simulation")), **settings)
    if sha256(weights.read_bytes()).hexdigest() != run["checkpoint_sha256"]:
        raise ValueError("This checkpoint does not match the recorded run")
    keys = expanded_splits(cfg)
    recorded = {
        part: [tuple(key) for key in entries] for part, entries in run["scenes"].items()
    }
    if keys != recorded:
        raise ValueError("Split manifest differs from the recorded run")
    test = examples(synthetic_source(keys["test"], cfg), cfg)
    if len(test.x) != run["rows"]["test"]:
        raise ValueError("Test window count differs from the recorded run")
    return evaluate(load_models(weights, cfg), test, cfg, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "demo/maneuvers/run.json")
    parser.add_argument("--weights", type=Path, default=DEMO_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/maneuvers_replay")
    args = parser.parse_args()
    print(replay(args.run, args.weights, args.output).to_string(index=False))
