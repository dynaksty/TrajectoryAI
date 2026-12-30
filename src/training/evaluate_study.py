"""Re-evaluate a saved multi-seed experiment without retraining any networks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.config import ROOT, Config, Road
from src.data.dataset import windows
from src.data.loader import synthetic_source
from src.data.maneuvers import examples
from src.inference.network import NeuralForecast, device_for
from src.metrics.classification_metrics import evaluate as evaluate_forests
from src.metrics.comparison import write_tables
from src.metrics.trajectory_metrics import distances
from src.models import constant_acceleration as ca
from src.models import constant_velocity as cv
from src.models.classifier import DEMO_MODEL, load_models
from src.training.study import ARCHITECTURES, DEFAULT_OUTPUT, plan


def read_run(folder):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    settings = run["config"].copy()
    cfg = Config(simulation=Road(**settings.pop("simulation")), **settings)
    expected = plan(cfg, run["options"])
    actual = {part: [tuple(key) for key in group] for part, group in run["scenes"].items()}
    if run["source"] != "synthetic" or actual != expected:
        raise ValueError("Unexpected data split")
    records = {(m["seed"], m["model"]): m for m in run["models"]}
    pairs = {(s, m) for s in run["options"]["training_seeds"] for m in ARCHITECTURES}
    if set(records) != pairs or len(records) != len(run["models"]):
        raise ValueError("Missing or repeated checkpoint")
    return cfg, run, records


def measure(predict, size):
    """Warm the predictor then time one prepared window at a time, in milliseconds."""
    predict(0)
    times = []
    for i in np.linspace(0, size - 1, min(100, size), dtype=int):
        start = perf_counter()
        predict(i)
        times.append(1000 * (perf_counter() - start))
    return times


def forecast_errors(cfg, test, run, records, folder, device):
    h = test.history
    errors, timings = {}, {}
    baselines = {
        "CV": lambda i: cv.predict([0, 0], h[i, -1, 2:4], cfg.future, cfg.hz),
        "CA": lambda i: ca.predict([0, 0], h[i, -1, 2:4], h[i, -1, 4:6], cfg.future, cfg.hz),
    }
    for model, predict in baselines.items():
        pred = np.stack([predict(i) for i in range(len(h))])
        errors[model] = distances(pred, test.target)[None]
        timings[model] = measure(predict, len(h))

    bs = cfg.training["batch_size"]
    for model, filename in ARCHITECTURES.items():
        err, times = [], []
        for seed in run["options"]["training_seeds"]:
            path = folder / "checkpoints" / str(seed) / filename
            if sha256(path.read_bytes()).hexdigest() != records[seed, model]["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch for {model} seed {seed}")
            net = NeuralForecast(path, cfg, device)
            if net.seed != seed or net.interaction != (model == "Interaction LSTM"):
                raise ValueError("Checkpoint metadata mismatch")

            def batch(i, length):
                selection = slice(i, i + length)
                context = test.context[selection] if net.interaction else None
                return net.batch(h[selection], context)

            pred = np.concatenate([batch(i, bs) for i in range(0, len(h), bs)])
            err.append(distances(pred, test.target))
            times.extend(measure(lambda i: batch(i, 1), len(h)))
        errors[model] = np.stack(err)
        timings[model] = times
    return errors, timings


def classifier_report(cfg, keys, output):
    """Evaluate the frozen, previously calibrated forests on the new recordings."""
    recorded = json.loads(
        (DEMO_MODEL.parent / "maneuvers/run.json").read_text(encoding="utf-8")
    )
    checksum = sha256(DEMO_MODEL.read_bytes()).hexdigest()
    if checksum != recorded["checkpoint_sha256"]:
        raise ValueError("Bundled maneuver checkpoint checksum mismatch")
    models = load_models(DEMO_MODEL, cfg)
    test = examples(synthetic_source(keys, cfg), cfg)
    evaluate_forests(models, test, cfg, output / "maneuvers", save_curves=True)
    return checksum


def replay(folder, output, device="cpu", classifiers=True):
    cfg, run, records = read_run(folder)
    device = str(device_for(device))
    keys = run["scenes"]["test"]
    test = windows(synthetic_source(keys, cfg), cfg, with_neighbors=True)
    if len(set(test.scenes)) != len(keys):
        raise ValueError("Missing test recordings")
    print(f"{len(keys)} recordings | {len(test.history)} windows | {device}", flush=True)
    errors, timings = forecast_errors(cfg, test, run, records, folder, device)
    output.mkdir(exist_ok=True, parents=True)
    tables = write_tables(test, errors, timings, cfg, run, output)
    info = {
        "test_windows": len(test.history),
        "test_recordings": len(keys),
        "device": device,
        "torch": str(torch.__version__),
        "single_window_calls": {k: len(v) for k, v in timings.items()},
        "run_sha256": sha256((folder / "run.json").read_bytes()).hexdigest(),
    }
    if classifiers:
        info["classifier_sha256"] = classifier_report(cfg, keys, output)
    from src.visualization.study import comparison_figure

    comparison_figure(tables, output / "comparison.png")
    (output / "evaluation.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(tables["metrics"].to_string(index=False))
    print(tables["intervals"].query("kind == 'all'").to_string(index=False))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "demo/study")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT.parent / "study_replay")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--skip-classifiers", action="store_true")
    args = parser.parse_args()
    replay(args.run, args.output, args.device, not args.skip_classifiers)
