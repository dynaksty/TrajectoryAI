"""Fit and calibrate maneuver classifiers on independent NGSIM I-80 recordings."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.config import DEFAULT, ROOT, load_config
from src.data.highway import ngsim
from src.data.highway_sample import RAW, SPLITS, i24_sample, verify
from src.data.maneuvers import examples
from src.metrics.classification_metrics import evaluate
from src.models.classifier import fit_forests, load_models, save_models
from src.training.highway import experiment_config


def label_audit(scenes, cfg):
    """Diagnostic only. A brief boundary crossing may not be a completed maneuver."""
    windows = changes = returns = 0
    speeds = []
    for scene in scenes:
        for _, track in scene.groupby("id"):
            lane, speed = track.lane.to_numpy(), track.vx.to_numpy()
            for stop in range(cfg.past, len(lane) - cfg.future + 1, cfg.data["stride"]):
                future = lane[stop : stop + cfg.future]
                now = lane[stop - 1]
                changed = np.any(future != now)
                windows += 1
                speeds.append(speed[stop - 1])
                changes += int(changed)
                returns += int(changed and future[-1] == now)
    if not windows:
        raise ValueError("No complete windows to audit")
    return {
        "windows": windows,
        "crossed": changes,
        "ended_in_original_lane": returns,
        "median_vx_mps": np.median(speeds),
    }


def train(cfg, raw, output, *, include_i24=True):
    hashes = verify(raw, include_i24=include_i24)
    seen, counts, audit = set(), {}, []

    def group(part):
        if part == "I-24":
            scenes = [i24_sample(raw, cfg.hz)]
        else:
            scenes = [ngsim(raw / "ngsim" / f"{name}.csv", cfg.hz) for name in SPLITS[part]]
        for scene in scenes:
            name = scene.scene.iat[0]
            if name in seen:
                raise ValueError(f"Recording appears twice: {name}")
            seen.add(name)
        audit.append({"split": part, **label_audit(scenes, cfg)})
        data = examples(scenes, cfg)
        counts[part] = len(data.x)
        print(part, counts[part], "rows across all horizons", flush=True)
        return data

    models = fit_forests(group("train"), group("validation"), cfg)
    path = output / "maneuvers.npz"
    save_models(path, models, cfg)
    models = load_models(path, cfg)
    tables = []
    for site in ("US-101", "I-24") if include_i24 else ("US-101",):
        table = evaluate(models, group(site), cfg, output / site, save_curves=True, source=site)
        tables.append(table.assign(test=site))
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "label_audit.csv", index=False)
    metadata = {
        "config": asdict(cfg),
        "sha256": hashes,
        "sklearn": sklearn.__version__,
        "splits": SPLITS,
        "rows": counts,
        "weights": sha256(path.read_bytes()).hexdigest(),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/highway/maneuvers")
    parser.add_argument("--ngsim-only", action="store_true")
    args = parser.parse_args()
    cfg = experiment_config(load_config(args.config), args.stride, device="cpu")
    print(
        train(cfg, args.raw, args.output, include_i24=not args.ngsim_only).to_string(
            index=False
        )
    )
