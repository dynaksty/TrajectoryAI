"""Source adapters yield one entire recording at a time."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config
from src.simulation.generator import COLUMNS, generate_scene
from src.simulation.scenarios import SCENARIOS


def read_recording(path: Path, cfg: Config) -> pd.DataFrame:
    """Read a CSV in TrajectoryAI format. Raw highD files need a separate adapter."""
    frame = pd.read_csv(path)
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame[COLUMNS].isna().any().any() or frame.scene.nunique() != 1:
        raise ValueError("Expected one complete scene")
    data = frame.sort_values(["id", "frame"]).reset_index(drop=True)
    by_vehicle = data.groupby("id")
    if not (by_vehicle.frame.diff().dropna() == 1).all() or not np.allclose(
        by_vehicle.time.diff().dropna(), 1 / cfg.hz
    ):
        raise ValueError("Duplicate or missing samples, or incorrect Hz")
    return data


def synthetic_splits(cfg: Config) -> dict[str, list[tuple[str, int]]]:
    """Stratify by scenario *before* extracting any windows. Every seed is unique."""
    d = cfg.data
    n = d["scenes_per_kind"]
    vf, tf = d["validation_fraction"], d["test_fraction"]
    nv, nt = max(1, round(n * vf)), max(1, round(n * tf))
    if min(vf, tf) <= 0 or vf + tf >= 1 or n <= nv + nt:
        raise ValueError("Need distinct train/validation/test scenes per kind (at least three)")
    rng = np.random.default_rng(cfg.seed)
    result = {"train": [], "validation": [], "test": []}
    seeds = iter(rng.choice(2**31 - 1, n * len(SCENARIOS), replace=False).tolist())
    for name in SCENARIOS:
        for i in range(n):
            key = "test" if i < nt else "validation" if i < nt + nv else "train"
            result[key].append((name, next(seeds)))
    return result


def synthetic_source(keys, cfg: Config) -> Iterator[pd.DataFrame]:
    for kind, seed in keys:
        yield generate_scene(kind, seed, cfg)
