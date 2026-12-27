from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.data.features import localize, track_features
from src.data.loader import synthetic_source, synthetic_splits
from src.data.preprocessing import Normalizer


@dataclass
class Windows:
    history: np.ndarray
    target: np.ndarray
    scenes: np.ndarray
    origins: np.ndarray

    def tensors(self, normalizer):
        return TensorDataset(
            torch.from_numpy(normalizer.transform(self.history)),
            torch.from_numpy(self.history[:, -1, 2:4]),
            torch.from_numpy(self.target),
        )


def windows(recordings, cfg):
    """Single-vehicle windows. Reading a target never changes its historical input."""
    xs, ys, scenes, origins = [], [], [], []
    stride, limit = cfg.data["stride"], cfg.data["max_cars"]
    if stride < 1 or limit < 1:
        raise ValueError("stride and max_cars must be positive")
    for recording in recordings:
        if recording.scene.nunique() != 1:
            raise ValueError("Each recording must describe exactly one scene")
        for idx, (_, track) in enumerate(recording.groupby("id")):
            if idx >= limit:
                break
            if not (np.diff(track.frame) == 1).all() or not np.allclose(
                np.diff(track.time), 1 / cfg.hz
            ):
                raise ValueError("Non-contiguous track")
            features = track_features(track)
            for stop in range(cfg.past, len(track) - cfg.future + 1, stride):
                history, origin = localize(features[stop - cfg.past : stop])
                target = features[stop : stop + cfg.future, :2] - origin
                xs.append(history)
                ys.append(target)
                scenes.append(track.scene.iloc[0])
                origins.append(origin)
    if not xs:
        raise ValueError("No complete windows available")
    return Windows(
        np.stack(xs), np.asarray(ys, dtype=np.float32), np.array(scenes), np.stack(origins)
    )


def prepare(cfg):
    splits = synthetic_splits(cfg)
    groups = {k: windows(synthetic_source(keys, cfg), cfg) for k, keys in splits.items()}
    norm = Normalizer.fit(groups["train"].history)
    return groups, norm, splits
