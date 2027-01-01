from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.data.features import (
    index_frames,
    localize,
    neighbor_history,
    recording_context,
    track_features,
)
from src.data.loader import synthetic_source, synthetic_splits
from src.data.preprocessing import Normalizer


@dataclass
class Windows:
    history: np.ndarray
    target: np.ndarray
    scenes: np.ndarray
    origins: np.ndarray
    vehicle_ids: np.ndarray
    frames: np.ndarray
    context: np.ndarray | None = None

    def tensors(self, normalizer, neighbor_norm=None):
        extra = []
        if neighbor_norm is not None:
            if self.context is None:
                raise ValueError("Missing neighbor histories")
            extra.append(torch.from_numpy(neighbor_norm.transform(self.context)))
        return TensorDataset(
            torch.from_numpy(normalizer.transform(self.history)),
            torch.from_numpy(self.history[:, -1, 2:4]),
            torch.from_numpy(self.target),
            *extra,
        )


def windows(recordings, cfg, *, with_neighbors=False):
    """Single-vehicle windows. Reading a target never changes its historical input."""
    xs, ys, scenes, origins = [], [], [], []
    contexts, vehicle_ids, frames = [], [], []
    stride, limit = cfg.data["stride"], cfg.data["max_cars"]
    if stride < 1 or limit < 1:
        raise ValueError("stride and max_cars must be positive")
    for recording in recordings:
        if recording.scene.nunique() != 1:
            raise ValueError("Each recording must describe exactly one scene")
        dense = None
        if with_neighbors and limit >= 32 and recording.id.nunique() >= 32:
            recording = recording.reset_index(drop=True)
            dense = recording_context(recording)
        elif with_neighbors:
            snapshots = index_frames(recording)
        for idx, (car_id, track) in enumerate(recording.groupby("id")):
            if idx >= limit:
                break
            if not (np.diff(track.frame) == 1).all() or not np.allclose(
                np.diff(track.time), 1 / cfg.hz
            ):
                raise ValueError("Non-contiguous track")
            features = track_features(track)
            # Compute each snapshot once per car, then reuse it in overlapping histories.
            if with_neighbors:
                context = (
                    dense[track.index]
                    if dense is not None
                    else neighbor_history(track, snapshots)
                )
            for stop in range(cfg.past, len(track) - cfg.future + 1, stride):
                history, origin = localize(features[stop - cfg.past : stop])
                target = features[stop : stop + cfg.future, :2] - origin
                if with_neighbors:
                    contexts.append(context[stop - cfg.past : stop])
                xs.append(history)
                ys.append(target)
                scenes.append(track.scene.iloc[0])
                origins.append(origin)
                # Retain playback keys separately. They never enter TensorDataset.
                vehicle_ids.append(car_id)
                frames.append(track.frame.iloc[stop - 1])
    if not xs:
        raise ValueError("No complete windows available")
    return Windows(
        np.stack(xs),
        np.asarray(ys, dtype=np.float32),
        np.array(scenes),
        np.stack(origins),
        np.asarray(vehicle_ids),
        np.asarray(frames),
        np.stack(contexts) if with_neighbors else None,
    )


def prepare(cfg, *, with_neighbors=False):
    splits = synthetic_splits(cfg)
    groups = {
        k: windows(synthetic_source(keys, cfg), cfg, with_neighbors=with_neighbors)
        for k, keys in splits.items()
    }
    norm = Normalizer.fit(groups["train"].history)
    return groups, norm, splits
