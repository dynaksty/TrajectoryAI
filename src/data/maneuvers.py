"""Build two targets from the future and all predictor inputs from observations only."""

from dataclasses import dataclass, replace

import numpy as np

from src.data.features import FEATURES, FRAME_FIELDS, SLOTS, select_neighbors, track_features
from src.data.loader import synthetic_splits

LATERAL = ("KEEP_LANE", "LANE_CHANGE_LEFT", "LANE_CHANGE_RIGHT")
LONGITUDINAL = ("CONSTANT_SPEED", "ACCELERATION", "DECELERATION")
AXES = {"lateral": LATERAL, "longitudinal": LONGITUDINAL}
COLUMNS = (
    *FEATURES[2:],
    "history_dx",
    "history_dy",
    "mean_ax",
    "mean_ay",
    "recent_ax",
    "recent_ay",
    *(
        f"{slot}_{field}"
        for slot in SLOTS
        for field in ("dx", "dy", "dvx", "dvy", "distance", "present")
    ),
    "horizon_s",
)
LANE = FEATURES.index("lane")
VX = FEATURES.index("vx")


def targets(lane, vx, future_lanes, future_vx, threshold):
    """First center-line lane transition and signed net speed change over this horizon."""
    if len(future_lanes) == 0 or len(future_lanes) != len(future_vx) or threshold <= 0:
        raise ValueError("Expected equal, nonempty futures and a positive threshold")
    changes = np.flatnonzero(np.asarray(future_lanes) != lane)
    lateral = 0 if not changes.size else (1 if future_lanes[changes[0]] > lane else 2)
    dv = future_vx[-1] - vx
    longitudinal = 1 if dv >= threshold else 2 if dv <= -threshold else 0
    return lateral, longitudinal


def observations(history, surroundings, hz):
    """No ID, absolute position, scenario name, event time or future state enters the model."""
    current = history[-1]
    nearby, mask, _ = surroundings
    return np.concatenate(
        (
            current[2:],
            current[:2] - history[0, :2],
            history[:, 4:6].mean(axis=0),
            history[-hz:, 4:6].mean(axis=0),
            np.column_stack((nearby, mask)).ravel(),
        )
    ).astype(np.float32)


def prediction_row(history, surroundings, steps, cfg):
    if (
        len(history) != cfg.past
        or steps not in cfg.horizons
        or history.id.nunique() != 1
        or history.scene.nunique() != 1
        or not (np.diff(history.frame) == 1).all()
    ):
        raise ValueError("Expected one contiguous observed track and a supported horizon")
    values = observations(track_features(history), surroundings, cfg.hz)
    return np.append(values, np.float32(steps / cfg.hz))[None, :]


def expanded_splits(cfg):
    """Keep the original trajectory split intact and add further independent scene sets."""
    joined = {"train": [], "validation": [], "test": []}
    seen = set()
    for repeat in range(cfg.maneuvers["split_repeats"]):
        for part, keys in synthetic_splits(replace(cfg, seed=cfg.seed + repeat)).items():
            if seen.intersection(keys):
                raise ValueError("Duplicate recording across split repetitions")
            seen.update(keys)
            joined[part].extend(keys)
    return joined


@dataclass
class Examples:
    x: np.ndarray
    y: np.ndarray
    scenes: np.ndarray
    steps: np.ndarray
    peak_abs_vy: np.ndarray  # Evaluation stratum only, excluded from x


def examples(recordings, cfg):
    """Each row is one (vehicle, observed window, requested horizon) example."""
    xs, ys, scenes, steps, peaks = [], [], [], [], []
    stride, limit = cfg.data["stride"], cfg.data["max_cars"]
    if min(stride, limit) < 1:
        raise ValueError("stride and max_cars must be positive")
    threshold = cfg.maneuvers["speed_delta_mps"]
    horizons = cfg.horizons
    for df in recordings:
        if df.scene.nunique() != 1 or df.duplicated(["frame", "id"]).any():
            raise ValueError("Expected one recording with unique (frame, id) rows")
        scene = df.scene.iloc[0]
        cars = df[list(FRAME_FIELDS)].to_numpy()
        snapshots = {k: cars[idx] for k, idx in df.groupby("frame").indices.items()}
        for idx, (car_id, track) in enumerate(df.groupby("id")):
            if idx >= limit:
                break
            frames = track.frame.to_numpy()
            if not (np.diff(frames) == 1).all() or not np.allclose(
                np.diff(track.time), 1 / cfg.hz
            ):
                raise ValueError("Non-contiguous track")
            states = track_features(track)
            for stop in range(cfg.past, len(track) - horizons[0] + 1, stride):
                current = states[stop - 1]
                surroundings = select_neighbors(
                    snapshots[frames[stop - 1]], car_id, current[LANE], *current[:4]
                )
                features = observations(states[stop - cfg.past : stop], surroundings, cfg.hz)
                peak = np.max(np.abs(states[stop - cfg.past : stop, FEATURES.index("vy")]))
                for k in horizons:
                    if stop + k > len(track):
                        break
                    future = states[stop : stop + k]
                    label = targets(
                        current[LANE], current[VX], future[:, LANE], future[:, VX], threshold
                    )
                    xs.append(np.append(features, np.float32(k / cfg.hz)))
                    ys.append(label)
                    peaks.append(peak)
                    steps.append(k)
                    scenes.append(scene)
    if not xs:
        raise ValueError("No complete classification windows")
    return Examples(
        np.stack(xs),
        np.asarray(ys, dtype=np.int64),
        np.asarray(scenes),
        np.asarray(steps),
        np.asarray(peaks),
    )
