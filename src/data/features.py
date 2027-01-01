"""Frame-local neighbor observations. Never inspect a later frame."""

import numpy as np

SLOTS = ("front", "rear", "left_front", "left_rear", "right_front", "right_rear")


def neighbors(frame, ego):
    """Output six rows of (dx, dy, dvx, dvy, center distance), mask and IDs."""
    return select_neighbors(
        frame[list(FRAME_FIELDS)].to_numpy(), ego.id, ego.lane, ego.x, ego.y, ego.vx, ego.vy
    )


FRAME_FIELDS = ("id", "lane", "x", "y", "vx", "vy")


def select_neighbors(cars, ego_id, lane, x, y, vx, vy):
    """The simulator, classifiers and dashboard all use the same six slots."""
    values = np.zeros((6, 5), dtype=np.float32)
    mask = np.zeros(6, dtype=bool)
    ids = np.full(6, -1, dtype=int)
    for car_id, car_lane, cx, cy, cvx, cvy in cars:
        side = car_lane - lane
        if car_id == ego_id or abs(side) > 1:
            continue
        dx, dy = cx - x, cy - y
        i = {0: 0, 1: 2, -1: 4}[side] + int(dx < 0)
        if not mask[i] or abs(dx) < abs(values[i, 0]):
            values[i] = dx, dy, cvx - vx, cvy - vy, np.hypot(dx, dy)
            mask[i], ids[i] = True, car_id
    return values, mask, ids


FEATURES = (
    "x",
    "y",
    "vx",
    "vy",
    "ax",
    "ay",
    "heading",
    "lane",
    "offset",
    "left",
    "right",
    "width",
    "length",
    "truck",
)


def track_features(track):
    """IDs select the track. Time orders rows. Neither is used as a numeric covariate."""
    physical = track[list(FEATURES[:-1])].to_numpy(dtype=np.float64)
    return np.column_stack((physical, (track.vehicle_type == "truck").to_numpy()))


def localize(history):
    """Translate origin to the latest observation. Road axes remain parallel."""
    origin = history[-1, :2].copy()
    local = history.copy()
    local[:, :2] -= origin
    return local.astype(np.float32), origin


def globalize(relative, origin):
    return np.asarray(relative) + origin


NEIGHBOR_FEATURES = ("dx", "dy", "dvx", "dvy", "distance", "present")


def index_frames(recording):
    """Provide one snapshot per timestamp. ID only identifies the ego vehicle."""
    if recording.scene.nunique() != 1 or recording.duplicated(["frame", "id"]).any():
        raise ValueError("Expected one recording with a unique row per (frame, id)")
    cars = recording[list(FRAME_FIELDS)].to_numpy()
    return {frame: cars[ix] for frame, ix in recording.groupby("frame").indices.items()}


def neighbor_history(track, snapshots):
    """[H,6,6] relative states. Each row reads exactly one observed frame."""
    if track.empty or track.id.nunique() != 1 or not (np.diff(track.frame) == 1).all():
        raise ValueError("Expected a single contiguous vehicle history")
    result = np.empty((len(track), len(SLOTS), len(NEIGHBOR_FEATURES)), dtype=np.float32)
    for i, car in enumerate(track.itertuples(index=False)):
        values, mask, _ = select_neighbors(
            snapshots[car.frame], car.id, car.lane, car.x, car.y, car.vx, car.vy
        )
        result[i, :, :-1] = values
        result[i, :, -1] = mask
    return result


def observed_neighbors(history, recording):
    """Build the UI input from the selected past interval, rejecting a mixed scene."""
    if history.empty or history.scene.nunique() != 1:
        raise ValueError("Expected one scene")
    observed = recording[
        (recording.scene == history.scene.iloc[0]) & recording.frame.isin(history.frame)
    ]
    return neighbor_history(history, index_frames(observed))


def recording_context(recording):
    """Vectorize the six-slot search over simultaneous egos in dense recordings.

    Output positions follow the input rows. The working set is bounded by a block
    of 128 egos times the size of one frame, never the length of the recording.
    """
    if recording.scene.nunique() != 1 or recording.duplicated(["frame", "id"]).any():
        raise ValueError("Expected one recording with a unique row per (frame, id)")
    result = np.zeros((len(recording), len(SLOTS), len(NEIGHBOR_FEATURES)), dtype=np.float32)
    cars = recording[list(FRAME_FIELDS)].to_numpy(dtype=float)
    for indices in recording.groupby("frame").indices.values():
        snapshot = cars[indices]
        for start in range(0, len(indices), 128):
            rows = indices[start : start + 128]
            ego = cars[rows]
            side = snapshot[:, 1] - ego[:, 1, None]
            dx = snapshot[:, 2] - ego[:, 2, None]
            other = snapshot[:, 0] != ego[:, 0, None]
            for slot, lane in enumerate((0, 0, 1, 1, -1, -1)):
                valid = other & (side == lane) & ((dx < 0) == bool(slot % 2))
                active = valid.any(axis=1)
                nearest = np.where(valid, np.abs(dx), np.inf).argmin(axis=1)
                delta = snapshot[nearest[active], 2:] - ego[active, 2:]
                result[rows[active], slot, :4] = delta
                result[rows[active], slot, 4] = np.hypot(delta[:, 0], delta[:, 1])
                result[rows[active], slot, 5] = 1
    return result
