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
