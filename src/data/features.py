"""Frame-local neighbor observations. Never inspect a later frame."""

import numpy as np

SLOTS = ("front", "rear", "left_front", "left_rear", "right_front", "right_rear")


def neighbors(frame, ego):
    """Output six rows of (dx, dy, dvx, dvy, center distance), mask and IDs."""
    values = np.zeros((6, 5), dtype=np.float32)
    mask = np.zeros(6, dtype=bool)
    ids = np.full(6, -1, dtype=int)
    for car in frame.itertuples():
        side = car.lane - ego.lane
        if car.id == ego.id or abs(side) > 1:
            continue
        dx, dy = car.x - ego.x, car.y - ego.y
        i = {0: 0, 1: 2, -1: 4}[side] + int(dx < 0)
        if not mask[i] or abs(dx) < abs(values[i, 0]):
            values[i] = dx, dy, car.vx - ego.vx, car.vy - ego.vy, np.hypot(dx, dy)
            mask[i], ids[i] = True, car.id
    return values, mask, ids
