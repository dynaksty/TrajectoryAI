"""Exploratory simulation indicators, assuming road-aligned rectangles."""

from dataclasses import dataclass
from math import inf

import numpy as np


@dataclass
class Risk:
    ttc: float = inf
    thw: float = inf
    nearest: float = inf
    minimum: float = inf
    overlap: bool = False
    danger_ids: frozenset = frozenset()


def clearance(delta, size):
    """Euclidean separation of two axis-aligned bodies, zero when touching."""
    return np.linalg.norm(np.maximum(np.abs(delta) - size, 0), axis=-1)


def assess(ego, others, forecast, hz):
    result = Risk()
    danger = set()
    leader_gap = inf
    t = np.arange(1, len(forecast) + 1)[:, None] / hz
    for car in others.itertuples():
        if car.id == ego.id:
            continue
        size = np.array([ego.length + car.length, ego.width + car.width]) / 2
        delta = np.array([car.x - ego.x, car.y - ego.y])
        result.nearest = min(result.nearest, float(clearance(delta, size)))
        if car.lane == ego.lane and delta[0] > 0:
            gap = max(0.0, delta[0] - size[0])
            if gap < leader_gap:
                leader_gap = gap
                closing = ego.vx - car.vx
                result.ttc = gap / closing if closing > 1e-6 else inf
                result.thw = gap / ego.vx if ego.vx > 1e-6 else inf
        # The ground-truth future of other cars is also excluded.
        projected = [car.x, car.y] + t * [car.vx, car.vy]
        gap_min = float(clearance(projected - forecast, size).min())
        result.minimum = min(result.minimum, gap_min)
        if gap_min < 1:
            danger.add(car.id)
        result.overlap |= gap_min == 0
    result.danger_ids = frozenset(danger)
    return result
