"""Independent seeded traffic episodes on a one-way three-lane motorway."""

from dataclasses import dataclass

import numpy as np

from src.config import Road

from .vehicle import Vehicle

SCENARIOS = {
    "lane_change": "Перестроение",
    "overtake": "Обгон",
    "cruise": "Равномерное движение",
    "speed_change": "Разгон и замедление",
    "following": "За медленным автомобилем",
    "dense": "Плотный поток",
    "hard_brake": "Резкое торможение",
    "jam": "Образование затора",
}


@dataclass
class Episode:
    cars: list[Vehicle]
    event: float
    direction: int
    return_at: float | None = None


def build(kind: str, seed: int, road: Road) -> Episode:
    if kind not in SCENARIOS:
        raise ValueError(f"Unknown scenario {kind!r}")
    rng = np.random.default_rng(seed)
    event = rng.uniform(3.2, 5.2)
    direction = int(rng.choice([-1, 1])) if kind == "lane_change" else 1
    base = rng.uniform(23, 29)
    cars = []

    def add(lane, x, speed, desired=None, truck=False):
        length, width = (
            (10.4, 2.48) if truck else (rng.uniform(4.1, 5.0), rng.uniform(1.76, 1.99))
        )
        cars.append(
            Vehicle(
                len(cars) + 1,
                lane,
                x,
                min(speed, road.speed_limit),
                desired or speed,
                length,
                width,
            )
        )

    if kind in ("dense", "jam"):
        # The first car is in the middle of the queue, not its leader.
        base = rng.uniform(12, 16)
        spacing = rng.uniform(22, 27)
        for lane in (2, 3, 1):
            shift = 0 if lane == 2 else rng.uniform(-12, 12)
            for order in (0, 1, 2, 3, -1, -2, -3):
                x = order * spacing + shift + rng.uniform(-1, 1)
                add(
                    lane,
                    x,
                    base + rng.uniform(-1, 1),
                    rng.uniform(19, 26),
                    order == 2 and lane == 1,
                )
        return Episode(cars, event, direction)

    if kind == "following":
        add(2, 0, base, base + 3)
        add(2, rng.uniform(62, 85), base - 7, truck=True)
    elif kind == "overtake":
        add(2, 0, base + 1, base + 6)
        add(2, rng.uniform(57, 67), base - 7, truck=True)
    elif kind == "hard_brake":
        add(2, 0, base, base + 3)
        add(2, rng.uniform(43, 53), base)
    elif kind == "speed_change":
        add(2, 0, base - 8, base + 8)
    else:
        add(2, 0, base)
    if kind == "cruise":
        add(2, 46, base)
    for lane in (1, 3):
        target = kind in ("lane_change", "overtake") and lane == 2 + direction
        bias = rng.uniform(-2, 2) if not target else (4 if kind == "overtake" else 1)
        xs = (-78, 92, 175) if target else (-48, 13, 80)
        for i, x in enumerate(xs):
            add(lane, x + rng.uniform(-6, 6), base + bias, truck=i == 2 and lane == 1)
    return Episode(cars, event, direction)
