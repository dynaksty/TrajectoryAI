"""Generate sensor-like, regularly sampled tables. No future commands are exported."""

import argparse
from math import atan2, floor
import pandas as pd
from src.config import Config, ROOT, load_config
from .scenarios import SCENARIOS, build
from .vehicle import idm, lateral_motion

COLUMNS = [
    "scene",
    "scenario",
    "frame",
    "time",
    "id",
    "x",
    "y",
    "vx",
    "vy",
    "ax",
    "ay",
    "heading",
    "lane",
    "width",
    "length",
    "vehicle_type",
    "offset",
    "left",
    "right",
]


def generate_scene(kind: str, seed: int, config: Config) -> pd.DataFrame:
    r = config.simulation
    ep = build(kind, seed, r)
    ego = ep.cars[0]
    scene = f"synthetic-{kind}-{seed}"
    rows = []
    # Integrate at >= 10 Hz even when exporting low-frequency observations.
    substeps = (10 + config.hz - 1) // config.hz
    rate = config.hz * substeps
    for step in range(round(r.duration_s * rate) + 1):
        t = step / rate
        lateral = (0.0, 0.0, 0.0)
        if kind in ("lane_change", "overtake"):
            if (
                kind == "overtake"
                and ep.return_at is None
                and t >= ep.event + r.lane_change_s
                and ego.x - ep.cars[1].x >= 26
            ):
                ep.return_at = t
            dy = ep.direction * r.lane_width
            lateral = lateral_motion(t, ep.event, r.lane_change_s, dy)
            if ep.return_at is not None:
                back = lateral_motion(t, ep.return_at, r.lane_change_s, -dy)
                lateral = tuple(a + b for a, b in zip(lateral, back))
            ego.lane = 2 + floor(lateral[0] / r.lane_width + 0.5)

        if step % substeps == 0:
            for car in ep.cars:
                center = (car.lane - 1) * r.lane_width
                y, vy, ay = center, 0.0, 0.0
                if car is ego:
                    y, vy, ay = r.lane_width + lateral[0], lateral[1], lateral[2]
                rows.append(
                    (
                        scene,
                        kind,
                        step // substeps,
                        t,
                        car.id,
                        car.x,
                        y,
                        car.v,
                        vy,
                        car.ax,
                        ay,
                        atan2(vy, car.v),
                        car.lane,
                        car.width,
                        car.length,
                        "truck" if car.length > 7 else "car",
                        y - center,
                        int(car.lane < 3),
                        int(car.lane > 1),
                    )
                )

        # All accelerations use the same snapshot. No car sees a leader from t+dt.
        commands = []
        for car in ep.cars:
            ahead = (c for c in ep.cars if c.lane == car.lane and c.x > car.x)
            leader = min(ahead, key=lambda c: c.x, default=None)
            a = idm(car, leader, r)
            if kind == "cruise":
                a = 0.0
            elif kind == "speed_change" and car is ego:
                elapsed = t - ep.event
                if elapsed < 0:
                    a = 0.0
                elif 6 <= elapsed < 10:
                    a = -r.deceleration
                elif elapsed >= 10:
                    a = 0.0
            elif (
                kind == "hard_brake" and car.id == 2 and ep.event <= t < ep.event + 2.8
            ):
                a = -r.max_braking
            elif kind == "jam" and car.lane == 2 and leader is None and t >= ep.event:
                a = -4.5 if t < ep.event + 10 else r.acceleration
            commands.append(a)
        for car, a in zip(ep.cars, commands):
            car.advance(a, 1 / rate, r)
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = load_config()
    folder = ROOT / "data/synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    for kind in SCENARIOS if args.scenario == "all" else [args.scenario]:
        df = generate_scene(kind, cfg.seed if args.seed is None else args.seed, cfg)
        dest = folder / f"{df.scene.iloc[0]}.csv"
        df.to_csv(dest, index=False)
        print(dest, len(df))


if __name__ == "__main__":
    main()
