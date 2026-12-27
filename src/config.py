"""One configuration shared by simulator, training and replay."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/config.yaml"


@dataclass(frozen=True)
class Road:
    duration_s: float = 22
    lane_width: float = 3.7
    speed_limit: float = 39
    acceleration: float = 2
    deceleration: float = 2.5
    max_braking: float = 7
    time_gap: float = 1.25
    min_gap: float = 2
    lane_change_s: float = 3.6


@dataclass(frozen=True)
class Config:
    seed: int = 42
    hz: int = 5
    history_s: float = 3
    forecast_s: float = 5
    simulation: Road = field(default_factory=Road)
    data: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    maneuvers: dict = field(default_factory=dict)

    @property
    def past(self):
        return round(self.hz * self.history_s)

    @property
    def future(self):
        return round(self.hz * self.forecast_s)

    @property
    def horizons(self):
        """Selectable forecast lengths in frames, including a fractional final second."""
        return sorted(set(range(self.hz, self.future + 1, self.hz)) | {self.future})

    def __post_init__(self):
        if not isinstance(self.hz, int) or self.hz < 1:
            raise ValueError("hz must be a positive integer")
        if self.maneuvers:
            if not self.maneuvers["speed_delta_mps"] > 0 or self.maneuvers["split_repeats"] < 1:
                raise ValueError("Check speed_delta_mps and split_repeats")
        r = self.simulation
        for t in (self.history_s, self.forecast_s, r.duration_s):
            if t <= 0 or not math.isclose(t * self.hz, round(t * self.hz)):
                raise ValueError("Each duration must span a whole number of steps")
        if self.past + self.future > round(r.duration_s * self.hz):
            raise ValueError("Scene too short for replay. Increase simulation.duration_s")
        if min(vars(r).values()) <= 0 or r.lane_width < 3 or r.lane_change_s < 3:
            raise ValueError("Check road parameters, lane width and lane-change time")


def load_config(path=DEFAULT):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(simulation=Road(**raw.pop("simulation")), **raw)
