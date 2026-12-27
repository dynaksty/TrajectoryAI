"""Road coordinates: x forward, y to the left, (x, y) at the vehicle center."""

from dataclasses import dataclass
from math import sqrt

from src.config import Road


@dataclass
class Vehicle:
    id: int
    lane: int
    x: float
    v: float
    desired: float
    length: float = 4.6
    width: float = 1.86
    ax: float = 0.0

    def advance(self, acceleration: float, dt: float, road: Road):
        """Ballistic step with velocity bounds. ax describes the completed step."""
        old = self.v
        a = min(road.acceleration, max(-road.max_braking, acceleration))
        self.v = max(0.0, min(road.speed_limit, old + a * dt))
        self.x += 0.5 * (self.v + old) * dt
        self.ax = (self.v - old) / dt


def idm(car: Vehicle, leader: Vehicle | None, road: Road) -> float:
    free = 1.0 - (car.v / car.desired) ** 4
    if leader is None:
        return road.acceleration * free
    gap = max(0.1, leader.x - car.x - (leader.length + car.length) / 2)
    dv = car.v - leader.v
    dynamic = car.v * road.time_gap + car.v * dv / (
        2 * sqrt(road.acceleration * road.deceleration)
    )
    target_gap = road.min_gap + max(0, dynamic)
    return road.acceleration * (free - (target_gap / gap) ** 2)


def lateral_motion(t: float, start: float, duration: float, distance: float):
    """Quintic displacement with zero lateral speed and acceleration at both ends."""
    u = min(1.0, max(0.0, (t - start) / duration))
    y = distance * u**3 * (10 - 15 * u + 6 * u**2)
    vy = distance * 30 * u**2 * (1 - u) ** 2 / duration
    ay = distance * 60 * u * (1 - u) * (1 - 2 * u) / duration**2
    return y, vy, ay
