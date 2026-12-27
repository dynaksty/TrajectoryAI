import numpy as np

from .constant_velocity import predict as cv


def predict(position, velocity, acceleration, steps, hz):
    t = np.arange(1, steps + 1, dtype=float)[:, None] / hz
    return cv(position, velocity, steps, hz) + 0.5 * t**2 * np.asarray(acceleration)
