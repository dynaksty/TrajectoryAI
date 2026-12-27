"""Analytic baselines use the final observed state, in SI units."""

import numpy as np


def predict(position, velocity, steps, hz):
    t = np.arange(1, steps + 1, dtype=float)[:, None] / hz
    return np.asarray(position) + t * np.asarray(velocity)
