"""Common history-only interface. The UI obtains the truth separately."""

from time import perf_counter

import numpy as np

from src.models import constant_acceleration as ca
from src.models import constant_velocity as cv


def predict(history, model, steps, cfg, network=None, *, context=None):
    if len(history) != cfg.past or not 1 <= steps <= cfg.future:
        raise ValueError("Invalid history or forecast length")
    end = history.iloc[-1]
    pos = np.array([end.x, end.y])
    velocity = np.array([end.vx, end.vy])
    start = perf_counter()
    if model == "CV":
        result = cv.predict(pos, velocity, steps, cfg.hz)
    elif model == "CA":
        result = ca.predict(pos, velocity, [end.ax, end.ay], steps, cfg.hz)
    elif model == "LSTM" and network is not None:
        result = network(history)[:steps]
    elif model == "Interaction LSTM" and network is not None and context is not None:
        result = network(history, context)[:steps]
    else:
        raise ValueError(f"Unknown or unavailable predictor: {model}")
    return result, 1000 * (perf_counter() - start)
