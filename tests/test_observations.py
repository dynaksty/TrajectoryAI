import numpy as np
import pytest

from src.config import Config
from src.data.features import neighbors
from src.inference.predictor import predict
from src.metrics.risk_metrics import assess
from src.metrics.trajectory_metrics import scores
from src.simulation.generator import generate_scene


def test_neighbors_missing_and_present():
    frame = generate_scene("dense", 5, Config()).query("frame == 0")
    ego = frame.iloc[0]
    values, mask, ids = neighbors(frame, ego)
    assert mask.all() and len(set(ids)) == 6 and values.shape == (6, 5)
    assert (values[::2, 0] >= 0).all() and (values[1::2, 0] < 0).all()
    values, mask, ids = neighbors(frame.iloc[:1], ego)
    assert not mask.any() and not values.any() and max(ids) == -1


def test_risk():
    cfg = Config()
    df = generate_scene("cruise", 4, cfg)
    hist = df[df.id == 1].iloc[: cfg.past]
    ego = hist.iloc[-1]
    pred, ms = predict(hist, "CV", cfg.future, cfg)
    other = df.iloc[[1]].copy()
    other["x"] = ego.x + 10 + (ego.length + other.length) / 2
    other["vx"] = ego.vx - 5
    risk = assess(ego, other, pred, cfg.hz)
    assert ms >= 0 and risk.ttc == pytest.approx(2)
    assert risk.thw == pytest.approx(10 / ego.vx)
    assert risk.overlap and risk.minimum == 0
    other["vx"] = ego.vx + 1
    assert np.isinf(assess(ego, other, pred, cfg.hz).ttc)
    other["lane"], other["y"], other["vx"] = 1, 0.0, ego.vx - 5
    risk = assess(ego, other, pred, cfg.hz)
    assert np.isinf(risk.ttc) and np.isinf(risk.thw) and not risk.overlap


def test_metrics():
    p = np.array([[0, 0], [3, 4]])
    s = scores(p, p * 0, 1)
    assert s["ADE_m"] == 2.5 and s["FDE_m"] == 5
    assert s["RMSE_m"] == pytest.approx(np.sqrt(12.5))
    assert s["error_1s_m"] == 0 and "error_3s_m" not in s
    with pytest.raises(ValueError):
        scores(p, p[:1], 1)
