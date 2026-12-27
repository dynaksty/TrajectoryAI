import numpy as np
import pandas as pd
import pytest

from src.config import Config, load_config
from src.models import constant_acceleration as ca
from src.models import constant_velocity as cv
from src.simulation.generator import generate_scene
from src.simulation.scenarios import SCENARIOS
from src.simulation.vehicle import lateral_motion


def test_baselines():
    np.testing.assert_allclose(cv.predict([2, 4], [6, -2], 2, 2), [[5, 3], [8, 2]])
    np.testing.assert_allclose(
        ca.predict([2, 4], [6, -2], [-2, 4], 2, 2), [[4.75, 3.5], [7, 4]]
    )
    assert cv.predict([0, 0], [1, 1], 25, 5).shape == (25, 2)


def test_timing_and_boundaries():
    assert (load_config().past, load_config().future) == (15, 25)
    with pytest.raises(ValueError):
        Config(hz=5, history_s=2.1)
    assert lateral_motion(1, 2, 4, 3.7) == (0, 0, 0)
    assert lateral_motion(6, 2, 4, 3.7) == (3.7, 0, 0)


@pytest.mark.parametrize("kind", SCENARIOS)
def test_episode(kind):
    cfg = load_config()
    df = generate_scene(kind, 42, cfg)
    pd.testing.assert_frame_equal(df, generate_scene(kind, 42, cfg))
    assert not df.duplicated(["frame", "id"]).any()
    assert df.vx.between(0, cfg.simulation.speed_limit).all()
    assert df.ax.between(-7.00001, 2.00001).all()
    assert df.ay.abs().max() < 2
    assert df.lane.between(1, 3).all()
    ego = df[df.id == 1]
    np.testing.assert_allclose(np.diff(ego.time), 1 / cfg.hz)
    assert len(ego) == 1 + cfg.hz * cfg.simulation.duration_s
    if kind == "cruise":
        assert df.ax.abs().max() == 0
    if kind == "speed_change":
        assert ego.ax.min() < -2 and ego.ax.max() > 1
    if kind == "following":
        assert ego.vx.iloc[-1] < ego.vx.iloc[0] - 4
    if kind == "hard_brake":
        assert df.ax.min() < -6
    if kind == "lane_change":
        assert ego.lane.iloc[0] != ego.lane.iloc[-1]
    if kind == "overtake":
        assert ego.lane.max() == 3 and ego.lane.iloc[-1] == 2
        assert ego.x.iloc[-1] > df[df.id == 2].x.iloc[-1]
    if kind == "jam":
        assert df[df.vx < 1].id.nunique() >= 3
    if kind == "dense":
        assert df.id.nunique() >= 18
