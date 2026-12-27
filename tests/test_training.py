from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
import torch

from src.config import load_config
from src.data.dataset import prepare, windows
from src.data.features import FEATURES, globalize
from src.data.loader import read_recording, synthetic_splits
from src.inference.network import NeuralForecast
from src.inference.predictor import predict
from src.models.lstm import TrajectoryLSTM
from src.simulation.generator import generate_scene
from src.training.train import train


@pytest.fixture
def cfg():
    default = load_config()
    return replace(
        default,
        data={**default.data, "scenes_per_kind": 3, "max_cars": 1, "stride": 9},
        training={**default.training, "epochs": 2, "device": "cpu", "cpu_threads": 1},
        model={"hidden_size": 16, "num_layers": 2, "dropout": 0.2},
    )


def test_future_cannot_change_inputs(cfg):
    df = generate_scene("lane_change", 7, cfg)
    a = windows([df], cfg)
    assert a.history.shape == (8, 15, len(FEATURES))
    assert a.target.shape == (8, 25, 2)
    assert np.all(a.history[:, -1, :2] == 0)
    actual = df[df.id == 1][["x", "y"]].to_numpy()
    np.testing.assert_allclose(globalize(a.target[0], a.origins[0]), actual[15:40], atol=2e-5)
    df.loc[df.frame >= cfg.past, ["x", "vx", "ax", "y"]] += 500
    b = windows([df], cfg)
    np.testing.assert_array_equal(a.history[0], b.history[0])
    assert not np.array_equal(a.target[0], b.target[0])


def test_disjoint_and_train_only(cfg):
    groups, normalizer, splits = prepare(cfg)
    assert synthetic_splits(cfg) == splits
    for a, b in combinations(groups.values(), 2):
        assert set(a.scenes).isdisjoint(b.scenes)
    flat = groups["train"].history.reshape(-1, len(FEATURES)).astype(float)
    np.testing.assert_allclose(normalizer.mean, flat.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(normalizer.transform(flat).mean(axis=0), 0, atol=1e-5)


def test_loader_and_other_horizons(tmp_path, cfg):
    alt = replace(cfg, hz=4, history_s=2.0, forecast_s=3.5)
    df = generate_scene("cruise", 2, alt)
    path = tmp_path / "scene.csv"
    df.to_csv(path, index=False)
    data = windows([read_recording(path, alt)], alt)
    assert data.history.shape[1:] == (8, len(FEATURES))
    assert data.target.shape[1:] == (14, 2)
    df.drop(index=8).to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_recording(path, alt)


def test_tensor_shapes_and_zero_init(cfg):
    torch.set_num_threads(1)
    model = TrajectoryLSTM(cfg.future, cfg.hz, **cfg.model)
    v = torch.tensor([[10.0, 0.0], [8.0, 1.0]])
    out = model(torch.randn(2, cfg.past, len(FEATURES)), v)
    assert out.shape == (2, 25, 2)
    torch.testing.assert_close(out[:, -1], v * 5)


def test_end_to_end_cpu_and_reload(tmp_path, cfg):
    path = tmp_path / "model.pt"
    result = train(cfg, path, tmp_path)
    assert set(result.model) == {"CV", "CA", "LSTM"}
    assert np.isfinite(result.drop(columns="model").values).all()
    net = NeuralForecast(path, cfg, "cpu")
    assert not net.model.training and torch.count_nonzero(net.model.head.weight) > 0
    df = generate_scene("overtake", 121, cfg)
    history = df[df.id == 1].iloc[: cfg.past]
    pred, ms = predict(history, "LSTM", cfg.future, cfg, net)
    assert pred.shape == (cfg.future, 2) and ms > 0
    np.testing.assert_allclose(pred, NeuralForecast(path, cfg, "cpu")(history))
    shifted = history.copy()
    shifted["x"] += 200
    np.testing.assert_allclose(net(shifted), pred + [200, 0], atol=2e-5)
    with pytest.raises(ValueError):
        NeuralForecast(path, replace(cfg, hz=4), "cpu")


def test_demo_weights_reproduce_held_out_metrics(tmp_path):
    import pandas as pd

    from src.config import ROOT
    from src.training.evaluate import replay

    demo = ROOT / "demo"
    before = pd.read_csv(demo / "metrics.csv").set_index("model")
    after = replay(demo / "run.json", demo / "lstm.pt", "cpu", tmp_path).set_index("model")
    for col in ("ADE_m", "FDE_m", "RMSE_m", "error_1s_m", "error_3s_m", "error_5s_m"):
        np.testing.assert_allclose(before[col], after[col], atol=2e-4)
