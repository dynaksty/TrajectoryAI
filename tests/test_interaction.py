"""Checks for the paired experiment, from causal inputs to checkpoint replay."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import ROOT, load_config
from src.data.dataset import prepare, windows
from src.data.features import neighbors, observed_neighbors
from src.data.preprocessing import NeighborNormalizer
from src.inference.network import NeuralForecast
from src.inference.predictor import predict
from src.models.interaction_lstm import InteractionLSTM
from src.models.lstm import TrajectoryLSTM
from src.simulation.generator import generate_scene
from src.training.evaluate_interaction import replay
from src.training.train_interaction import fit_pair


@pytest.fixture
def cfg():
    default = load_config()
    return replace(
        default,
        data={**default.data, "scenes_per_kind": 3, "max_cars": 1, "stride": 12},
        training={
            **default.training,
            "epochs": 2,
            "device": "cpu",
            "cpu_threads": 1,
            "batch_size": 16,
        },
        model={"hidden_size": 16, "num_layers": 2, "dropout": 0.2},
    )


def test_frame_alignment_no_future_leakage(cfg):
    df = generate_scene("dense", 19, cfg)
    hist = df[df.id == 1].iloc[: cfg.past]
    a = windows([df], cfg, with_neighbors=True)
    b = windows([df], cfg)
    assert b.context is None
    for field in ("history", "scenes", "target", "origins"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    context = observed_neighbors(hist, df)
    assert context.shape == (15, 6, 6)
    np.testing.assert_array_equal(context, a.context[0])
    for i, car in enumerate(hist.itertuples()):
        values, mask, _ = neighbors(df[df.frame == car.frame], car)
        np.testing.assert_array_equal(context[i, :, :5], values)
        np.testing.assert_array_equal(context[i, :, 5], mask)
    # Perturb every future track, including any neighbors outside max_cars.
    df.loc[df.frame >= cfg.past, ["x", "y", "vx", "vy"]] += 700
    changed = windows([df], cfg, with_neighbors=True)
    np.testing.assert_array_equal(changed.context[0], context)
    np.testing.assert_array_equal(observed_neighbors(hist, df), context)
    assert not np.array_equal(changed.target[0], a.target[0])
    np.testing.assert_array_equal(observed_neighbors(hist, hist), np.zeros_like(context))
    with pytest.raises(ValueError):
        observed_neighbors(hist, pd.concat([df, df]))


def test_masked_normalization():
    x = np.zeros((2, 1, 6, 6), np.float32)
    x[..., :5] = 10000
    x[0, 0, 1] = [4, 2, 2, 0, 5, 1]
    x[1, 0, 3] = [6, 4, 0, 0, 7, 1]
    norm = NeighborNormalizer.fit(x)
    np.testing.assert_array_equal(norm.mean, [5, 3, 1, 0, 6])
    z = norm.transform(x)
    assert not z[x[..., -1] == 0].any()
    np.testing.assert_array_equal(z[..., -1], x[..., -1])
    np.testing.assert_array_equal(z[0, 0, 1], [-1, -1, 1, 0, -1, 1])
    with pytest.raises(ValueError):
        NeighborNormalizer.fit(np.zeros_like(x))


def test_equal_initialization_and_masking(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    base = TrajectoryLSTM(cfg.future, cfg.hz, **cfg.model).eval()
    torch.manual_seed(cfg.seed)
    net = InteractionLSTM(cfg.future, cfg.hz, **cfg.model).eval()
    for name, value in base.state_dict().items():
        torch.testing.assert_close(net.state_dict()[name], value)
    x = torch.randn(2, cfg.past, 14)
    v = torch.rand(2, 2)
    raw = torch.ones(2, cfg.past, 6, 6)
    torch.testing.assert_close(net(x, v, raw), base(x, v))
    assert net.context_weight.shape == (14, 36)
    # Exercise masking with non-zero weights in both the projection and output.
    with torch.no_grad():
        net.context_weight.normal_(std=0.1)
        net.head.weight.normal_(std=0.1)
    masked = raw.clone()
    masked[..., -1] = 0
    torch.testing.assert_close(net(x, v, masked), net(x, v, torch.zeros_like(raw)))
    assert not torch.allclose(net(x, v, masked), net(x, v, raw))
    with pytest.raises(ValueError):
        net(x, v, raw[:, :-1])


def test_pair_training_reload_and_integrity(cfg, tmp_path):
    out = fit_pair(cfg, tmp_path)
    weights = tmp_path / "checkpoints"
    net = NeuralForecast(weights / "interaction_lstm.pt", cfg, "cpu")
    groups, normalizer, _ = prepare(cfg, with_neighbors=True)
    train = groups["train"]
    observed = train.context[..., :-1][train.context[..., -1] == 1]
    np.testing.assert_allclose(
        net.neighbor_norm.mean, observed.astype(float).mean(axis=0), atol=1e-5
    )
    assert len({scene for g in groups.values() for scene in g.scenes}) == 24
    x, v, y, ctx = train.tensors(normalizer, net.neighbor_norm)[:3]
    assert x.shape == (3, 15, 14) and ctx.shape == (3, 15, 6, 6)
    assert net.model(x, v, ctx).shape == y.shape == (3, 25, 2)
    assert torch.count_nonzero(net.model.context_weight) > 0
    run = out / "run.json"
    assert len(replay(run, weights, "cpu", out)) == 4
    meta = json.loads(run.read_text())
    meta["scenes"]["test"][0] = meta["scenes"]["train"][0]
    alternate = tmp_path / "wrong.json"
    alternate.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="split"):
        replay(alternate, weights, "cpu", out)
    (weights / "interaction_lstm.pt").write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="checksum"):
        replay(run, weights, "cpu", out)


def test_demo_uses_neighbors_and_reproduces_results(tmp_path):
    cfg = load_config()
    demo = ROOT / "demo"
    scene = generate_scene("overtake", 42, cfg)
    hist = scene[scene.id == 1].iloc[: cfg.past]
    context = observed_neighbors(hist, scene)
    net = NeuralForecast(demo / "interaction_lstm.pt", cfg, "cpu")
    result, ms = predict(hist, "Interaction LSTM", cfg.hz, cfg, net, context=context)
    assert ms > 0 and result.shape == (5, 2)
    np.testing.assert_allclose(result, net(hist, context)[:5])
    assert not np.array_equal(result, net(hist, np.zeros_like(context))[:5])
    with pytest.raises(ValueError, match="neighbor"):
        net(hist)
    ref = demo / "interaction"
    after = replay(ref / "run.json", demo, "cpu", tmp_path)
    before = pd.read_csv(ref / "metrics.csv")
    assert list(before.model) == list(after.model) == ["CV", "CA", "LSTM", "Interaction LSTM"]
    columns = [k for k in before if k.endswith("_m")]
    np.testing.assert_allclose(after[columns], before[columns], atol=2e-4)
    per_scene = pd.read_csv(tmp_path / "by_scene.csv")
    assert len(per_scene) == 32 and (per_scene.windows == 144).all()
    paired = pd.read_csv(tmp_path / "ade_difference.csv")
    assert len(paired) == 8
    np.testing.assert_allclose(paired.delta_m, paired["Interaction LSTM"] - paired["LSTM"])
    cases = pd.read_csv(tmp_path / "windows.csv")
    assert len(cases) == 1152 and not cases.duplicated(["scene", "vehicle_id", "frame"]).any()
    assert cases.delta_m.mean() == pytest.approx(paired.delta_m.mean(), abs=1e-7)
