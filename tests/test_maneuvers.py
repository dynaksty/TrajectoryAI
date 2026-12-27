"""Regression tests for the two-axis maneuver pipeline."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, load_config
from src.data.features import neighbors
from src.data.loader import synthetic_splits
from src.data.maneuvers import (
    AXES,
    COLUMNS,
    LATERAL,
    examples,
    expanded_splits,
    prediction_row,
    targets,
)
from src.metrics.classification_metrics import classification_scores
from src.models.classifier import DEMO_MODEL, load_models, predict_maneuvers
from src.simulation.generator import generate_scene
from src.training.evaluate_maneuvers import replay
from src.training.train_maneuvers import train


@pytest.mark.parametrize(
    "lanes,speeds,label",
    [
        ([2, 2], [20, 21.499], (0, 0)),
        ([2, 3], [20, 18.5], (1, 2)),
        ([1, 2], [19, 21.5], (2, 1)),
        ([2, 2, 2], [22, 16, 20], (0, 0)),
        ([3, 2, 1], [19, 19, 19], (1, 0)),
    ],
)
def test_first_crossing_and_net_speed(lanes, speeds, label):
    assert targets(2, 20, lanes, speeds, 1.5) == label


def test_splits_preserve_previous_assignments():
    cfg = load_config()
    parts = expanded_splits(cfg)
    for a, b in combinations(parts.values(), 2):
        assert set(a).isdisjoint(b)
    for part, keys in synthetic_splits(cfg).items():
        assert set(keys) <= set(parts[part])
    assert expanded_splits(cfg) == parts


def test_history_only_and_identical_training_inference_columns():
    cfg = load_config()
    scene = generate_scene("cruise", 42, cfg)
    history = scene[scene.id == 1].iloc[: cfg.past]
    observed = scene[scene.frame == cfg.past - 1]
    near = neighbors(observed, history.iloc[-1])
    row = prediction_row(history, near, cfg.future, cfg)
    data = examples([scene], cfg)
    i = len(cfg.horizons) - 1
    assert row.shape == (1, len(COLUMNS))
    np.testing.assert_array_equal(data.x[i], row[0])
    assert data.y[i].tolist() == [0, 0]
    # Change every future observation, including surrounding vehicles.
    future = scene.frame >= cfg.past
    scene.loc[future, ["vx", "ax", "x", "y"]] += 50
    scene.loc[future, "lane"] = 1
    changed = examples([scene], cfg)
    np.testing.assert_array_equal(data.x[: i + 1], changed.x[: i + 1])
    assert changed.y[i].tolist() == [2, 1]
    assert set(COLUMNS).isdisjoint({"scenario", "scene", "time", "id", "frame", "x", "y"})


def test_probabilities_are_separate_and_horizon_conditioned():
    cfg = load_config()
    models = load_models(DEMO_MODEL, cfg)
    df = generate_scene("lane_change", 42, cfg)
    hist = df[df.id == 1].iloc[: cfg.past]
    near = neighbors(df[df.frame == cfg.past - 1], hist.iloc[-1])
    first = predict_maneuvers(models, hist, near, cfg.horizons[0], cfg)
    full = predict_maneuvers(models, hist, near, cfg.future, cfg)
    assert first != full
    for name, labels in AXES.items():
        assert tuple(full[name]) == labels
        assert sum(full[name].values()) == pytest.approx(1.0)
        assert all(0 <= p <= 1 for p in full[name].values())
    with pytest.raises(ValueError):
        load_models(DEMO_MODEL, replace(cfg, forecast_s=4))
    with pytest.raises(ValueError):
        load_models(DEMO_MODEL, replace(cfg, maneuvers={**cfg.maneuvers, "speed_delta_mps": 2}))
    with pytest.raises(ValueError):
        predict_maneuvers(models, hist.iloc[:-1], near, cfg.future, cfg)


def test_known_classification_metrics():
    y = np.array([0, 1, 2, 1])
    p = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1]])
    m, rows, matrix = classification_scores(y, p, LATERAL)
    np.testing.assert_array_equal(matrix, [[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    assert m["accuracy"] == 0.75 and m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert rows[1]["recall"] == 0.5 and rows[1]["precision"] == 1
    assert rows[1]["pr_auc"] == 1 and rows[1]["average_precision"] == 1
    _, absent, _ = classification_scores(y[:2], p[:2], LATERAL)
    assert np.isnan(absent[2]["pr_auc"])
    with pytest.raises(ValueError):
        classification_scores(y, p * 2, LATERAL)


def test_small_training_and_replay(tmp_path):
    cfg = load_config()
    cfg = replace(
        cfg,
        data={**cfg.data, "max_cars": 2, "scenes_per_kind": 3},
        maneuvers={**cfg.maneuvers, "split_repeats": 1, "n_estimators": 4, "jobs": 1},
    )
    table = train(cfg, tmp_path)
    assert len(table) == 2 * len(cfg.horizons)
    path = tmp_path / "checkpoints/maneuvers.npz"
    run = tmp_path / "reports/maneuvers/run.json"
    repeated = replay(run, path, tmp_path / "replay")
    pd.testing.assert_frame_equal(table, repeated)
    with pytest.raises(ValueError, match="does not match"):
        replay(run, DEMO_MODEL, tmp_path / "wrong")


def test_demo_classification_metrics(tmp_path):
    demo = ROOT / "demo/maneuvers"
    table = replay(demo / "run.json", DEMO_MODEL, tmp_path)
    pd.testing.assert_frame_equal(table, pd.read_csv(demo / "metrics.csv"), atol=1e-8)
    for report in ("classes.csv", "confusion.csv", "motion.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / report), pd.read_csv(demo / report), atol=1e-8
        )


def test_missing_neighbors_have_explicit_masks():
    cfg = load_config()
    df = generate_scene("cruise", 7, cfg)
    solo = df[df.id == 1].iloc[: cfg.past]
    frame = solo.iloc[-1:]
    row = prediction_row(solo, neighbors(frame, frame.iloc[0]), cfg.future, cfg)[0]
    slots = [i for i, name in enumerate(COLUMNS) if name.endswith("_present")]
    assert len(slots) == 6 and not np.any(row[slots])
    assert not np.any(row[-37:-1])
    assert row[-1] == cfg.forecast_s
