"""Contract tests for the multi-seed study and its saved benchmark."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import ROOT, load_config
from src.data.loader import synthetic_splits
from src.data.maneuvers import expanded_splits
from src.metrics.comparison import paired_intervals, summarize
from src.simulation.scenarios import SCENARIOS
from src.training.evaluate_study import read_run, replay
from src.training.study import ARCHITECTURES, STUDY, plan, train_study


def test_new_scenes_and_fixed_training_split():
    cfg = load_config()
    opts = yaml.safe_load(STUDY.read_text(encoding="utf-8"))
    split = plan(cfg, opts)
    assert split == plan(cfg, {**opts, "training_seeds": [11, 12]})
    for part in ("train", "validation"):
        assert split[part] == synthetic_splits(cfg)[part]
    old = {s for group in expanded_splits(cfg).values() for _, s in group}
    new = {s for _, s in split["test"]}
    assert old.isdisjoint(new)
    assert len(new) == len(split["test"]) == len(SCENARIOS) * opts["test_per_kind"]
    assert split["test"] != plan(cfg, {**opts, "test_seed": 123})["test"]
    with pytest.raises(ValueError):
        plan(cfg, {**opts, "training_seeds": [3, 3]})
    with pytest.raises(ValueError):
        plan(cfg, {**opts, "test_per_kind": 1})


def test_aggregate_distances_not_ensemble_predictions():
    d = np.array([[[0, 5]], [[0, 0]]], float)
    metrics = summarize(d, 1)
    assert metrics["ADE_m"] == 1.25
    assert metrics["FDE_m"] == 2.5
    assert metrics["RMSE_m"] == 2.5
    assert metrics["p95_ADE_m"] == pytest.approx(2.375)
    assert metrics["error_1s_m"] == 0 and "error_3s_m" not in metrics
    with pytest.raises(ValueError):
        summarize(-d, 1)


def paired_rows():
    # Opposite seed effects cancel across the two scenario families, but
    # only if the same seeds are sampled in both strata on every draw.
    data = []
    for kind, sign in (("a", 1), ("b", -1)):
        for recording in (1, 2):
            for seed in (1, 2):
                data.append(
                    dict(
                        kind=kind,
                        scene=f"{kind}-{recording}",
                        seed=seed,
                        windows=3,
                        delta_ADE_m=sign * seed - 0.25,
                        delta_FDE_m=sign * recording,
                    )
                )
    return pd.DataFrame(data)


def test_bootstrap_preserves_paired_seeds_and_resamples_complete_recordings():
    data = paired_rows()
    result = paired_intervals(data, 1000, 42)
    shuffled = paired_intervals(data.sample(frac=1, random_state=1), 1000, 42)
    pd.testing.assert_frame_equal(result, shuffled)
    ade, fde = result[result.kind == "all"].itertuples()
    assert ade.delta_m == ade.low_m == ade.high_m == -0.25
    assert ade.improved_recordings == 2 and ade.improved_seeds == 2
    assert fde.low_m < 0 < fde.high_m
    assert fde.delta_m == 0
    with pytest.raises(ValueError):
        paired_intervals(data.iloc[1:], 200, 4)
    with pytest.raises(ValueError):
        paired_intervals(pd.concat([data, data.iloc[:1]]), 200, 4)
    data.loc[0, "windows"] += 1
    with pytest.raises(ValueError):
        paired_intervals(data, 200, 4)


def test_micro_study_end_to_end_and_integrity(tmp_path):
    cfg = load_config()
    cfg = replace(
        cfg,
        training={**cfg.training, "epochs": 1, "device": "cpu", "cpu_threads": 1},
        model={"num_layers": 1, "hidden_size": 8, "dropout": 0.0},
        data={**cfg.data, "scenes_per_kind": 3, "max_cars": 1, "stride": 18},
    )
    opts = dict(
        training_seeds=[8, 17],
        test_seed=401,
        test_per_kind=2,
        bootstrap_seed=6,
        bootstrap_draws=100,
    )
    train_study(cfg, opts, tmp_path)
    out = tmp_path / "results"
    tables = replay(tmp_path, out, classifiers=False)
    assert len(tables["metrics"]) == 4 and len(tables["by_seed"]) == 6
    assert len(tables["paired"]) == 32
    assert (out / "comparison.png").stat().st_size > 1000
    assert not (out / "maneuvers").exists()
    assert len(tables["leave_one_out"]) == len(SCENARIOS)
    meta = tmp_path / "run.json"
    original = meta.read_bytes()
    run = json.loads(original)
    run["scenes"]["test"][0] = run["scenes"]["train"][0]
    meta.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        read_run(tmp_path)
    meta.write_bytes(original)
    (tmp_path / "checkpoints/8/lstm.pt").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="checksum"):
        replay(tmp_path, out, classifiers=False)


def test_published_study_tables_and_checkpoints():
    folder = ROOT / "demo/study"
    cfg, run, models = read_run(folder)
    info = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
    assert info["run_sha256"] == sha256((folder / "run.json").read_bytes()).hexdigest()
    for (seed, name), entry in models.items():
        path = folder / "checkpoints" / str(seed) / ARCHITECTURES[name]
        assert sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    assert (
        info["classifier_sha256"]
        == sha256((ROOT / "demo/maneuvers.npz").read_bytes()).hexdigest()
    )
    pairs = pd.read_csv(folder / "paired.csv")
    opts = run["options"]
    assert pairs.scene.nunique() == info["test_recordings"]
    assert pairs.groupby("seed").windows.sum().eq(info["test_windows"]).all()
    intervals = paired_intervals(pairs, opts["bootstrap_draws"], opts["bootstrap_seed"])
    saved = pd.read_csv(folder / "intervals.csv")
    pd.testing.assert_frame_equal(intervals, saved, atol=1e-8)
    metrics = pd.read_csv(folder / "metrics.csv").set_index("model")
    horizon = pd.read_csv(folder / "horizon.csv")
    assert len(horizon) == cfg.future
    for name in metrics.index:
        assert horizon[name].mean() == pytest.approx(metrics.loc[name, "ADE_m"])
        assert horizon[name].iloc[-1] == pytest.approx(metrics.loc[name, "FDE_m"])
    for metric in ("ADE", "FDE"):
        col = f"{metric}_m"
        delta = metrics.at["Interaction LSTM", col] - metrics.at["LSTM", col]
        assert delta == pytest.approx(pairs["delta_" + col].mean())
    classes = pd.read_csv(folder / "maneuvers/metrics.csv")
    assert (classes[classes.horizon_s == cfg.forecast_s].windows == info["test_windows"]).all()


def test_study_dashboard():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=50).run()
    app.radio[0].set_value("Сравнение моделей").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 4
    app.radio[2].set_value("FDE").run()
    assert any("Δ FDE" in item.value for item in app.caption)
    app.selectbox[1].select("jam").run()
    assert not app.exception and "Время, мс" not in app.dataframe[0].value.columns
    app.radio[1].set_value("Крупные ошибки").run()
    assert not app.error and not app.exception and len(app.dataframe[0].value) == 4
    app.selectbox[1].select("CA").run()
    assert not app.error and not app.exception
    app.radio[1].set_value("Манёвры").run()
    assert not app.exception and len(app.dataframe[1].value) == 6
    app.selectbox[1].select(1.0).run()
    app.radio[2].set_value("longitudinal").run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    app.radio[0].set_value("Плеер").run()
    assert not app.exception and app.slider[0].value >= 0


def test_precision_recall_plot_area_and_counts():
    from sklearn.metrics import auc

    folder = ROOT / "demo/study/maneuvers"
    cfg, _, _ = read_run(folder.parent)
    data = pd.read_csv(folder / "classes.csv")
    totals = pd.read_csv(folder / "confusion.csv")
    with np.load(folder / "curves.npz", allow_pickle=False) as archive:
        for record in data.to_dict(orient="records"):
            label = record["class"]
            mask = (totals.actual == label) & (totals.horizon_s == record["horizon_s"])
            assert totals.loc[mask, "count"].sum() == record["support"]
            if label in ("KEEP_LANE", "CONSTANT_SPEED") or not record["support"]:
                continue
            key = f"{label}_{round(record['horizon_s'] * cfg.hz)}"
            rr, pp = archive[key]
            assert auc(rr, pp) == pytest.approx(record["pr_auc"], abs=1e-10)
