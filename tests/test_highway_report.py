import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT, load_config
from src.data.highway_sample import MANIFEST
from src.inference.network import NeuralForecast
from src.metrics.trajectory_metrics import scores

REPORT = ROOT / "demo/highway"


def test_real_report_is_consistent():
    run = json.loads((REPORT / "run.json").read_text())
    assert run["sha256"] == json.loads(MANIFEST.read_text())
    assert len(run["recordings"]) == 7
    metrics = pd.read_csv(REPORT / "metrics.csv")
    curves = pd.read_csv(REPORT / "horizon.csv")
    scenes = pd.read_csv(REPORT / "by_scene.csv")
    audit = pd.read_csv(REPORT / "maneuvers/label_audit.csv").set_index("split")
    assert len(metrics) == 12
    for site, folder in (("I-80", REPORT), ("synthetic", REPORT.parent)):
        for name, digest in run["weights"][site].items():
            assert sha256((folder / name).read_bytes()).hexdigest() == digest
    for row in metrics.itertuples():

        def select(frame):
            return frame[
                (frame.test == row.test)
                & (frame.training == row.training)
                & (frame.model == row.model)
            ]

        curve = select(curves)
        assert len(curve) == 25
        assert curve.error_m.mean() == pytest.approx(row.ADE_m)
        assert curve.error_m.iloc[-1] == pytest.approx(row.FDE_m)
        parts = select(scenes)
        assert parts.windows.sum() == run["windows"][row.test]
        assert np.average(parts.ADE_m, weights=parts.windows) == pytest.approx(row.ADE_m)
    for site in ("US-101", "I-24"):
        classes = pd.read_csv(REPORT / "maneuvers" / site / "classes.csv")
        lateral = classes[(classes.axis == "lateral") & (classes.horizon_s == 5)]
        assert lateral.support.sum() == run["windows"][site] == audit.loc[site, "windows"]
        assert (
            lateral[lateral["class"] != "KEEP_LANE"].support.sum() == audit.loc[site, "crossed"]
        )


def test_live_highway_replay_and_navigation():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=70).run()
    app.radio[0].set_value("Дорожные данные").run()
    assert not app.exception
    assert "Реальные записи" in "".join(x.proto.body for x in app.get("html"))
    app.selectbox[0].select("I-24").run()
    app.slider[0].set_value(7).run()
    assert not app.exception
    with np.load(REPORT / "I-24.npz") as data:
        x, c, y = (data[key][6:7] for key in ("history", "context", "target"))
    for source, path in [("I-80", REPORT), ("synthetic", REPORT.parent)]:
        app.radio[2].set_value(source).run()
        model = NeuralForecast(path / "interaction_lstm.pt", load_config(), "cpu")
        actual = scores(model.batch(x, c), y, 5)
        assert app.metric[0].value == f"{actual['ADE_m']:.2f} м"
        assert app.metric[1].value == f"{actual['FDE_m']:.2f} м"
    app.radio[1].set_value("Манёвры").run()
    assert not app.exception and len(app.dataframe) == 2
    assert int(app.dataframe[0].value.iloc[0]["Окон"]) == 1246
    app.radio[0].set_value("Плеер").run()
    assert not app.exception
    assert "Синтетика" in "".join(x.proto.body for x in app.get("html"))
