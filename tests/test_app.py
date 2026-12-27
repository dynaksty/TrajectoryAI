from streamlit.testing.v1 import AppTest

from src.config import ROOT


def markup(app):
    assert not app.exception
    return "".join(element.proto.body for element in app.get("html"))


def test_replay():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
    assert "Автомобиль #01" in markup(app)
    assert "data:image/svg+xml;base64," in markup(app)
    old = app.slider[0].value
    app.button[2].click().run()
    assert app.slider[0].value == old + 1
    app.selectbox[0].select("jam").run()
    app.selectbox[1].select(2).run()
    app.selectbox[2].select("CA").run()
    app.selectbox[3].select(5).run()
    app.slider[0].set_value(34).run()
    assert "Автомобиль #02" in markup(app) and ">CA<" in markup(app)
    assert app.slider[0].value == 34
    app.checkbox[2].uncheck().run()
    assert "Прогноз</span>" not in markup(app)
    app.button[0].click().run()
    assert app.button[0].label == "Пауза"
    app.button[0].click().run()
    assert "Старт" in app.button[0].label


def test_replay_inference_matches_network():
    from src.config import load_config
    from src.inference.network import CHECKPOINT, NeuralForecast
    from src.metrics.trajectory_metrics import scores
    from src.simulation.generator import generate_scene

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
    app.selectbox[2].select("LSTM").run()
    cfg = load_config()
    i = app.slider[0].value
    track = generate_scene("lane_change", cfg.seed, cfg).query("id == 1")
    path = CHECKPOINT if CHECKPOINT.exists() else ROOT / "demo/lstm.pt"
    network = NeuralForecast(path, cfg, "cpu")
    pred = network(track.iloc[i - cfg.past + 1 : i + 1])
    target = track.iloc[i + 1 : i + 1 + cfg.future][["x", "y"]].to_numpy()
    error = scores(pred, target, cfg.hz)
    assert ">LSTM<" in markup(app)
    assert f"{error['ADE_m']:.2f} <small>м" in markup(app)
    assert f"{error['FDE_m']:.2f} <small>м" in markup(app)


def test_maneuvers_react_to_time_and_horizon():
    import re

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=45).run()

    def bars():
        return re.findall(r'ta-track"><i style="width:([\d.]+)%', markup(app))

    full = bars()
    assert len(full) == 6 and "Манёвры · 5 с" in markup(app)
    assert "Факт из записи" in markup(app)
    app.checkbox[1].uncheck().run()
    assert "Факт из записи" not in markup(app) and full == bars()
    app.slider[0].set_value(14).run()
    earlier = bars()
    assert earlier != full
    app.selectbox[3].select(5).run()
    assert bars() != earlier and "Манёвры · 1 с" in markup(app)
    assert app.slider[0].value == 14
    one_second = bars()
    app.selectbox[2].select("CA").run()
    assert bars() == one_second


def test_interaction_comparison_matches_same_frame():
    from src.config import load_config
    from src.data.features import observed_neighbors
    from src.inference.network import CHECKPOINT, NeuralForecast
    from src.metrics.trajectory_metrics import scores
    from src.simulation.generator import generate_scene

    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=45).run()
    app.selectbox[2].select("Interaction LSTM").run()
    app.selectbox[3].select(15).run()
    cfg = load_config()
    i = app.slider[0].value
    scene = generate_scene("lane_change", cfg.seed, cfg)
    track = scene[scene.id == 1]
    hist = track.iloc[i - cfg.past + 1 : i + 1]
    target = track.iloc[i + 1 : i + 16][["x", "y"]].to_numpy()
    path = CHECKPOINT.with_name("interaction_lstm.pt")
    if not path.exists():
        path = ROOT / "demo" / path.name
    pred = NeuralForecast(path, cfg, "cpu")(hist, observed_neighbors(hist, scene))
    error = scores(pred[:15], target, cfg.hz)
    assert ">Interaction LSTM<" in markup(app)
    assert f"ADE {error['ADE_m']:.3f} м　FDE {error['FDE_m']:.3f} м" in markup(app)
    assert "ta-compare" in markup(app)
    app.selectbox[2].select("CV").run()
    assert "ta-compare" not in markup(app)


def test_demo_examples_from_window_report(monkeypatch, tmp_path):
    import pandas as pd

    import src.inference.network as network

    # Use the packaged pair even if the developer has local checkpoints.
    monkeypatch.setattr(network, "CHECKPOINT", tmp_path / "lstm.pt")
    rows = pd.read_csv(ROOT / "demo/interaction/windows.csv")
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=45).run()
    for pos in (rows.delta_m.idxmin(), rows.delta_m.idxmax()):
        example = rows.iloc[pos]
        _, kind, seed = example.scene.split("-")
        app.selectbox[0].select(kind).run()
        app.number_input[0].set_value(int(seed)).run()
        app.selectbox[1].select(int(example.vehicle_id)).run()
        app.slider[0].set_value(int(example.frame)).run()
        for model in ("LSTM", "Interaction LSTM"):
            ade = example[model + " ADE_m"]
            fde = example[model + " FDE_m"]
            assert f"<b>{model}</b>　ADE {ade:.3f} м　FDE {fde:.3f} м" in markup(app)
