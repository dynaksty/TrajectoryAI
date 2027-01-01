"""Offline highway study. Stored aggregate scores and live inference on real windows."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ROOT, Config, Road
from src.data.maneuvers import AXES, observations
from src.inference.network import NeuralForecast
from src.metrics.trajectory_metrics import scores
from src.models import constant_acceleration as ca
from src.models import constant_velocity as cv
from src.models.classifier import load_models
from src.visualization.benchmark import COLORS, LABELS, classification_report, graph, table

PATH = ROOT / "demo/highway"
SITES = {"US-101": "NGSIM · US-101", "I-24": "I-24 MOTION · запад"}
SOURCES = {"physics": "—", "I-80": "I-80", "synthetic": "Синтетика"}


@st.cache_resource(show_spinner=False)
def models(path, source, config, hashes, forest_hash):
    cfg = Config(**{**config, "simulation": Road(**config["simulation"])})
    folder = path if source == "I-80" else path.parent
    for name, digest in hashes.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checkpoint changed: {name}")
    forest = path / "maneuvers/maneuvers.npz"
    if sha256(forest.read_bytes()).hexdigest() != forest_hash:
        raise ValueError("Classifier checkpoint changed")
    return (
        cfg,
        NeuralForecast(folder / "lstm.pt", cfg, "cpu"),
        NeuralForecast(folder / "interaction_lstm.pt", cfg, "cpu"),
        load_models(forest, cfg),
    )


def comparison(site, source):
    def selected(name):
        df = pd.read_csv(PATH / name)
        return df[(df.test == site) & df.training.isin(["physics", source])].copy()

    data = selected("metrics.csv")
    data.training = data.training.map(SOURCES)
    curves = selected("horizon.csv")
    chart, numbers = st.columns([1, 1.23], gap="medium")
    with chart:
        st.markdown("#### Ошибка по времени")
        fig = go.Figure()
        for model, line in curves.groupby("model", sort=False):
            fig.add_scatter(
                x=line.seconds,
                y=line.error_m,
                name=model,
                mode="lines",
                line=dict(width=2.5, color=COLORS[model]),
                hovertemplate="%{y:.3f} м<extra></extra>",
            )
        fig.update_xaxes(ticksuffix=" с", rangemode="tozero")
        fig.update_yaxes(ticksuffix=" м", rangemode="tozero")
        graph(fig, 280)
    with numbers:
        st.markdown("#### Ошибки на тестовой дороге")
        table(
            data[["model", "training", "ADE_m", "FDE_m", "RMSE_m", "median_ms"]].rename(
                columns={"training": "Обучение"}
            )
        )
        st.caption(
            "ADE усредняет расстояние до факта за все 25 шагов. FDE учитывает только пятую секунду. Время — медиана одиночного прогноза на CPU."
        )
        st.download_button(
            "Скачать результаты по обеим дорогам",
            (PATH / "metrics.csv").read_bytes(),
            "highway_metrics.csv",
            "text/csv",
        )


def replay(site, source, run):
    forest_run = json.loads((PATH / "maneuvers/run.json").read_text(encoding="utf-8"))
    cfg, net, social, forests = models(
        PATH, source, run["config"], run["weights"][source], forest_run["weights"]
    )
    with np.load(PATH / f"{site}.npz", allow_pickle=False) as data:
        history, target, context = (data[key] for key in ("history", "target", "context"))
    left, middle, right = st.columns([1, 1.3, 1.5], vertical_alignment="center")
    left.markdown("#### Прогноз по записи")
    i = middle.slider("Номер окна", 1, len(history), 1) - 1
    model = right.selectbox("Модель прогноза", list(COLORS), index=3)
    h, c, truth = history[i], context[i], target[i]
    v = h[-1, 2:4]
    if model == "CV":
        pred = cv.predict([0, 0], v, cfg.future, cfg.hz)
    elif model == "CA":
        pred = ca.predict([0, 0], v, h[-1, 4:6], cfg.future, cfg.hz)
    elif model == "LSTM":
        pred = net.batch(h[None])[0]
    else:
        pred = social.batch(h[None], c[None])[0]
    errors = scores(pred, truth, cfg.hz)
    plot, result = st.columns([1.55, 1], gap="large")
    with plot:
        fig = go.Figure()
        for label, track, color in (
            ("История", h[:, :2], "#52caff"),
            ("Факт", truth, "#4ee3a4"),
            (model, pred, "#ffae57"),
        ):
            if label != "История":
                track = np.vstack(([0, 0], track))
            fig.add_scatter(
                x=track[:, 0],
                y=track[:, 1],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=3),
                marker=dict(size=4),
                hovertemplate="X %{x:.2f} м · Y %{y:.2f} м<extra></extra>",
            )
        fig.add_vline(x=0, line_color="#8497ad", line_dash="dash")
        fig.update_xaxes(title="Вдоль дороги, м")
        fig.update_yaxes(
            title="Влево, м",
            range=[
                min(-1, float(h[:, 1].min()), float(truth[:, 1].min()), float(pred[:, 1].min()))
                - 0.2,
                max(1, float(h[:, 1].max()), float(truth[:, 1].max()), float(pred[:, 1].max()))
                + 0.2,
            ],
        )
        graph(fig, 300, hover="closest")
        st.caption(
            "Последнее наблюдение находится в начале координат. Масштаб осей различается. Окна выбраны случайно до оценки ошибок."
        )
    with result:
        a, b = st.columns(2)
        a.metric("ADE окна", f"{errors['ADE_m']:.2f} м")
        b.metric("FDE окна", f"{errors['FDE_m']:.2f} м")
        st.caption(
            f"Скорость {np.linalg.norm(v) * 3.6:.1f} км/ч　·　Соседей в кадре {int(c[-1, :, -1].sum())} из 6"
        )
        st.markdown("**Манёвры на 5 с · Random Forest, I-80**")
        obs = observations(h, (c[-1, :, :5], c[-1, :, 5], None), cfg.hz)
        row = np.append(obs, cfg.forecast_s)[None]
        for col, (axis, labels) in zip(st.columns(2), AXES.items()):
            ps = forests[axis].probabilities(row)[0]
            for label, prob in zip(labels, ps):
                col.caption(f"{LABELS[label]}　{prob:.1%}")


def report():
    run = json.loads((PATH / "run.json").read_text(encoding="utf-8"))
    site_col, mode_col, source_col = st.columns([1, 1.35, 1.35], vertical_alignment="bottom")
    site = site_col.selectbox("Тестовая дорога", list(SITES), format_func=SITES.get)
    mode = mode_col.radio("Результаты", ["Траектории", "Манёвры"], horizontal=True)
    source = source_col.radio(
        "Обучение нейросетей",
        ["I-80", "synthetic"],
        horizontal=True,
        format_func=SOURCES.get,
        disabled=mode == "Манёвры",
    )
    n = f"{run['windows'][site]:,}".replace(",", " ")
    note = (
        "Три минутных фрагмента US-101, пять основных полос."
        if site == "US-101"
        else "Минутный фрагмент на запад из открытой выборки fatlonder/i24. Покрытие соседей неполное."
    )
    st.caption(
        f"{note} Окон прогноза на 5 секунд — {n}. Окна пересекаются. В обучение и валидацию эта дорога не входила."
    )
    if mode == "Манёвры":
        st.caption(
            "Оба классификатора обучены на двух фрагментах I-80 и откалиброваны на третьем. Метки вычислены по наблюдаемой полосе и изменению скорости."
        )
        audit = pd.read_csv(PATH / "maneuvers/label_audit.csv").set_index("split").loc[site]
        st.caption(
            f"За 5 секунд отмечена смена полосы в {int(audit.crossed)} окнах. "
            f"В {int(audit.ended_in_original_lane)} из них машина закончила прогнозный интервал "
            "в исходной полосе. Метка фиксирует первое пересечение границы."
        )
        classification_report(PATH / "maneuvers" / site, run["config"]["hz"])
    else:
        comparison(site, source)
        st.divider()
        replay(site, source, run)
    st.caption(
        "[NGSIM · USDOT](https://data.transportation.gov/d/8ect-6jqj)　·　[I-24 MOTION · Gloudemans et al., 2023](https://doi.org/10.1016/j.trc.2023.104311)　·　[Методика и ограничения](https://github.com/dynaksty/TrajectoryAI/blob/main/docs/HIGHWAY_RU.md)"
    )
