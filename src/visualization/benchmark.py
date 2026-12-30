"""Read an immutable study report and reproduce individual failure cases on demand."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ROOT, Config, Road
from src.data.features import neighbors, observed_neighbors
from src.data.maneuvers import AXES
from src.inference.network import NeuralForecast
from src.inference.predictor import predict
from src.metrics.trajectory_metrics import distances
from src.simulation.generator import generate_scene
from src.simulation.scenarios import SCENARIOS
from src.visualization.road import road_svg

COLORS = {"CV": "#99abc2", "CA": "#ffae57", "LSTM": "#bba4ff", "Interaction LSTM": "#4ee3a4"}
NAMES = {
    "model": "Модель",
    "ADE_m": "ADE, м",
    "FDE_m": "FDE, м",
    "RMSE_m": "RMSE, м",
    "median_ADE_m": "Медиана ADE, м",
    "p95_ADE_m": "P95 ADE, м",
    "p95_FDE_m": "P95 FDE, м",
    "median_ms": "Время, мс",
    "seed": "Seed",
}
LABELS = {
    "KEEP_LANE": "Без смены полосы",
    "LANE_CHANGE_LEFT": "Влево",
    "LANE_CHANGE_RIGHT": "Вправо",
    "CONSTANT_SPEED": "Стабильная скорость",
    "ACCELERATION": "Разгон",
    "DECELERATION": "Торможение",
}


def graph(fig, height=335, *, categorical=False, hover="x unified"):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=155 if categorical else 50, r=22, t=10, b=36),
        font=dict(color="#b6c8df"),
        legend=dict(orientation="h", y=-0.18),
        hovermode="closest" if categorical else hover,
    )
    fig.update_xaxes(gridcolor="#273444", automargin=True)
    fig.update_yaxes(gridcolor="#273444", automargin=True)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def table(data):
    st.dataframe(
        data.rename(columns=NAMES),
        hide_index=True,
        width="stretch",
        column_config={
            NAMES.get(k, k): st.column_config.NumberColumn(format="%.3f")
            for k in data.select_dtypes("float").columns
        },
    )


def trajectory_report(path):
    intervals = pd.read_csv(path / "intervals.csv")
    curves = pd.read_csv(path / "horizon.csv")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("#### Ошибка положения по времени")
        fig = go.Figure()
        for model, color in COLORS.items():
            fig.add_scatter(
                x=curves.seconds,
                y=curves[model],
                name=model,
                mode="lines",
                line=dict(color=color, width=2.6, dash="dot" if model == "LSTM" else "solid"),
                hovertemplate="%{y:.3f} м<extra></extra>",
            )
        fig.update_xaxes(ticksuffix=" с", rangemode="tozero")
        fig.update_yaxes(ticksuffix=" м", rangemode="tozero")
        graph(fig)
        st.caption(
            "Каждая точка показывает среднее расстояние до фактической позиции в выбранный момент."
        )
    with right:
        title, selector = st.columns([3, 1.3], vertical_alignment="center")
        title.markdown("#### Вклад соседних машин")
        metric = selector.radio(
            "Показатель", ["ADE", "FDE"], horizontal=True, label_visibility="collapsed"
        )
        rows = intervals[(intervals.metric == metric) & (intervals.kind != "all")].sort_values(
            "delta_m"
        )
        overall = intervals[(intervals.kind == "all") & (intervals.metric == metric)].iloc[0]
        fig = go.Figure()
        for r in rows.itertuples():
            name = SCENARIOS[r.kind]
            c = "#4ee3a4" if r.delta_m < 0 else "#ffae57"
            fig.add_scatter(
                x=[r.low_m, r.high_m],
                y=[name, name],
                mode="lines",
                line=dict(width=3, color=c),
                showlegend=False,
                hoverinfo="skip",
            )
            fig.add_scatter(
                x=[r.delta_m],
                y=[name],
                mode="markers",
                marker=dict(color=c, size=10),
                showlegend=False,
                name=name,
                hovertemplate=f"{name}<br>Δ {r.delta_m:+.4f} м<br>95% [{r.low_m:+.4f}, {r.high_m:+.4f}]<extra></extra>",
            )
        low, high = min(0, rows.low_m.min()), max(0, rows.high_m.max())
        pad = max(0.06 * (high - low), 1e-6)
        fig.update_xaxes(
            range=[low - pad, high + pad],
            ticksuffix=" м",
            tickformat=".4f" if rows.delta_m.abs().max() < 0.01 else ".2f",
            nticks=5,
            zeroline=True,
            zerolinecolor="#91a5bd",
            zerolinewidth=1.5,
        )
        fig.update_yaxes(autorange="reversed")
        graph(fig, categorical=True)
        st.caption(
            f"Δ {metric} по всем записям {overall.delta_m:+.4f} м. 95%-й интервал [{overall.low_m:+.4f}, {overall.high_m:+.4f}] м. Слева от нуля точнее сеть с соседями."
        )
    col, select = st.columns([2, 1], vertical_alignment="center")
    col.markdown("#### Сравнение по сценариям")
    kind = select.selectbox(
        "Тип движения",
        ["all", *SCENARIOS],
        format_func=lambda k: SCENARIOS.get(k, "Все сценарии"),
        label_visibility="collapsed",
    )
    if kind == "all":
        data = pd.read_csv(path / "metrics.csv")
    else:
        data = pd.read_csv(path / "by_scenario.csv")
        data = data[data.kind == kind]
    table(data[[k for k in NAMES if k in data]])
    st.caption(
        "ADE — средняя ошибка за весь прогноз. FDE — ошибка последней точки. В 95% случаев ошибка не превышает P95. Время — медиана одного вызова с готовыми признаками."
    )
    with st.expander("Результаты отдельных запусков и проверка устойчивости"):
        runs = pd.read_csv(path / "by_seed.csv").dropna(subset=["seed"])
        runs["seed"] = runs.seed.astype(int)
        table(
            runs[["model", "seed", "ADE_m", "FDE_m", "RMSE_m", "p95_ADE_m"]].sort_values("seed")
        )
        st.markdown("**Разница между сетями при исключении одного типа движения**")
        omitted = pd.read_csv(path / "leave_one_out.csv")
        omitted["excluded_kind"] = omitted["excluded_kind"].map(SCENARIOS)
        table(
            omitted.rename(
                columns={
                    "excluded_kind": "Исключённый сценарий",
                    "delta_ADE_m": "Δ ADE, м",
                    "delta_FDE_m": "Δ FDE, м",
                }
            )
        )


def classification_report(path, hz):
    totals = pd.read_csv(path / "maneuvers/metrics.csv")
    classes = pd.read_csv(path / "maneuvers/classes.csv")
    horizon = st.selectbox(
        "Горизонт классификации",
        sorted(totals.horizon_s.unique(), reverse=True),
        format_func=lambda h: f"{h:g} с",
    )
    rows = totals[totals.horizon_s == horizon].copy()
    rows["axis"] = rows.axis.map(
        {"lateral": "Смена полосы", "longitudinal": "Изменение скорости"}
    )
    table(
        rows[
            [
                "axis",
                "windows",
                "accuracy",
                "always_keep_or_constant_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ]
        ].rename(
            columns={
                "axis": "Задача",
                "windows": "Окон",
                "accuracy": "Accuracy",
                "always_keep_or_constant_accuracy": "Без манёвра",
                "macro_precision": "Macro Precision",
                "macro_recall": "Macro Recall",
                "macro_f1": "Macro F1",
            }
        )
    )
    st.caption(
        "«Без манёвра» — точность прогноза, который всегда сохраняет полосу или скорость. Два классификатора Random Forest проверены один раз на тех же записях."
    )
    detail = classes[classes.horizon_s == horizon].copy()
    detail["class"] = detail["class"].map(LABELS)
    table(
        detail.drop(columns=["axis", "horizon_s"]).rename(
            columns={
                "class": "Класс",
                "support": "Факт",
                "predicted": "Прогноз",
                "precision": "Precision",
                "recall": "Recall",
                "f1": "F1",
                "pr_auc": "PR-AUC",
                "average_precision": "AP",
            }
        )
    )
    confusion = pd.read_csv(path / "maneuvers/confusion.csv")
    axis = st.radio(
        "Задача",
        list(AXES),
        horizontal=True,
        format_func=lambda key: "Смена полосы" if key == "lateral" else "Изменение скорости",
    )
    names = list(AXES[axis])
    selected = confusion[(confusion.horizon_s == horizon) & (confusion.axis == axis)]
    counts = (
        selected.pivot(index="actual", columns="predicted", values="count")
        .loc[names, names]
        .to_numpy()
    )
    rates = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Фактический и предсказанный класс")
        labels = [LABELS[k] for k in names]
        fig = go.Figure(
            go.Heatmap(
                x=labels,
                y=labels,
                z=rates,
                zmin=0,
                zmax=1,
                text=counts,
                texttemplate="%{text}",
                textfont=dict(size=16, color="#ffffff"),
                showscale=False,
                colorscale=[[0, "#172337"], [1, "#08666a"]],
                xgap=3,
                ygap=3,
                hovertemplate="Факт · %{y}<br>Прогноз · %{x}<br>%{text} окон · %{z:.1%}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", title="Факт")
        fig.update_xaxes(title="Прогноз")
        graph(fig, 310, categorical=True)
    with right:
        st.markdown("#### Точность и полнота")
        fig = go.Figure()
        with np.load(path / "maneuvers/curves.npz", allow_pickle=False) as archive:
            for label, color in zip(names[1:], ["#4dc5ff", "#ffae57"]):
                key = f"{label}_{round(horizon * hz)}"
                if key in archive:
                    rr, pp = archive[key]
                    fig.add_scatter(
                        x=rr,
                        y=pp,
                        mode="lines",
                        name=LABELS[label],
                        line=dict(color=color, width=2, simplify=False),
                        hovertemplate="Recall %{x:.3f}<br>Precision %{y:.3f}<extra></extra>",
                    )
        if fig.data:
            fig.update_xaxes(range=[0, 1.02], title="Recall")
            fig.update_yaxes(range=[0, 1.02], title="Precision")
            graph(fig, 310, hover="closest")
        else:
            st.caption("Недостаточно примеров для расчёта PR-кривой.")


def replay_case(folder, run, seed, row):
    settings = run["config"].copy()
    cfg = Config(simulation=Road(**settings.pop("simulation")), **settings)
    _, kind, scene_seed = row.scene.split("-")
    recording = generate_scene(kind, int(scene_seed), cfg)
    track = recording[recording.id == int(row.vehicle_id)]
    index = int(row.frame)
    hist = track.iloc[index + 1 - cfg.past : index + 1]
    ctx = observed_neighbors(hist, recording)
    models = {}
    for model, file in (("LSTM", "lstm.pt"), ("Interaction LSTM", "interaction_lstm.pt")):
        path = folder / "checkpoints" / str(seed) / file
        meta = next(m for m in run["models"] if m["seed"] == seed and m["model"] == model)
        if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("Вес модели не соответствует отчёту")
        models[model] = NeuralForecast(path, cfg, "cpu")
    paths = {
        m: predict(
            hist,
            m,
            cfg.future,
            cfg,
            models.get(m),
            context=ctx if m == "Interaction LSTM" else None,
        )[0]
        for m in COLORS
    }
    truth = track.iloc[index + 1 : index + 1 + cfg.future][["x", "y"]].to_numpy()
    errors = {name: distances(pred, truth) for name, pred in paths.items()}
    if not np.isclose(errors[row.model].mean(), row.ADE_m, atol=0.001):
        raise ValueError("Ошибка окна отличается от отчёта. Нужна повторная оценка.")
    frame = recording[recording.frame == index]
    ego = hist.iloc[-1]
    _, mask, ids = neighbors(frame, ego)
    svg = road_svg(
        frame,
        ego,
        hist[["x", "y"]].to_numpy(),
        truth,
        paths[row.model],
        cfg.simulation.lane_width,
        {"История", "Факт", "Прогноз", "Транспорт", "ID"},
        set(),
        set(ids[mask]),
    )
    return svg, errors


def failures(path, run, svg_image):
    data = pd.read_csv(path / "worst_windows.csv")
    a, b, c = st.columns([1.1, 1, 2.4])
    model = a.selectbox("Модель", list(COLORS), index=3)
    seed = b.selectbox("Seed обучения LSTM", run["options"]["training_seeds"])
    rows = data[(data.model == model) & (data.seed.isna() | (data.seed == seed))].reset_index(
        drop=True
    )

    def label(i):
        r = rows.iloc[i]
        kind = r.scene.split("-")[1]
        return f"{i + 1}. {SCENARIOS[kind]} · №{r.vehicle_id} · кадр {r.frame} · ADE {r.ADE_m:.2f} м"

    case = c.selectbox("Окно с большой ошибкой", list(rows.index), format_func=label)
    row = rows.iloc[case]
    svg, errors = replay_case(path, run, seed, row)
    left, right = st.columns([1.5, 1])
    with left:
        st.html(svg_image(svg))
        st.caption(
            f"Оранжевая линия — {model}. Зелёная — факт. Seed записи {row.scene.split('-')[-1]}."
        )
    with right:
        fig = go.Figure()
        for m, d in errors.items():
            fig.add_scatter(
                x=np.arange(1, len(d) + 1) / run["config"]["hz"],
                y=d,
                name=m,
                mode="lines",
                line=dict(color=COLORS[m], width=2),
                hovertemplate="%{y:.3f} м<extra></extra>",
            )
        fig.update_xaxes(ticksuffix=" с")
        fig.update_yaxes(ticksuffix=" м", rangemode="tozero")
        graph(fig, 285)
    table(
        pd.DataFrame(
            [{"model": m, "ADE_m": d.mean(), "FDE_m": d[-1]} for m, d in errors.items()]
        )
    )
    st.caption(
        "Для каждого запуска отобраны 10 окон с наибольшей ADE. Прогнозы пересчитаны на CPU для одного и того же автомобиля. У CV и CA нет обучаемых параметров."
    )


def report(svg_image):
    folders = {
        "Опубликованный эксперимент": ROOT / "demo/study",
        "Локальный эксперимент": ROOT / "reports/study",
        "Короткий тест": ROOT / "reports/study_quick",
    }
    available = {k: v for k, v in folders.items() if (v / "evaluation.json").is_file()}
    if not available:
        st.info("Нет сохранённых отчётов. Команда запуска — python -m src.training.study")
        return
    a, b = st.columns([2, 1], vertical_alignment="center")
    b.selectbox("Источник", list(available), key="report_source", label_visibility="collapsed")
    path = available[st.session_state.report_source]
    info = json.loads((path / "evaluation.json").read_text(encoding="utf-8"))
    data = (path / "run.json").read_bytes()
    if sha256(data).hexdigest() != info["run_sha256"]:
        st.warning("Конфигурация изменилась. Для этого запуска требуется пересчёт отчёта.")
        return
    run = json.loads(data)
    a.markdown(
        f"**{info['test_recordings']} записей**　·　{info['test_windows']:,} окон　·　"
        f"{len(run['options']['training_seeds'])} пар LSTM　·　{run['config']['forecast_s']:g} с　·　{info['device'].upper()}".replace(
            ",", " "
        )
    )
    pages = ["Траектории", "Крупные ошибки"]
    if info.get("classifier_sha256"):
        pages.append("Манёвры")
    section = st.radio("Отчёт", pages, horizontal=True, label_visibility="collapsed")
    if section == "Траектории":
        trajectory_report(path)
    elif section == "Манёвры":
        classification_report(path, run["config"]["hz"])
    else:
        try:
            failures(path, run, svg_image)
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(f"Окно недоступно. {exc}")
