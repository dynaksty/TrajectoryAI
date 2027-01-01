"""Start from the repository root with python -m streamlit run app/main.py."""

from base64 import b64encode
from math import isfinite
from time import monotonic

import streamlit as st
import torch

from src.config import ROOT, load_config
from src.data.features import neighbors, observed_neighbors
from src.data.maneuvers import targets
from src.inference.network import CHECKPOINT, NeuralForecast
from src.inference.predictor import predict
from src.metrics.risk_metrics import assess
from src.metrics.trajectory_metrics import distances, scores
from src.models.classifier import DEMO_MODEL, LOCAL_MODEL, load_models, predict_maneuvers
from src.simulation.generator import generate_scene
from src.simulation.scenarios import SCENARIOS
from src.visualization.charts import error_chart
from src.visualization.maneuvers import maneuver_card
from src.visualization.road import road_svg

st.set_page_config(
    page_title="TrajectoryAI · Highway Lab",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html("""<style>
header[data-testid="stHeader"]{background:transparent;display:none}
.stMainBlockContainer{max-width:1550px;padding:1.55rem 2.4rem 1rem}
div[data-testid="stVerticalBlock"]{gap:.7rem}
div[data-testid="stButton"] button{min-height:2.55rem}
.ta-head,.ta-title,.ta-row,.ta-pair,.ta-legend{display:flex;align-items:center;justify-content:space-between}
.ta-head{padding-bottom:14px;border-bottom:1px solid #283448;margin-bottom:3px;flex-wrap:wrap;gap:8px}
.ta-brand{font-size:26px;font-weight:720;letter-spacing:-.9px;display:flex;align-items:center;gap:10px}
.ta-badge,.ta-tag{font-size:11px;letter-spacing:1.4px;color:#a6b8d0;text-transform:uppercase;font-weight:600}
.ta-badge{background:#122c38;color:#70dbfa;padding:7px 12px;border-radius:20px}
.ta-prob{display:grid;align-items:center;grid-template-columns:104px 1fr 66px;gap:7px;font-size:13px;font-variant-numeric:tabular-nums;color:#afc0d7;margin:6px 0}
.ta-prob>span:last-child{text-align:right}
.ta-best{color:#f5faff;font-weight:650}
.ta-track{display:block;height:6px;background:#283549;border-radius:4px;overflow:hidden}
.ta-track i{height:100%;display:block;background:#6684a9;border-radius:4px}
.ta-best .ta-track i{background:#ffae57}
.ta-fact{color:#4ee3a4;font-size:12px}
.ta-axis{border-top:1px solid #2b3c52;padding-top:9px;margin:9px 0 4px}
.ta-hint{font-size:12px;color:#abbbcf;margin-top:8px}
.ta-risk{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;font-size:13px;color:#afc0d7}
.ta-risk b{display:block;font-size:18px;color:#e9f1fb;font-weight:550;margin-top:4px}
@media(max-width:980px){.ta-risk{grid-template-columns:repeat(2,1fr)}}
.ta-panel{background:#121c29;border:1px solid #263449;border-radius:14px;padding:17px 19px;margin-bottom:10px}
.ta-title{font-size:17px;font-weight:650;margin-bottom:12px}
.ta-row{padding:7px 0;color:#a9bace;font-size:14px;gap:8px}
.ta-row b{color:#e2ebfb;text-align:right;font-weight:550;font-variant-numeric:tabular-nums}
.ta-pair{gap:12px;border-top:1px solid #2b3c52;padding:12px 0 5px}
.ta-pair div{flex:1}
.ta-val{font-size:28px;letter-spacing:-.8px;font-weight:600;font-variant-numeric:tabular-nums}
.ta-val small{font-size:13px;font-weight:400;letter-spacing:0;color:#b1c2d7}
.ta-legend{font-size:13px;gap:16px;justify-content:flex-start;flex-wrap:wrap;color:#b5c3d6;margin:4px 0 8px}
.ta-legend i{display:inline-block;width:20px;height:3px;vertical-align:middle;margin-right:6px;border-radius:4px}
@media(max-width:850px){.stMainBlockContainer{padding:2.4rem 1rem 1rem}.ta-tag{letter-spacing:.8px}}
</style>""")
cfg = load_config()
ss = st.session_state


@st.cache_data(show_spinner=False)
def replay_data(kind, seed, config):
    return generate_scene(kind, seed, config)


@st.cache_resource(show_spinner="Загружаю веса LSTM…")
def load_network(path, modified, config):
    return NeuralForecast(path, config, config.training["device"])


@st.cache_resource(show_spinner="Загружаю классификаторы…")
def load_forests(path, modified, config):
    return load_models(path, config)


def stop():
    ss.playing = False


def reset():
    ss.playing = False
    ss.pop("cursor", None)


def seek():
    ss.clock = monotonic()
    ss.start_frame = ss.cursor


def scrub():
    ss.cursor = ss.scrub_frame
    seek()


def fmt(value, unit="м"):
    return f"{value:.2f} {unit}" if isfinite(value) else "—"


def svg_image(svg):
    data = b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img style="display:block;width:100%" alt="Автомагистраль и траектории" src="data:image/svg+xml;base64,{data}"/>'


def row(label, value):
    return f'<div class="ta-row"><span>{label}</span><b>{value}</b></div>'


def pair(label, value, unit):
    return f'<div><div class="ta-tag">{label}</div><div class="ta-val">{value} <small>{unit}</small></div></div>'


ss.setdefault("playing", False)
measured = ss.get("section") == "Дорожные данные"
badge = "Реальные записи　 ·　 5 Гц" if measured else f"Синтетика　 ·　 {cfg.hz} Гц"
st.html(f"""<div class="ta-head">
<div class="ta-brand"><span style="font-size:27px;color:#52caff;line-height:1">◩</span>
<span>Trajectory<span style="color:#52caff">AI</span></span></div>
<span class="ta-tag">Лаборатория прогнозирования　 /　 Автомагистраль</span>
<span class="ta-badge">●　 {badge}</span></div>""")
view = st.radio(
    "Раздел",
    ["Плеер", "Сравнение моделей", "Дорожные данные"],
    key="section",
    horizontal=True,
    label_visibility="collapsed",
    on_change=stop,
)
if view == "Дорожные данные":
    from src.visualization.highway import report

    report()
    st.stop()
if view == "Сравнение моделей":
    from src.visualization.benchmark import report

    report(svg_image)
    st.stop()

models = {"CV": "Постоянная скорость", "CA": "Постоянное ускорение"}
networks = {}
sources = {}
for name, path in (
    ("LSTM", CHECKPOINT),
    ("Interaction LSTM", CHECKPOINT.with_name("interaction_lstm.pt")),
):
    weights = path if path.is_file() else ROOT / "demo" / path.name
    if not weights.is_file():
        continue
    try:
        net = load_network(weights, weights.stat().st_mtime_ns, cfg)
        if net.interaction != (name == "Interaction LSTM"):
            raise ValueError("Проверь имя файла модели.")
        networks[name] = net
        sources[name] = weights.parent
        label = "LSTM + соседи" if net.interaction else name
        models[name] = f"{label} · {str(net.device).upper()}"
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        st.warning(f"Веса {name} не подходят. {exc}")
if len(networks) < 2:
    st.info(
        "Чтобы обучить обе сети, запусти python -m src.training.train_interaction и обнови страницу."
    )
elif len(set(sources.values())) > 1:
    st.info(
        "Выбраны локальные и демонстрационные веса. Для сравнения с одинаковой выборкой обучи обе сети через python -m src.training.train_interaction."
    )
forests = None
rf_path = LOCAL_MODEL if LOCAL_MODEL.is_file() else DEMO_MODEL
try:
    forests = load_forests(rf_path, rf_path.stat().st_mtime_ns, cfg)
except (ValueError, KeyError, OSError):
    st.warning(
        "Нет совместимых классификаторов. Запусти python -m src.training.train_maneuvers и обнови страницу."
    )
c1, c2, c3, c4, c5 = st.columns([2.5, 1.05, 2.25, 1.3, 1.05])
kind = c1.selectbox("Сценарий", list(SCENARIOS), format_func=SCENARIOS.get, on_change=reset)
seed = c5.number_input("Seed", 0, 2**31 - 1, cfg.seed, on_change=reset)
df = replay_data(kind, seed, cfg)
car_id = c2.selectbox(
    "Автомобиль", sorted(df.id.unique().tolist()), format_func=lambda i: f"#{i:02}"
)
model = c3.selectbox(
    "Модель",
    list(models),
    index=len(models) - 1 if networks else 0,
    format_func=models.get,
)
horizons = cfg.horizons
steps = c4.selectbox(
    "Горизонт",
    horizons,
    index=len(horizons) - 1,
    format_func=lambda i: f"{i / cfg.hz:g} с",
    on_change=stop,
)
track = df[df.id == car_id].reset_index(drop=True)
first, last = cfg.past - 1, len(track) - steps - 1
ss.setdefault("cursor", min(last, max(first, round(cfg.hz * 5.6))))
ss.cursor = min(ss.cursor, last)
layers = ["История", "Факт", "Прогноз", "Транспорт", "ID", "Риск"]
with st.expander("Слои визуализации"):
    enabled = [
        label
        for col, label in zip(st.columns(len(layers)), layers)
        if col.checkbox(label, True)
    ]
running = ss.playing


@st.fragment(run_every=max(0.1, 0.8 / cfg.hz) if running else None)
def player():
    # Single-item CPU inference is faster without a thread pool on most laptops.
    if (
        model in networks
        and networks[model].device.type == "cpu"
        and torch.get_num_threads() != 1
    ):
        torch.set_num_threads(1)
    if ss.playing:
        elapsed = (monotonic() - ss.clock) * cfg.hz * ss.get("rate", 1.0)
        ss.cursor = min(last, ss.start_frame + int(elapsed))
        if ss.cursor >= last:
            ss.playing = False
            st.rerun()
    frame = df[df.frame == ss.cursor]
    hist = track.iloc[ss.cursor + 1 - cfg.past : ss.cursor + 1]
    ego = hist.iloc[-1]

    def forecast(name):
        context = observed_neighbors(hist, df) if name == "Interaction LSTM" else None
        return predict(hist, name, steps, cfg, networks.get(name), context=context)

    pred, ms = forecast(model)
    other = None
    if model in networks and len(networks) == 2:
        other = "LSTM" if model == "Interaction LSTM" else "Interaction LSTM"
        reference, _ = forecast(other)
    surroundings = neighbors(frame, ego)
    _, mask, ids = surroundings
    panel = ""
    if forests is not None:
        probabilities = predict_maneuvers(forests, hist, surroundings, steps, cfg)
    # Read the future only after the trajectory and both maneuver forecasts are complete.
    future = track.iloc[ss.cursor + 1 : ss.cursor + 1 + steps]
    truth = future[["x", "y"]].to_numpy()
    if forests is not None:
        actual = None
        if "Факт" in enabled:
            actual = targets(
                ego.lane,
                ego.vx,
                future.lane.to_numpy(),
                future.vx.to_numpy(),
                cfg.maneuvers["speed_delta_mps"],
            )
        panel = maneuver_card(probabilities, steps / cfg.hz, actual)
    past = hist[["x", "y"]].to_numpy()
    error = scores(pred, truth, cfg.hz)
    risk = assess(ego, frame, pred, cfg.hz)
    errors = distances(pred, truth)
    other_errors = distances(reference, truth) if other else None
    chart = error_chart(errors, cfg.hz, selected=model, reference=other_errors, other=other)
    left, right = st.columns([2.65, 1.05], gap="medium")
    with left:
        st.html(
            svg_image(
                road_svg(
                    frame,
                    ego,
                    past,
                    truth,
                    pred,
                    cfg.simulation.lane_width,
                    enabled,
                    risk.danger_ids,
                    set(ids[mask]),
                )
            )
        )
        legend = {
            "История": "#4dc5ff",
            "Факт": "#4ee3a4",
            "Прогноз": "#ffae57",
            "Риск": "#ff646e",
        }
        items = "".join(
            f'<span><i style="background:{color}"></i>{label}</span>'
            for label, color in legend.items()
            if label in enabled
        )
        st.html(
            f'<div class="ta-legend">{items}<span style="margin-left:auto">{ego.time:.1f} c　 /　 {last / cfg.hz:.1f} c</span></div>'
        )
        a, b, c, d, e = st.columns([1.5, 0.65, 4.4, 0.65, 1.05], vertical_alignment="center")
        if a.button("Пауза" if ss.playing else "▶ Старт", type="primary", width="stretch"):
            if ss.cursor == last:
                ss.cursor = first
            ss.playing = not ss.playing
            seek()
            st.rerun()
        if b.button("−", help="Назад на один кадр", width="stretch"):
            ss.cursor = max(first, ss.cursor - 1)
            seek()
            st.rerun()
        if d.button("＋", help="Вперёд на один кадр", width="stretch"):
            ss.cursor = min(last, ss.cursor + 1)
            seek()
            st.rerun()
        # Timed reruns must not compete with a browser-owned slider value.
        if ss.playing:
            c.progress((ss.cursor - first) / (last - first))
        else:
            ss.scrub_frame = ss.cursor
            c.slider(
                "Кадр",
                first,
                last,
                key="scrub_frame",
                label_visibility="collapsed",
                on_change=scrub,
            )
        e.selectbox(
            "Скорость",
            [0.25, 0.5, 1.0, 1.5, 2.0],
            index=2,
            key="rate",
            label_visibility="collapsed",
            format_func=lambda x: f"{x:g}×",
            on_change=seek,
        )
        st.html(
            '<div class="ta-tag" style="margin-top:10px">Ошибка положения по горизонту</div>'
        )
    with right:
        mode = "Грузовой" if ego.vehicle_type == "truck" else "Легковой"
        motion = (
            row("Полоса", f"{int(ego.lane)} из 3")
            + row("Ближайший зазор", fmt(risk.nearest))
            + row("Соседи", f"{mask.sum()} из 6")
        )
        metrics = row("Инференс модели", f"{ms:.3f} мс") + row("RMSE", fmt(error["RMSE_m"]))
        st.html(f"""
        <section class="ta-panel"><div class="ta-title">Автомобиль #{car_id:02}<span class="ta-tag">{mode}</span></div>
        <div class="ta-pair">{pair("Скорость", f"{3.6 * (ego.vx**2 + ego.vy**2) ** 0.5:.1f}", "км/ч")}{pair("Ускорение X", f"{ego.ax:+.2f}", "м/с²")}</div>{motion}</section>
        {panel}
        <section class="ta-panel"><div class="ta-title">Ошибка прогноза<span style="color:#ffae57">{model}</span></div>
        <div class="ta-pair">{pair("ADE", format(error["ADE_m"], ".2f"), "м")}{pair("FDE", format(error["FDE_m"], ".2f"), "м")}</div>{metrics}</section>
        """)
        st.caption(
            f"Две независимые оценки на {steps / cfg.hz:g} с. Полоса определяется по первому переходу центра машины, скорость — по изменению от {cfg.maneuvers['speed_delta_mps']:g} м/с."
        )

    with left:
        if other:

            def summary(name, values, color):
                return (
                    f'<span><i style="background:{color}"></i><b>{name}</b>'
                    f"　ADE {values.mean():.3f} м　FDE {values[-1]:.3f} м</span>"
                )

            st.html(
                '<div class="ta-legend ta-compare">'
                + summary(model, errors, "#ffae57")
                + summary(other, other_errors, "#bba4ff")
                + "</div>"
            )
        st.plotly_chart(
            chart,
            theme=None,
            config={"displayModeBar": False},
            key="errors",
        )

        st.html(f"""
        <section class="ta-panel"><div class="ta-title">Сближение<span class="ta-tag">Соседи · CV</span></div>
        <div class="ta-risk"><div>TTC<b>{fmt(risk.ttc, "с")}</b></div><div>THW<b>{fmt(risk.thw, "с")}</b></div>
        <div>Мин. зазор<b>{fmt(risk.minimum)}</b></div><div>Пересечение<b>{"Да" if risk.overlap else "Нет"}</b></div></div></section>""")


player()
st.caption(
    "Только для исследований. Прочерк означает отсутствие подходящего лидера или конечного значения. На шкале доступны кадры с полной историей и известным будущим."
)
