"""Small probability bars for the Streamlit telemetry panel."""

from src.data.maneuvers import AXES

RU = {
    "KEEP_LANE": "По полосе",
    "LANE_CHANGE_LEFT": "Влево",
    "LANE_CHANGE_RIGHT": "Вправо",
    "CONSTANT_SPEED": "Стабильно",
    "ACCELERATION": "Разгон",
    "DECELERATION": "Торможение",
}


def percent(p):
    if p < 0.001:
        return "&lt;0,1%"
    if p > 0.999:
        return "&gt;99,9%"
    return f"{100 * p:.1f}%".replace(".", ",")


def maneuver_card(probs, seconds, actual=None):
    """Render the two distributions separately. The optional truth only adds markers."""
    parts = [
        f'<section class="ta-panel"><div class="ta-title">Манёвры · {seconds:g} с'
        '<span class="ta-tag">Random Forest</span></div>'
    ]
    for i, (axis, labels) in enumerate(AXES.items()):
        title = ("Полоса", "Скорость")[i]
        parts.append(f'<div class="ta-tag ta-axis">{title}</div>')
        top = max(labels, key=probs[axis].get)
        for j, label in enumerate(labels):
            p = probs[axis][label]
            mark = (
                '<span class="ta-fact">●</span>'
                if actual is not None and actual[i] == j
                else ""
            )
            style = "ta-prob ta-best" if top == label else "ta-prob"
            parts.append(
                f'<div class="{style}"><span>{RU[label]} {mark}</span>'
                f'<span class="ta-track"><i style="width:{100 * p:.4f}%"></i></span>'
                f"<span>{percent(p)}</span></div>"
            )
    if actual is not None:
        parts.append('<div class="ta-hint"><span class="ta-fact">●</span> Факт из записи</div>')
    parts.append("</section>")
    return "".join(parts)
