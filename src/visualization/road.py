"""Vector highway: metric close-up and full forecast with expanded lateral axis."""

from math import ceil, degrees, floor

import numpy as np

BLUE, GREEN, ORANGE = "#4dc5ff", "#4ee3a4", "#ffae57"


def _vehicle(car, x, y, scale, selected, danger, neighbor):
    length, width = car.length * scale, car.width * scale
    color = (
        "#ff646e" if danger else "#52caff" if selected else "#a5b4c9" if neighbor else "#78869b"
    )
    a, b = length / 2, width / 2
    cabin = min(length * 0.57, width * 1.4)
    cab_center = a - cabin * 0.72 if car.vehicle_type == "truck" else 0
    body = f'<g transform="translate({x:.2f} {y:.2f}) rotate({-degrees(car.heading):.2f})">'
    if selected or danger:
        body += f'<rect x="{-a - 6}" y="{-b - 6}" width="{length + 12}" height="{width + 12}" rx="10" stroke="{color}" stroke-width="2" fill="{color}" fill-opacity=".09"/>'
    body += f"""
    <rect x="{-a}" y="{-b + 3}" width="{length}" height="{width}" rx="6" fill="#060911" opacity=".6"/>
    <rect x="{-a}" y="{-b}" width="{length}" height="{width}" rx="6" fill="{color}"/>
    <rect x="{-a + 3}" y="{-b + 2}" width="{length - 6}" height="2" rx="1" fill="#fff" opacity=".45"/>
    <g transform="translate({cab_center} 0)">
    <rect x="{-cabin / 2}" y="{-b + 2}" width="{cabin}" height="{width - 4}" rx="5" fill="#1a2a3e"/>
    <rect x="{-cabin * 0.31}" y="{-b + 5}" width="{cabin * 0.54}" height="{width - 10}" rx="3" fill="{color}"/>
    <path d="M {cabin * 0.32} {-b + 4} l 4 {width - 8}" stroke="#72899f" stroke-width="2"/>
    </g>"""
    for side in (-1, 1):
        body += f'<path d="M {-a + 2} {side * (b - 4)} v {-side * 6}" stroke="#ff6a6e" stroke-width="3"/>'
        body += f'<path d="M {a - 2} {side * (b - 4)} v {-side * 6}" stroke="#effaff" stroke-width="3"/>'
    if selected:
        body += f'<path d="M {a + 10} -6 l 7 6 -7 6" fill="none" stroke="{color}" stroke-width="3"/>'
    return body + "</g>"


def road_svg(frame, ego, past, truth, pred, lane_width, layers, danger, neighbor_ids):
    """Render a trusted SVG string from numeric states. Center the viewport on ego."""
    scale = 16
    origin = 380
    center = 161
    edge = center - 1.5 * lane_width * scale
    lower = 2 * center - edge
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 432" width="100%" role="img" aria-label="Автомагистраль и траектории" style="display:block;font:14px sans-serif">
    <defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0H0V20" fill="none" stroke="#273344" stroke-width="1"/></pattern>
    <clipPath id="mainroad"><rect x="0" y="29" width="1000" height="266"/></clipPath></defs>
    <rect width="1000" height="432" rx="14" fill="#131c29"/>
    <rect width="1000" height="296" rx="14" fill="url(#grid)"/>
    <g clip-path="url(#mainroad)">"""
    ]

    def px(x):
        return origin + (x - ego.x) * scale

    def py(y):
        return center - (y - lane_width) * scale

    svg += [f'<rect y="{edge - 15}" width="1000" height="{lower - edge + 30}" fill="#242e3e"/>']
    for y in (edge - 12, lower + 12):
        svg += [
            f'<path d="M0 {y}h1000" stroke="#8794a7" stroke-width="3" stroke-dasharray="10 9"/>'
        ]
    for i in range(4):
        y = edge + i * lane_width * scale
        dash = (
            ""
            if i in (0, 3)
            else f'stroke-dasharray="52 70" stroke-dashoffset="{ego.x * scale % 122}"'
        )
        svg += [
            f'<path d="M0 {y}h1000" stroke="#bdc9d6" opacity=".72" stroke-width="2.4" {dash}/>'
        ]
    for i in range(3):
        y = py(i * lane_width)
        for x in range(-1, 4):
            start = x * 370 - (ego.x * scale % 370)
            svg += [
                f'<path d="M{start} {y}h34m-10 -7l10 7 -10 7" fill="none" stroke="#aab9cf" stroke-width="3" opacity=".23"/>'
            ]
    for d in range(-20, 40, 10):
        x = origin + d * scale
        svg += [
            f'<path d="M{x} {lower + 19}v7" stroke="#76899e"/><text x="{x}" y="{lower + 41}" fill="#a5b4ca" text-anchor="middle">{d:+} м</text>'
        ]

    paths = [
        ("История", past, BLUE),
        ("Факт", np.vstack([past[-1], truth]), GREEN),
        ("Прогноз", np.vstack([past[-1], pred]), ORANGE),
    ]

    def traces(fx, fy, stroke):
        for label, coords, color in paths:
            if label not in layers:
                continue
            points = " ".join(f"{fx(x):.2f},{fy(y):.2f}" for x, y in coords)
            dash = 'stroke-dasharray="10 7"' if label == "Прогноз" else ""
            svg.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="{stroke}" fill="none" stroke-linecap="round" stroke-linejoin="round" {dash}/>'
            )
            x, y = coords[-1]
            svg.append(
                f'<circle cx="{fx(x)}" cy="{fy(y)}" r="4.3" fill="#121b28" stroke="{color}" stroke-width="2.5"/>'
            )

    traces(px, py, 4)
    for car in frame.itertuples():
        selected = car.id == ego.id
        if not selected and "Транспорт" not in layers:
            continue
        x, y = px(car.x), py(car.y)
        if -120 < x < 1120:
            alert = car.id in danger and "Риск" in layers
            svg.append(_vehicle(car, x, y, scale, selected, alert, car.id in neighbor_ids))
            if "ID" in layers:
                color = "#ff8188" if alert else BLUE if selected else "#d7dfe9"
                svg.append(
                    f'<text x="{x}" y="{y - car.width * scale / 2 - 9}" text-anchor="middle" fill="{color}" font-weight="bold" stroke="#131c29" stroke-width="4" paint-order="stroke">#{int(car.id):02}</text>'
                )
    svg += [
        "</g>",
        '<text x="20" y="22" fill="#abbbcf" letter-spacing="1.5" font-size="12">ВИД СВЕРХУ　 /　 1 : 1</text>',
        f'<text x="980" y="22" text-anchor="end" fill="#c5d3e6">X　{ego.x:.1f} м　　 →</text>',
    ]
    shown = [a for name, a, _ in paths if name in layers]
    bounds = np.vstack([*shown, past[-1]])
    x0 = floor((bounds[:, 0].min() - ego.x - 5) / 10) * 10
    x1 = ceil((bounds[:, 0].max() - ego.x + 5) / 10) * 10
    y0 = min(-lane_width * 0.5, bounds[:, 1].min() - 0.5)
    y1 = max(lane_width * 2.5, bounds[:, 1].max() + 0.5)

    def ox(x):
        return 20 + (x - ego.x - x0) * 960 / (x1 - x0)

    def oy(y):
        return 407 - (y - y0) * 69 / (y1 - y0)

    svg += [
        '<path d="M0 301h1000" stroke="#304058"/>',
        '<text x="20" y="325" font-size="12" fill="#abbbcf" letter-spacing="1.2">ВЕСЬ ГОРИЗОНТ　 /　 ОСЬ Y УВЕЛИЧЕНА</text>',
        f'<text x="978" y="325" text-anchor="end" fill="#a6b8cf">{x0:+} … {x1:+} м</text>',
    ]
    for i in range(4):
        svg.append(
            f'<path d="M20 {oy((i - 0.5) * lane_width)}h960" stroke="#50617a" stroke-dasharray="5 6"/>'
        )
    svg.append(f'<path d="M{ox(ego.x)} 335v76" stroke="#9eafc6"/>')
    traces(ox, oy, 3.2)
    svg.append(
        f'<circle cx="{ox(ego.x)}" cy="{oy(ego.y)}" r="5" stroke="white" fill="#19a9e3" stroke-width="2"/></svg>'
    )
    return "".join(svg)
