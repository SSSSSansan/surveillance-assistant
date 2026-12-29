"""Логотип: диафрагма объектива из шести лепестков. На стартовом экране она плавно открывается и закрывается.

Обычный SVG в виде строк: без файлов, интернета и Streamlit. В страницу вставляется как data-URI, поэтому
id градиентов не конфликтуют между собой."""
import base64
import math

BLADES, R = 6, 100
OPEN, HALF, CLOSED = 62, 40, 0          # расстояние от центра до края лепестка


def _blades(d):
    """Контуры лепестков. Край каждого лежит на прямой в d от центра; закрываясь, диафрагма ещё и поворачивается.
    Соседние лепестки делят общую границу, поэтому при любом d между ними нет ни щелей, ни нахлёста."""
    step, turn = 2 * math.pi / BLADES, math.radians(-20 - 50 * (1 - d / OPEN))
    half, far = d * math.tan(step / 2), 2.2 * R

    def point(i, along):
        a = turn + i * step
        return f"{d * math.cos(a) - along * math.sin(a):.1f} {d * math.sin(a) + along * math.cos(a):.1f}"
    return [f"M{point(i, -half)}L{point(i, far)}L{point(i - 1, far)}Z" for i in range(BLADES)]


def _svg(paths):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="-104 -104 208 208">
<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="-80" y1="-80" x2="80" y2="80">
<stop offset="0" stop-color="#38BDF8"/><stop offset="1" stop-color="#3978E8"/></linearGradient>
<clipPath id="c"><circle r="{R}"/></clipPath></defs>
<g clip-path="url(#c)" fill="url(#g)" stroke="#fff" stroke-width="5" stroke-linejoin="round">{paths}</g></svg>"""


def logo_svg():
    return _svg("".join(f'<path d="{p}"/>' for p in _blades(HALF)))


def aperture_svg(seconds=6, frames=16):
    """Анимация: открыта, закрывается, на миг закрыта, открывается. Шаги по косинусу, поэтому ход плавный."""
    steps = [CLOSED + (OPEN - CLOSED) * (1 + math.cos(2 * math.pi * k / frames)) / 2 for k in range(frames + 1)]
    keys = [_blades(d) for d in steps]
    return _svg("".join(
        f'<path d="{keys[0][i]}"><animate attributeName="d" dur="{seconds}s" repeatCount="indefinite" '
        f'values="{";".join(k[i] for k in keys)}"/></path>' for i in range(BLADES)))


def data_uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
