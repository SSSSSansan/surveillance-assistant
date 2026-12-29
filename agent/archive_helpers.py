"""Чистые функции для страницы «Архив событий» и показа кадров в чате (без Streamlit: тестируются отдельно).
Текст одежды приходит от VLM и не доверяется: в HTML он экранируется, цвет берётся только из белого списка."""
import html

COLOR_HEX = {"red": "#d64545", "green": "#3d9a55", "blue": "#3d6fd1", "light blue": "#7fb6ea",
             "black": "#222222", "white": "#f2f2f2", "gray": "#8c8c8c", "yellow": "#e8c53a",
             "orange": "#e88a3a", "brown": "#8a5a3c", "pink": "#e58fb0", "purple": "#8a5ac0",
             "beige": "#d8c8a8", "maroon": "#7a2a3a"}
UNKNOWN_HEX = "#c8c8c8"


def fmt_clock(t):
    """90 -> '1:30', 125.5 -> '2:05' (секунды округляются вниз)."""
    s = int(max(float(t), 0))
    return f"{s // 60}:{s % 60:02d}"


def color_hex(name):
    """Цвет точки для названия цвета. Неизвестное значение -> серый; 'dark blue' -> по последнему слову."""
    v = (name or "").strip().lower().replace("grey", "gray")
    if v in COLOR_HEX:
        return COLOR_HEX[v]
    return COLOR_HEX.get(v.split()[-1], UNKNOWN_HEX) if v else UNKNOWN_HEX


def person_label(p):
    color, typ = p.get("clothing_color") or "unknown", p.get("clothing_type") or "unknown"
    if color == "unknown" and typ == "unknown":
        return "could not determine"
    return " ".join(x for x in (color, typ) if x != "unknown")


def chip_html(p):
    """Плашка человека: цветная точка + «red sweater». Безопасна для unsafe_allow_html."""
    return (f'<span class="chip"><span class="dot" style="background:{color_hex(p.get("clothing_color"))}"></span>'
            f'{html.escape(person_label(p))}</span>')


def people_html(people):
    return "".join(chip_html(p) for p in people) or '<span class="muted">no people described</span>'


def grouped_people_html(people):
    """Плашки без повторов, частые первыми: «3 × black jacket»."""
    groups = {}
    for p in people:
        groups.setdefault(person_label(p), []).append(p)
    out = []
    for label, same in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = f"{len(same)} × " if len(same) > 1 else ""
        out.append(f'<span class="chip"><span class="dot" style="background:{color_hex(same[0].get("clothing_color"))}">'
                   f'</span>{n}{html.escape(label)}</span>')
    return "".join(out)


def people_bars_svg(snapshots, width=1000, height=210):
    """Столбики «сколько людей на срезе» по времени. Подписан только максимум, остальное во всплывающей подсказке."""
    snaps = sorted(snapshots, key=lambda s: s["t"])
    if not snaps:
        return '<div class="muted">no snapshots</div>'
    left, top, bottom = 30, 22, 26
    peak = max(s["people_count"] for s in snaps)
    unit = max(1, -(-peak // 4))                       # сетка целыми числами, не больше четырёх делений
    y_max = unit * max(1, -(-peak // unit))
    plot, slot = height - top - bottom, (width - left) / len(snaps)
    bar, every = min(26.0, slot * .6), -(-len(snaps) // 14)
    y = lambda v: top + plot * (1 - v / y_max)
    out = []
    for v in range(0, y_max + 1, unit):
        out.append(f'<line x1="{left}" x2="{width}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="pb-g"/>'
                   f'<text x="{left - 9}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    for i, s in enumerate(snaps):
        n, cx = s["people_count"], left + slot * (i + .5)
        h, r = plot * n / y_max, 4
        tip = f'{fmt_clock(s["t"])}, people: {n}'
        shape = (f'<path class="pb-b" d="M{cx - bar / 2:.1f} {y(0):.1f}v{-(h - r):.1f}q0 {-r} {r} {-r}h{bar - 2 * r:.1f}'
                 f'q{r} 0 {r} {r}v{h - r:.1f}z"/>' if h > r and bar > 2 * r else "")
        out.append(f'<g class="pb"><title>{tip}</title><rect x="{left + slot * i:.1f}" y="{top}" width="{slot:.1f}" '
                   f'height="{plot}" fill="transparent"/>{shape}</g>')
        if n == peak and n:
            out.append(f'<text x="{cx:.1f}" y="{y(n) - 7:.1f}" text-anchor="middle" class="pb-v">{n}</text>')
        if i % every == 0:
            out.append(f'<text x="{cx:.1f}" y="{height - 6}" text-anchor="middle">{fmt_clock(s["t"])}</text>')
    return (f'<svg viewBox="0 0 {width} {height}" class="pbars" role="img" '
            f'aria-label="People per snapshot, {len(snaps)} snapshots">{"".join(out)}</svg>')


ARCHIVE_CSS = """<style>
.pbars{width:100%;height:auto;display:block}.pbars text{fill:var(--muted);font-size:12.5px}
.pbars .pb-v{fill:var(--text);font-weight:600}.pb-g{stroke:var(--border);stroke-width:1}
.pb-b{fill:var(--primary)}.pb:hover .pb-b{fill:var(--accent)}
.apanel{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:18px 20px;margin-bottom:.6rem}
.astats{display:flex;flex-wrap:wrap;gap:8px 40px;margin-bottom:12px}.astats div{color:var(--muted);font-size:.88rem}
.astats b{display:block;color:var(--text);font-size:1.5rem;font-weight:600;letter-spacing:-.02em;line-height:1.25}
</style>"""


def stats_html(summary):
    """Панель статистики видео: четыре числа и столбики по срезам."""
    items = [("snapshots", summary["snapshots_count"]), ("people at most", summary["max_people"]),
             ("busiest moment", ", ".join(fmt_clock(t) for t in summary["max_people_t"][:3])),
             ("people on average", f'{summary["avg_people"]:.1f}')]
    cells = "".join(f"<div><b>{html.escape(str(v))}</b>{k}</div>" for k, v in items)
    return f'<div class="apanel"><div class="astats">{cells}</div>{people_bars_svg(summary["snapshots"])}</div>'


def filter_options(snapshots):
    """Какие цвета и типы одежды есть в архиве (без 'unknown'), для фильтров."""
    colors, types = set(), set()
    for s in snapshots:
        for p in s.get("people", []):
            if p.get("clothing_color") not in (None, "unknown"):
                colors.add(p["clothing_color"])
            if p.get("clothing_type") not in (None, "unknown"):
                types.add(p["clothing_type"])
    return sorted(colors), sorted(types)


def match_snapshots(snapshots, colors=(), types=()):
    """Копии срезов с полем matched. Без фильтров matched = False у всех. Цвет И тип (если заданы оба)
    должны относиться к одному и тому же человеку; внутри списка цветов/типов достаточно любого."""
    colors, types = set(colors), set(types)
    out = []
    for s in snapshots:
        matched = False
        if colors or types:
            matched = any((not colors or p.get("clothing_color") in colors) and
                          (not types or p.get("clothing_type") in types) for p in s.get("people", []))
        out.append({**s, "matched": matched})
    return out


def collect_snapshots(steps):
    """Срезы из результатов search_by_clothing (matches) и count_people_at (один срез), без повторов.
    Результат get_snapshot_summary сюда не попадает: весь архив смотрят на странице «Архив»."""
    seen, out = set(), []
    for step in steps:
        res = step.result if hasattr(step, "result") else step
        if not isinstance(res, dict) or not res.get("ok", True):
            continue
        items = list(res["matches"]) if isinstance(res.get("matches"), list) else []
        if isinstance(res.get("maybe_matches"), list):      # T61: низкая уверенность классификатора, кадры показываем
            items += [{**m, "uncertain": True} for m in res["maybe_matches"] if isinstance(m, dict)]
        if res.get("snapshot_id") and res.get("found"):
            items.append({k: res.get(k) for k in ("video_id", "snapshot_id", "t", "frame_path", "people_count")})
        for sn in items:
            if not isinstance(sn, dict) or "snapshot_id" not in sn:
                continue
            key = (sn.get("video_id"), sn["snapshot_id"])
            if key not in seen:
                seen.add(key)
                out.append(sn)
    return out


# ---------- карточки архива (вёрстка в HTML, чтобы вид не зависел от внутреннего устройства Streamlit) ----------
import base64  # noqa: E402
import functools  # noqa: E402
import io  # noqa: E402
import os  # noqa: E402


import re  # noqa: E402

_DATA_URI = re.compile(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+")   # строго base64: в атрибут src ничего лишнего не попадёт


@functools.lru_cache(maxsize=512)
def _thumb_cached(path_str, mtime, max_w):
    try:
        from PIL import Image
        with Image.open(path_str) as im:
            im = im.convert("RGB")
            im.thumbnail((max_w, max_w))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001  (нет Pillow, битый файл и т. п.: карточка покажет заглушку)
        return None


def thumb_data_uri(path, max_w=360):
    """Уменьшенный кадр как data-URI для вставки в HTML-карточку. None, если файла нет или он не читается."""
    if not path:
        return None
    try:
        return _thumb_cached(str(path), os.path.getmtime(path), max_w)
    except OSError:
        return None


def snapshot_text(s):
    """Текст карточки: описания людей одной строкой (чистый текст, в HTML экранируется при выводе)."""
    descs = [(p.get("description") or person_label(p)) for p in s.get("people", [])]
    if descs:
        return "; ".join(descs)
    return "No one in the frame." if s.get("people_count") == 0 else "Clothing not described yet (VLM)."


def search_snapshots(snapshots, query):
    """Поиск по описанию: подстрока без учёта регистра в тексте, цвете, типе и номере среза."""
    q = (query or "").strip().lower()
    if not q:
        return list(snapshots)
    out = []
    for s in snapshots:
        hay = " ".join([snapshot_text(s), str(s.get("snapshot_id", "")), fmt_clock(s["t"])] +
                       [f"{p.get('clothing_color', '')} {p.get('clothing_type', '')}" for p in s.get("people", [])])
        if q in hay.lower():
            out.append(s)
    return out


def sort_snapshots(snapshots, newest_first=True):
    return sorted(snapshots, key=lambda s: s["t"], reverse=bool(newest_first))


def card_html(s, thumb_uri=None, matched=False, missing_text="frame not found"):
    """HTML одной карточки среза. Всё, что пришло из базы (описания от VLM, пути), экранируется;
    картинка вставляется только как data:image/..., созданная thumb_data_uri."""
    if isinstance(thumb_uri, str) and _DATA_URI.fullmatch(thumb_uri):
        img = f'<img src="{thumb_uri}" alt="">'
    else:
        img = f'<div class="noimg">{html.escape(missing_text)}</div>'
    head = (f'<span class="ts">{fmt_clock(s["t"])}</span>'
            f'<span class="meta">{html.escape(str(s.get("snapshot_id", "")))} · {s["t"]:g} s</span>'
            f'<span class="badge">people: {int(s.get("people_count", 0))}</span>')
    if matched:
        head += '<span class="badge hit">match</span>'
    people, text = s.get("people"), html.escape(snapshot_text(s))
    # 15 описаний подряд читать невозможно: на виду плашки, описания раскрываются по клику
    body = (f'<div>{grouped_people_html(people)}</div><details><summary>Descriptions</summary>'
            f'<div class="card-text">{text}</div></details>' if people else f'<div class="card-text">{text}</div>')
    return (f'<div class="card{" hit" if matched else ""}"><div class="card-img">{img}</div><div class="card-body">'
            f'<div class="card-head">{head}</div>{body}</div></div>')