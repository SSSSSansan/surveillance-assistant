"""Расчёты для страницы «Timeline» (T83): без Streamlit, чтобы тестировать отдельно.

Новых моделей и таблиц нет: события берутся из events, проверка VLM из vlm_results, кадры из срезов архива.
Кандидаты, которых VLM не подтвердила, показываются отдельно и никогда не выдаются за факт."""
import functools
import html
import os

from agent import tools
from agent.archive_helpers import fmt_clock

TYPE_LABELS = {"enter": "Entered", "exit": "Exited", "approach_zone": "Approached zone", "leave_zone": "Left zone",
               "dwell_in_zone": "Stayed in zone", "pick_up": "Picked up object", "put_down": "Put down object",
               "abandoned_object": "Object left behind", "pickup_or_put_candidate": "Picked up or put down"}
CV, CONFIRMED, UNVERIFIED, REJECTED = "Detected by CV", "Confirmed by VLM", "Not verified", "Rejected by VLM"
STATUSES = [CV, CONFIRMED, UNVERIFIED, REJECTED]
DEFAULT_STATUSES = [CV, CONFIRMED, UNVERIFIED]
# «Подошёл к зоне» и подобные идут десятками и забивают ленту: сразу показываем остальное, их добавляет фильтр
ZONE_LABELS = [TYPE_LABELS[k] for k in ("approach_zone", "leave_zone", "dwell_in_zone")]
STATUS_CLASS = {CV: "cv", CONFIRMED: "ok", UNVERIFIED: "un", REJECTED: "no"}


def event_status(ev):
    """Тот же смысл, что у правила видимости в agent/tools.py."""
    if ev.get("vlm_status") == "rejected":
        return REJECTED
    if not ev.get("needs_vlm"):
        return CV
    return CONFIRMED if ev.get("vlm_status") == "confirmed" else UNVERIFIED


def list_event_videos(conn):
    _, rows = tools._run("SELECT DISTINCT video_id FROM events ORDER BY video_id", [], conn)
    return [r[0] for r in rows]


def load_events(conn, video_id):
    """Все события видео с результатом VLM, по времени. Без лимита в 200 строк, который стоит у функций агента."""
    variant = tools._resolve_vlm_variant(video_id, None, conn=conn)
    names, rows = tools._run(tools._SELECT + tools._FROM + "WHERE e.video_id = %s ORDER BY e.t_start, e.event_id",
                             [variant, video_id], conn)
    out = []
    for row in rows:
        ev = dict(zip(names, row))
        ev["needs_vlm"] = bool(ev["needs_vlm"])
        ev["status"] = event_status(ev)
        ev["label"] = TYPE_LABELS.get(ev["event_type"], ev["event_type"])
        out.append(ev)
    return out


def default_labels(labels):
    """Типы, выбранные при открытии: всё, кроме перемещений по зонам. Других событий нет: пусто, то есть все."""
    return [x for x in labels if x not in ZONE_LABELS]


def filter_events(events, types=(), statuses=(), zone=None, track=None, t_range=None):
    """Пустой список типов или статусов = без фильтра. Время: событие пересекается с окном, как в agent/tools.py."""
    return [e for e in events
            if (not types or e["label"] in types) and (not statuses or e["status"] in statuses)
            and (zone is None or e["zone_id"] == zone) and (track is None or e["track_id"] == track)
            and (not t_range or (e["t_end"] >= t_range[0] and e["t_start"] <= t_range[1]))]


def table_rows(events):
    return [{"Time": fmt_clock(e["t_start"]), "Event": e["label"], "Status": e["status"],
             "Person": "-" if e["track_id"] is None else f"#{e['track_id']}", "Zone": e["zone_id"] or "-",
             "Duration, s": round(float(e["t_end"]) - float(e["t_start"]), 1), "ID": e["event_id"]} for e in events]


def picked_index(selection, n):
    """Номер выбранной строки из ответа st.dataframe(on_select=...). Ничего не выбрано или строка исчезла: None."""
    try:
        rows = selection["selection"]["rows"]
    except (KeyError, TypeError):
        return None
    return rows[0] if rows and isinstance(rows[0], int) and 0 <= rows[0] < n else None


def nearest_snapshot(snapshots, t):
    """(срез, расстояние в секундах). Срезы идут раз в 30 с, поэтому кадр почти никогда не совпадает с событием точно."""
    if not snapshots:
        return None, None
    s = min(snapshots, key=lambda x: (abs(float(x["t"]) - float(t)), x["t"]))
    return s, abs(float(s["t"]) - float(t))


@functools.lru_cache(maxsize=256)
def _browser_codec(path, mtime):
    with open(path, "rb") as f:
        data = f.read()
    return any(tag in data for tag in (b"avc1", b"avc3", b"vp09", b"av01"))


def clip_plays_in_browser(path):
    """Клипы из cv/detect_events.py записаны в mp4v: браузер показывает вместо них чёрный прямоугольник."""
    try:
        return _browser_codec(str(path), os.path.getmtime(path))
    except OSError:
        return False


def lane_svg(events, selected=None, width=1000):
    """Лента: строка на тип события, отрезок от начала до конца, цвет по статусу, выбранное событие обведено."""
    if not events:
        return '<div class="muted">no events</div>'
    order = [v for v in TYPE_LABELS.values()]
    labels = sorted({e["label"] for e in events}, key=lambda x: (order.index(x) if x in order else 99, x))
    left, right, step, bottom = 210, 20, 38, 28
    t0 = min(float(e["t_start"]) for e in events)
    t1 = max(float(e["t_end"]) for e in events)
    w, height = width - left - right, step * len(labels) + bottom

    def x(t):
        return left + (w / 2 if t1 == t0 else (float(t) - t0) / (t1 - t0) * w)

    parts = []
    for i, name in enumerate(labels):
        y = step * i + step / 2
        count = sum(e["label"] == name for e in events)
        parts.append(f'<line x1="{left}" x2="{left + w}" y1="{y}" y2="{y}" class="tl-g"/>'
                     f'<text x="{left - 12}" y="{y + 4}" class="tl-nm" text-anchor="end">{html.escape(str(name))}'
                     f'<tspan class="tl-ct" dx="8">{count}</tspan></text>')
    for e in events:
        y = step * labels.index(e["label"]) + step / 2
        a, b = x(e["t_start"]), x(e["t_end"])
        sel = " tl-sel" if selected is not None and e["event_id"] == selected else ""
        tip = html.escape(f"{fmt_clock(e['t_start'])} {e['label']} · {e['status']} · {e['event_id']}")
        parts.append(f'<rect x="{a - 3:.1f}" y="{y - 6}" width="{max(b - a, 0) + 6:.1f}" height="12" rx="6" '
                     f'class="tl-{STATUS_CLASS[e["status"]]}{sel}"><title>{tip}</title></rect>')
    for k in range(5):
        t = t0 + (t1 - t0) * k / 4
        parts.append(f'<text x="{x(t):.1f}" y="{height - 6}" class="tl-ax" text-anchor="middle">{fmt_clock(t)}</text>')
        if t1 == t0:
            break
    return (f'<svg viewBox="0 0 {width} {height}" class="tl" role="img" '
            f'aria-label="Timeline, {len(events)} events">{"".join(parts)}</svg>')


def legend_html(events):
    present = {e["status"] for e in events}
    return '<div class="tl-legend">' + "".join(
        f'<span><i class="tl-key tl-key-{STATUS_CLASS[s]}"></i>{s}</span>' for s in STATUSES if s in present) + "</div>"


TIMELINE_CSS = """
<style>
.tl{width:100%;height:auto}.tl-g{stroke:var(--border);stroke-width:1}.tl-ax{fill:var(--muted);font-size:12px}
.tl-nm{fill:var(--text);font-size:13px}.tl-ct{fill:var(--muted)}
.tl rect{cursor:default}.tl rect:hover{opacity:1}
.tl-cv{fill:var(--primary);opacity:.6}.tl-ok{fill:#2f9e62}.tl-un{fill:var(--card);stroke:#c47a12;stroke-width:2;stroke-dasharray:4 2}
.tl-no{fill:#9aa4b2;opacity:.6}.tl .tl-sel{stroke:var(--text);stroke-width:3;stroke-dasharray:none;opacity:1}
.tl-legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:8px;font-size:13px;color:var(--muted)}
.tl-legend span{display:inline-flex;align-items:center;gap:6px}.tl-key{width:16px;height:10px;border-radius:5px;display:inline-block}
.tl-key-cv{background:var(--primary);opacity:.6}.tl-key-ok{background:#2f9e62}.tl-key-un{border:2px dashed #c47a12}
.tl-key-no{background:#9aa4b2;opacity:.6}
</style>
"""
