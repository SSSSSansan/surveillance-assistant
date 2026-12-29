"""Тесты страницы «Timeline» (T83, agent/timeline_helpers.py) и скрипта проверки функций (T82, eval/check_tools_pg.py).
Страница запускается в настоящем Streamlit без браузера (streamlit.testing), база: демо на SQLite.

Запуск: py -m eval.test_timeline"""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

from agent import timeline_helpers as th
from agent import tools
from agent.demo_db import make_demo_db
from database.embeddings import HashingEmbedder
from eval import check_tools_pg

ROOT = Path(__file__).resolve().parents[1]
FAILS = 0


def check(name, cond, info=""):
    global FAILS
    print(("OK   " if cond else "FAIL ") + name + ("" if cond else f"  | {info}"))
    FAILS += not cond


os.environ.pop("DATABASE_URL", None)
emb = HashingEmbedder()
conn = make_demo_db(embedder=emb)
VID = "test_video_01"

print("== события и статусы ==")
events = th.load_events(conn, VID)
n = conn.cursor().execute("SELECT COUNT(*) FROM events WHERE video_id = %s", [VID]).fetchall()[0][0]
check("загружены все события видео, по времени", len(events) == n and [e["t_start"] for e in events] == sorted(e["t_start"] for e in events))
visible = {e["event_id"] for e in tools.query_events(video_id=VID, limit=200, conn=conn)["events"]}
check("«факты» страницы = события, видимые ассистенту",
      {e["event_id"] for e in events if e["status"] in (th.CV, th.CONFIRMED)} == visible)
S = th.event_status
check("статусы", (S({"needs_vlm": False, "vlm_status": "not_checked"}), S({"needs_vlm": True, "vlm_status": "confirmed"}),
                  S({"needs_vlm": True, "vlm_status": "not_checked"}), S({"needs_vlm": True, "vlm_status": "rejected"}))
      == (th.CV, th.CONFIRMED, th.UNVERIFIED, th.REJECTED))
check("отклонённые события по умолчанию скрыты", th.REJECTED not in th.DEFAULT_STATUSES)

print("== фильтры ==")
check("без фильтров все события", len(th.filter_events(events)) == n)
lab = events[0]["label"]
check("фильтр по типу", {e["label"] for e in th.filter_events(events, types=[lab])} == {lab})
trk = next(e["track_id"] for e in events if e["track_id"] is not None)
check("фильтр по человеку", {e["track_id"] for e in th.filter_events(events, track=trk)} == {trk})
fake = [{"label": "a", "status": th.CV, "zone_id": None, "track_id": 0, "t_start": 5.0, "t_end": 9.0}]
check("track_id 0 это человек, а не «все»", th.filter_events(fake, track=1) == [] and th.filter_events(fake, track=0) == fake)
check("время: пересечение с окном", th.filter_events(fake, t_range=(8, 20)) == fake and th.filter_events(fake, t_range=(10, 20)) == [])
check("выбранная строка", th.picked_index({"selection": {"rows": [2]}}, 3) == 2)
check("нет выбора или строка исчезла", th.picked_index({"selection": {"rows": []}}, 3) is None
      and th.picked_index({"selection": {"rows": [3]}}, 3) is None and th.picked_index(None, 3) is None)

print("== кадр, клип, график ==")
check("ближайший срез и расстояние", th.nearest_snapshot([{"t": 0}, {"t": 30}, {"t": 60}], 41) == ({"t": 30}, 11.0))
check("срезов нет", th.nearest_snapshot([], 41) == (None, None))
with tempfile.TemporaryDirectory() as d:
    for name, tag in (("a.mp4", b"mp4v"), ("b.mp4", b"avc1")):
        Path(d, name).write_bytes(b"\0" * 50 + tag + b"\0" * 50)
    check("mp4v в браузере не играет, H.264 играет", not th.clip_plays_in_browser(Path(d, "a.mp4"))
          and th.clip_plays_in_browser(Path(d, "b.mp4")) and not th.clip_plays_in_browser(Path(d, "no.mp4")))
svg = th.lane_svg(events, events[0]["event_id"])
check("лента: по отметке на событие, выделено одно", svg.count("<rect") == n and svg.count("tl-sel") == 1)
bad = th.lane_svg([dict(events[0], label="<script>x</script>", event_id='"><img>')])
check("лента: данные из базы экранируются", "<script>" not in bad and "<img>" not in bad)
check("лента: одно событие нулевой длины", "<rect" in th.lane_svg([dict(events[0], t_start=3.0, t_end=3.0)]))

print("== страница в настоящем Streamlit ==")
from streamlit.testing.v1 import AppTest  # noqa: E402


def page(select=None):
    """select: номер строки, будто пользователь нажал на неё в таблице."""
    import streamlit as st
    real = st.dataframe

    def df(data, **kw):
        real(data, **kw)
        return {"selection": {"rows": [] if select is None else [select], "columns": []}}
    with mock.patch.object(st, "dataframe", df):
        at = AppTest.from_file(str(ROOT / "agent" / "app.py"), default_timeout=60).run()
        return at.switch_page("pages/5_Timeline.py").run()


def md(at):
    return "\n".join(m.value for m in at.markdown)


at = page()
check("страница открывается без ошибок", not at.exception and not at.error, [e.value for e in at.exception])
check("лента и подсказка на месте", '<svg viewBox' in md(at) and any("Tick a row" in c.value for c in at.caption))
default = th.filter_events(events, th.default_labels({e["label"] for e in events}), th.DEFAULT_STATUSES)
check("перемещения по зонам сразу не показаны, и об этом сказано", 0 < len(default) < n
      and any("Not shown" in c.value and f"{len(default)} of {n}" in c.value for c in at.caption), [c.value for c in at.caption])
check("без выбора справа первое событие", any(f"ID: {default[0]['event_id']}" in t.value for t in at.text))
i = next(k for k, e in enumerate(default) if e["status"] == th.UNVERIFIED)
at = page(i)
check("непроверенное событие: предупреждение", not at.exception and any("has not confirmed" in w.value for w in at.warning),
      [e.value for e in at.exception])
check("показано выбранное событие", any(f"ID: {default[i]['event_id']}" in t.value for t in at.text))
snaps = tools._run("SELECT DISTINCT video_id FROM snapshots", [], conn)[1]
if VID not in [r[0] for r in snaps]:
    check("у видео нет срезов: чужой кадр не показан", not any("people in frame" in c.value for c in at.caption)
          and any("no archive frames" in x.value for x in at.info))
else:
    check("показан кадр архива с расстоянием до события", any("people in frame" in c.value for c in at.caption))

print("== T82: скрипт проверки на демо-базе ==")
lines = []
ok, bad, skip = check_tools_pg.run_checks(conn, emb, out=lines.append)
check("на исправных функциях провалов нет", bad == 0 and ok >= 8, "\n".join(lines))
check("поиск по смыслу проверен", any(x.startswith("OK") and "по смыслу" in x for x in lines), "\n".join(lines))
with mock.patch.object(tools, "get_track_timeline", lambda **kw: {"ok": True, "count": 0, "events": []}):
    check("сломанная функция даёт провал", check_tools_pg.run_checks(conn, None, out=lambda x: None)[1] > 0)
with mock.patch.object(tools, "_connect", side_effect=RuntimeError("postgresql://u:secret@h/db")), \
        mock.patch("builtins.print") as pr:
    code = check_tools_pg.main([])
check("нет подключения: код 1, адрес и пароль не печатаются", code == 1 and "secret" not in str(pr.call_args_list))

print(f"\nИТОГО провалов: {FAILS}")
sys.exit(1 if FAILS else 0)
