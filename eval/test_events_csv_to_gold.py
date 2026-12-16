"""Тесты eval/events_csv_to_gold.py. SQLite (прослойка Shim), настоящая база не нужна.
Запуск из корня проекта: python -m eval.test_events_csv_to_gold"""
import contextlib
import csv
import io
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

from agent.demo_db import Shim
from database import init_db, stage4_loader
from eval import events_csv_to_gold as conv
from vlm.scan_video import CSV_COLUMNS

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def row(eid, verdict, **kw):
    r = {"event_id": eid, "clip": "clip1", "t_start": "10.0", "t_end": "12.0", "event_type": "enter",
         "actor_desc": "person in a red hoodie", "clothing_color": "red", "clothing_type": "hoodie", "object_desc": "",
         "zone_id": "", "vlm_note": "", "verdict": verdict, "fix_note": ""}
    r.update(kw)
    return r


def write(path, rows, delimiter=","):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, delimiter=delimiter)
        w.writeheader()
        w.writerows(rows)


def run(src, out, video="clip1"):
    so, se = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
        code = conv.main(["--csv", str(src), "--video-id", video, "--clock-offset-sec", "-30", "--out", str(out)])
    return code, so.getvalue() + se.getvalue()


def main():
    tmp = Path(tempfile.mkdtemp())
    src, out = tmp / "events.csv", tmp / "data" / "gold_events.json"

    print("== отбор по verdict и формат ==")
    write(src, [row("ev_001", "ok"), row("ev_002", "FIX", t_start="40", t_end="", fix_note="цвет исправлен",
                                        clothing_color="blue", actor_desc="person in a blue hoodie"),
                row("ev_003", "del"), row("ev_004", ""), row("", "add", t_start="5", t_end="6", event_type="exit"),
                row("ev_005", "ok", clip="clip2"), {k: "" for k in CSV_COLUMNS}])
    code, text = run(src, out)
    check("код 0", code == 0, text)
    doc = json.loads(out.read_text(encoding="utf-8"))
    by = {e["event_id"]: e for e in doc["events"]}
    check("взяты только ok, fix, add; по времени", [e["event_id"] for e in doc["events"]] == ["add_001", "ev_001", "ev_002"], doc)
    check("пропуски посчитаны по видам", "del: 1" in text and "пустой verdict: 1" in text and "другой клип: 1" in text, text)
    check("корень файла", {k: v for k, v in doc.items() if k != "events"} == {
        "video_id": "clip1", "dataset": "kbtu", "source_of_truth": "both", "clock_offset_sec": -30.0}, doc)
    check("поля события", list(by["ev_001"]) == ["event_id", "event_type", "t_start", "t_end", "actor_desc",
          "clothing_color", "clothing_type", "object_desc", "zone_id", "note"], list(by["ev_001"]))
    check("note: проверено / fix_note / добавлено вручную", by["ev_001"]["note"] == "черновик VLM, проверено человеком"
          and by["ev_002"]["note"] == "цвет исправлен; черновик VLM, проверено человеком"
          and by["add_001"]["note"] == "добавлено вручную", by)
    check("исправленные значения, пустой t_end = t_start", by["ev_002"]["clothing_color"] == "blue"
          and by["ev_002"]["t_end"] == 40 and by["ev_001"]["object_desc"] is None, by["ev_002"])

    raw = sqlite3.connect(":memory:")
    c = Shim(raw)
    init_db.apply_all(c)
    rep = stage4_loader.load_gold_events(out, c)
    n = raw.execute("SELECT COUNT(*) FROM labels_gold_events WHERE video_id = 'clip1' AND dataset = 'kbtu'").fetchone()[0]
    check("итог читается load_gold_events", rep["ok"] and rep["rows"] == 3 and n == 3, rep)

    print("== CSV из Numbers или Excel ==")
    write(src, [row("ev_001", "ok", t_start="10,5", t_end="12,5")], delimiter=";")
    code, text = run(src, out, video="clip1.mp4")
    check("разделитель ; и десятичная запятая", code == 0
          and json.loads(out.read_text(encoding="utf-8"))["events"][0]["t_start"] == 10.5, text)

    print("== время mm:ss / m:ss, разделитель ; автоматически ==")
    write(src, [row("ev_001", "ok", t_start="0:40", t_end="0:42")], delimiter=";")
    code, text = run(src, out, video="clip1.mp4")
    doc = json.loads(out.read_text(encoding="utf-8")) if code == 0 else None
    check("m:ss -> секунды, разделитель ; найден сам", code == 0 and doc["events"][0]["t_start"] == 40.0
          and doc["events"][0]["t_end"] == 42.0, text)

    write(src, [row("ev_001", "ok", t_start="01:05", t_end="01:07,5")], delimiter=";")
    code, text = run(src, out, video="clip1.mp4")
    doc = json.loads(out.read_text(encoding="utf-8")) if code == 0 else None
    check("mm:ss с десятичной запятой в секундах", code == 0 and doc["events"][0]["t_start"] == 65.0
          and doc["events"][0]["t_end"] == 67.5, text)

    write(src, [row("ev_001", "ok", t_start="1:02:03", t_end="1:02:05")], delimiter=";")
    code, text = run(src, out, video="clip1.mp4")
    doc = json.loads(out.read_text(encoding="utf-8")) if code == 0 else None
    check("h:mm:ss тоже разбирается", code == 0 and doc["events"][0]["t_start"] == 3723.0, text)

    write(src, [row("ev_001", "ok", t_start="10.0", t_end="12.0")], delimiter=",")
    code, text = run(src, out, video="clip1.mp4")
    doc = json.loads(out.read_text(encoding="utf-8")) if code == 0 else None
    check("старый секундный формат по-прежнему работает", code == 0 and doc["events"][0]["t_start"] == 10.0, text)

    write(src, [row("ev_001", "ok", t_start="1:aa", t_end="5")], delimiter=";")
    code, text = run(src, out, video="clip1.mp4")
    out.unlink()  # прошлый успешный вызов этого блока оставил файл
    check("битое mm:ss -> ошибка t_start, файл не пишется", code == 1 and "t_start" in text, text)

    print("== ошибки: файл не пишется ==")
    write(src, [row("ev_001", "ok", clothing_color="crimson"), row("ev_002", "ok", clothing_type="blazer"),
                row("ev_003", "ok", t_start="-1"), row("ev_004", "ok", t_end="1"), row("ev_005", "ok"),
                row("ev_005", "fix"), row("ev_006", "ок")])
    code, text = run(src, out)
    check("код 1, файла нет", code == 1 and not out.exists(), text)
    for part in ("'crimson' не из словаря", "'blazer' не из словаря", "t_start", "t_end", "повтор event_id ev_005",
                 "латиницей"):
        check(f"в списке ошибок есть: {part}", part in text, text)
    write(src, [row("ev_001", "del")])
    code, text = run(src, out)
    check("нет отобранных строк -> ошибка", code == 1 and not out.exists(), text)
    write(src, [row("ev_001", "ok")])
    code, text = run(src, out, video="other")
    check("чужой video-id -> ошибка со списком клипов", code == 1 and "clip1" in text and not out.exists(), text)
    check("ошибки загрузчика доходят", conv.check_with_loader({"video_id": "v", "events": []}) != [])

    print("== предупреждение об именах ==")
    write(src, [row("ev_001", "ok", actor_desc="Person near Aliya in a T-shirt")])
    code, text = run(src, out)
    check("имя даёт предупреждение, файл пишется", code == 0 and out.exists() and "Aliya" in text
          and "T-shirt)" not in text and "(Person" not in text, text)

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"ИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
