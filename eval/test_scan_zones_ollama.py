"""Тесты vlm/scan_zones_ollama.py на синтетическом видео (ffmpeg lavfi) и поддельном сервере вместо
Ollama. Настоящая модель не вызывается. Запуск из корня проекта: python -m eval.test_scan_zones_ollama"""
import contextlib
import io
import json
import subprocess
import sys

from eval.test_scan_video import FakeOllama
from vlm import scan_zones_ollama as sz

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def answer(event="pick_up", obj="phone", note=""):
    return json.dumps({"event": event, "object": obj, "note": note})


def yesno(answer_, note=""):
    return json.dumps({"answer": answer_, "note": note})


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = sz.main(argv)
    return code, out.getvalue() + err.getvalue()


def test_dwell_windows():
    print("== нарезка окон внутри dwell_in_zone ==")
    events = [
        {"event_type": "dwell_in_zone", "track_id": 1, "zone_id": "table_1", "t_start": 10.0, "t_end": 14.0},
        {"event_type": "dwell_in_zone", "track_id": 2, "zone_id": "table_2", "t_start": 0.0, "t_end": 12.0},
        {"event_type": "approach_zone", "track_id": 1, "zone_id": "table_1", "t_start": 9.0, "t_end": 9.5},
    ]
    windows = sz.dwell_windows(events, window=6.0, step=3.0)
    check("approach_zone/leave_zone игнорируются", all(w["zone_id"] in ("table_1", "table_2") for w in windows))
    short = [w for w in windows if w["zone_id"] == "table_1"]
    check("интервал короче окна -> 1 окно, усечённое по концу интервала",
          len(short) == 1 and short[0]["win_start"] == 10.0 and short[0]["win_end"] == 14.0, short)
    long_ = [w for w in windows if w["zone_id"] == "table_2"]
    check("12с при окне 6с/шаге 3с -> 3 окна (0-6, 3-9, 6-12)",
          len(long_) == 3 and [round(w["win_start"], 1) for w in long_] == [0.0, 3.0, 6.0], long_)
    check("последнее окно не вылезает за t_end", long_[-1]["win_end"] == 12.0, long_[-1])


def test_merge_windows():
    print("== склейка соседних положительных окон ==")
    results = [
        {"zone_id": "table_1", "track_id": 1, "win_start": 0.0, "win_end": 6.0, "contact": "yes", "event": "pick_up",
         "note": ""},
        {"zone_id": "table_1", "track_id": 1, "win_start": 3.0, "win_end": 9.0, "contact": "yes", "event": "unclear",
         "note": "m2"},
        {"zone_id": "table_1", "track_id": 1, "win_start": 30.0, "win_end": 36.0, "contact": "no", "event": None,
         "note": ""},
        {"zone_id": "table_2", "track_id": 2, "win_start": 5.0, "win_end": 11.0, "contact": "yes",
         "event": "put_down", "note": ""},
    ]
    events = sz.merge_windows(results)
    check("окна без контакта не попадают в события", len(events) == 2, events)
    by_zone = {e["zone_id"]: e for e in events}
    t1 = by_zone["table_1"]
    check("перекрывающиеся окна table_1 склеены в [0,9]", t1["t_start"] == 0.0 and t1["t_end"] == 9.0, t1)
    check("тип -- первый определённый (pick_up) среди склеенных",
          t1["vlm_event_type"] == "pick_up" and t1["vlm_status"] == "confirmed", t1)
    t2 = by_zone["table_2"]
    check("table_2 не склеена с table_1 (разная зона)",
          t2["t_start"] == 5.0 and t2["vlm_event_type"] == "put_down", t2)


def test_guards(tmp):
    print("== защита: адрес, ffmpeg, файлы ==")
    events_path = tmp / "events.json"
    events_path.write_text(json.dumps({"video_id": "scene_a", "events": []}), encoding="utf-8")
    video_path = tmp / "v.mp4"
    code, out = run(["--events", str(events_path), "--video", str(video_path), "--out", str(tmp / "o.json"),
                      "--api-url", "http://example.com:11434/api/chat"])
    check("чужой адрес отклонён", code == 2, out)
    code, out = run(["--events", "nope.json", "--video", str(video_path), "--out", str(tmp / "o.json")])
    check("нет events -> ошибка до сети", code == 2, out)


def test_run(tmp):
    print("== прогон на синтетическом видео ==")
    video_path = tmp / "scene.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=size=640x480:rate=10:duration=20", "-pix_fmt", "yuv420p", "-y",
                    str(video_path)], check=True)
    events_path = tmp / "events.json"
    events_path.write_text(json.dumps({"video_id": "scene_a", "events": [
        {"event_type": "dwell_in_zone", "track_id": 1, "zone_id": "table_1", "t_start": 0.0, "t_end": 9.0},
    ]}), encoding="utf-8")
    out_path = tmp / "out" / "scan.json"
    argv = ["--events", str(events_path), "--video", str(video_path), "--out", str(out_path),
            "--model", "fake-model", "--frames", "4", "--max-width", "160", "--window", "6", "--step", "3"]

    with FakeOllama(lambda p: answer(), capabilities=("completion",)) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("модель без vision: остановка до запросов", code == 2 and "vision" in out and not srv.requests, out)

    # 9с/окно 6/шаг 3 -> 2 окна: [0,6] контакт=да->pick_up (2 запроса), [3,9] контакт=нет (1 запрос)
    replies = [yesno("yes"), answer("pick_up", "phone"), yesno("no")]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("код 0, 3 запроса всего (2 окна: 2+1)", code == 0 and len(srv.requests) == 3, out)

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    check("video_id сохранён", doc["video_id"] == "scene_a", doc)
    check("одно склеенное событие pick_up/confirmed",
          len(doc["events"]) == 1 and doc["events"][0]["vlm_event_type"] == "pick_up"
          and doc["events"][0]["vlm_status"] == "confirmed" and doc["events"][0]["zone_id"] == "table_1",
          doc["events"])
    raw_path = out_path.with_suffix(out_path.suffix + ".raw.jsonl")
    check("лог записан рядом с --out", raw_path.is_file())

    print("== возобновление ==")
    with FakeOllama(lambda p: yesno("no")) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("повторный запуск: всё уже готово, новых запросов нет", code == 0 and not srv.requests, out)

    print("== --limit ==")
    out_path2 = tmp / "out2" / "scan.json"
    argv2 = ["--events", str(events_path), "--video", str(video_path), "--out", str(out_path2),
             "--model", "fake-model", "--frames", "4", "--max-width", "160", "--window", "6", "--step", "3",
             "--limit", "1"]
    with FakeOllama(lambda p: yesno("no")) as srv:
        code, out = run(argv2 + ["--api-url", srv.url])
        check("--limit 1: только первое окно, 1 запрос", code == 0 and len(srv.requests) == 1, out)


def main():
    import tempfile
    from pathlib import Path
    print("== разбор и склейка (без ffmpeg/сети) ==")
    test_dwell_windows()
    test_merge_windows()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_guards(tmp)
        test_run(tmp)
    print(f"\nИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
