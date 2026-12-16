"""Тесты vlm/confirm_events_ollama.py на синтетическом видео (ffmpeg lavfi) и поддельном сервере вместо Ollama.
Настоящая модель не вызывается. Запуск из корня проекта: python -m eval.test_confirm_events_ollama"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from eval.test_scan_video import FakeOllama
from vlm import confirm_events_ollama as co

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
        code = co.main(argv)
    return code, out.getvalue() + err.getvalue()


def test_parse():
    print("== разбор ответа ==")
    ev, obj, note, err = co.parse_answer("мусор вокруг " + answer("put_down", "bag") + " конец")
    check("текст вокруг JSON не мешает", err is None and ev == "put_down" and obj == "bag", (ev, obj, note, err))
    check("мусор без JSON -> ошибка", co.parse_answer("sorry, I cannot")[3] is not None)
    ev, _, note, err = co.parse_answer(answer("dancing"))
    check("неизвестное значение -> unclear + заметка", err is None and ev == "unclear" and "dancing" in note, note)
    th = co.parse_answer("<think>whatever</think>" + answer("none"))
    check("размышление вырезается до разбора", th[0] == "none" and th[3] is None, th)
    check("незакрытое размышление не разбирается", co.parse_answer("<think>" + answer("none"))[3] is not None)


def test_parse_yesno():
    print("== разбор да/нет-ответа ==")
    a, note, err = co.parse_yesno("мусор " + yesno("yes", "clear view") + " конец")
    check("текст вокруг JSON не мешает", err is None and a == "yes" and note == "clear view", (a, note, err))
    check("мусор без JSON -> ошибка", co.parse_yesno("sorry, I cannot")[2] is not None)
    a, note, err = co.parse_yesno(yesno("maybe"))
    check("неизвестное значение -> unclear + заметка", err is None and a == "unclear" and "maybe" in note, note)
    th = co.parse_yesno("<think>reasoning</think>" + yesno("no"))
    check("размышление вырезается до разбора", th[0] == "no" and th[2] is None, th)


def test_zone_bbox():
    print("== bbox зоны ==")
    zones = {"width": 1000, "height": 800, "zones": [{"zone_id": "table_1", "polygon":
             [[100, 100], [300, 100], [300, 300], [100, 300]]}]}
    box = co.zone_bbox(zones, "table_1", pad_frac=0.1)
    check("bbox с отступом 10% от стороны 200 -> x0=80,y0=80,w=240,h=240", box == (80.0, 80.0, 240.0, 240.0), box)
    check("регистр zone_id не важен", co.zone_bbox(zones, "TABLE_1") is not None)
    check("нет такой зоны -> None", co.zone_bbox(zones, "chair_9") is None)
    check("zone_id пустой -> None", co.zone_bbox(zones, None) is None)
    check("zones_data пустой -> None", co.zone_bbox(None, "table_1") is None)
    clipped = co.zone_bbox({"width": 150, "height": 150, "zones": zones["zones"]}, "table_1", pad_frac=0.5)
    check("bbox обрезан по размеру кадра", clipped[0] + clipped[2] <= 150 and clipped[1] + clipped[3] <= 150, clipped)


def test_guards(tmp):
    print("== защита: адрес, ffmpeg ==")
    for url in ("http://example.com:11434/api/chat", "https://localhost/api/chat",
                "http://localhost:11434/v1/chat/completions"):
        code, out = run(["--events", "x.json", "--clips-dir", str(tmp), "--out", str(tmp / "o.json"),
                         "--api-url", url])
        check(f"адрес отклонён: {url}", code == 2, out)
    events_path = tmp / "stub_events.json"
    events_path.write_text(json.dumps({"events": []}), encoding="utf-8")
    which = co.shutil.which
    co.shutil.which = lambda name: None
    try:
        code, out = run(["--events", str(events_path), "--clips-dir", str(tmp), "--out", str(tmp / "o.json")])
    finally:
        co.shutil.which = which
    check("без ffmpeg понятная ошибка", code == 2 and "brew install ffmpeg" in out, out)


def test_run(tmp):
    print("== прогон на синтетическом видео ==")
    clips_dir = tmp / "clips"
    clips_dir.mkdir()
    for name in ("cv_0001.mp4", "cv_0002.mp4"):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc=size=640x480:rate=10:duration=3", "-pix_fmt", "yuv420p", "-y",
                        str(clips_dir / name)], check=True)

    events_path = tmp / "events.json"
    events = {
        "video_id": "scene_a", "camera_id": "D01", "source": "cv", "fps": 10,
        "events": [
            {"event_id": "cv_0000", "event_type": "pick_up", "needs_vlm": False,
             "clip_path": None, "vlm_status": "not_checked", "vlm_event_type": None,
             "vlm_description": None, "prompt_variant": None},
            {"event_id": "cv_0001", "event_type": "pick_up", "needs_vlm": True,
             "clip_path": "kbtu_local\\clips\\cv_0001.mp4", "vlm_status": "not_checked",
             "vlm_event_type": None, "vlm_description": None, "prompt_variant": None},
            {"event_id": "cv_0002", "event_type": "put_down", "needs_vlm": True,
             "clip_path": "kbtu_local\\clips\\cv_0002.mp4", "vlm_status": "not_checked",
             "vlm_event_type": None, "vlm_description": None, "prompt_variant": None},
        ],
    }
    events_path.write_text(json.dumps(events), encoding="utf-8")

    out_path = tmp / "out" / "events_vlm.json"
    argv = ["--events", str(events_path), "--clips-dir", str(clips_dir), "--out", str(out_path),
            "--model", "fake-model", "--frames", "4", "--max-width", "160"]

    with FakeOllama(lambda p: answer(), capabilities=("completion",)) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("модель без vision: остановка до запросов", code == 2 and "vision" in out and not srv.requests, out)

    replies = [answer("pick_up", "phone"), answer("none")]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("код 0, по одному запросу на событие needs_vlm", code == 0 and len(srv.requests) == 2, out)
        p = srv.requests[0]
        check("запрос: картинки, think/stream выключены, num_ctx задан",
              len(p["messages"][0]["images"]) == 4 and p["think"] is False and p["stream"] is False
              and p["options"]["num_ctx"] == co.NUM_CTX, p)

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    by = {e["event_id"]: e for e in doc["events"]}
    check("needs_vlm=false не тронуто", by["cv_0000"]["vlm_status"] == "not_checked"
          and by["cv_0000"]["vlm_event_type"] is None, by["cv_0000"])
    check("pick_up -> confirmed", by["cv_0001"]["vlm_status"] == "confirmed"
          and by["cv_0001"]["vlm_event_type"] == "pick_up"
          and by["cv_0001"]["prompt_variant"] == "local-qwen3.5-9b", by["cv_0001"])
    check("none -> rejected", by["cv_0002"]["vlm_status"] == "rejected"
          and by["cv_0002"]["vlm_event_type"] == "none", by["cv_0002"])

    raw_path = out_path.with_suffix(out_path.suffix + ".raw.jsonl")
    check("лог записан рядом с --out", raw_path.is_file())

    print("== --limit и возобновление ==")
    with FakeOllama(lambda p: answer("unclear")) as srv:
        code, out = run(argv + ["--api-url", srv.url, "--limit", "1"])
        check("--limit 1: только первое событие запрошено заново (одно уже готово)",
              code == 0 and len(srv.requests) == 0, out)
    print("== ошибка клипа ==")
    missing_events = tmp / "events_missing.json"
    missing_events.write_text(json.dumps({
        "video_id": "scene_a", "events": [
            {"event_id": "cv_9999", "event_type": "pick_up", "needs_vlm": True,
             "clip_path": "cv_9999.mp4", "vlm_status": "not_checked", "vlm_event_type": None,
             "vlm_description": None, "prompt_variant": None}]}), encoding="utf-8")
    with FakeOllama(lambda p: answer()) as srv:
        code, out = run(["--events", str(missing_events), "--clips-dir", str(clips_dir),
                         "--out", str(tmp / "out2.json"), "--model", "fake-model", "--api-url", srv.url])
        check("отсутствующий клип -> ошибка, код 1", code == 1 and "MISSING" in out, out)
    doc2 = json.loads((tmp / "out2.json").read_text(encoding="utf-8"))
    check("отсутствующий клип записан как not_checked/unclear",
          doc2["events"][0]["vlm_status"] == "not_checked" and doc2["events"][0]["vlm_event_type"] == "unclear",
          doc2["events"][0])


def test_two_step_mode(tmp):
    print("== --mode two_step ==")
    clips_dir = tmp / "clips_ts"
    clips_dir.mkdir()
    for name in ("cv_0001.mp4", "cv_0002.mp4"):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc=size=640x480:rate=10:duration=3", "-pix_fmt", "yuv420p", "-y",
                        str(clips_dir / name)], check=True)
    events_path = tmp / "events_ts.json"
    events_path.write_text(json.dumps({"video_id": "scene_a", "events": [
        {"event_id": "cv_0001", "event_type": "pickup_or_put_candidate", "needs_vlm": True,
         "clip_path": "cv_0001.mp4", "vlm_status": "not_checked", "vlm_event_type": None,
         "vlm_description": None, "prompt_variant": None},
        {"event_id": "cv_0002", "event_type": "pickup_or_put_candidate", "needs_vlm": True,
         "clip_path": "cv_0002.mp4", "vlm_status": "not_checked", "vlm_event_type": None,
         "vlm_description": None, "prompt_variant": None},
    ]}), encoding="utf-8")
    out_path = tmp / "out_ts" / "events_vlm.json"
    argv = ["--events", str(events_path), "--clips-dir", str(clips_dir), "--out", str(out_path),
            "--model", "fake-model", "--frames", "4", "--max-width", "160", "--mode", "two_step"]

    # cv_0001: контакта нет -> один запрос, event=none (второй шаг не нужен)
    # cv_0002: контакт есть -> второй запрос про тип -> put_down
    replies = [yesno("no"), yesno("yes"), answer("put_down", "bag")]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("код 0, всего 3 запроса (1 + 2)", code == 0 and len(srv.requests) == 3, out)

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    by = {e["event_id"]: e for e in doc["events"]}
    check("нет контакта -> none/rejected, без второго запроса",
          by["cv_0001"]["vlm_event_type"] == "none" and by["cv_0001"]["vlm_status"] == "rejected", by["cv_0001"])
    check("есть контакт -> тип со второго запроса -> put_down/confirmed",
          by["cv_0002"]["vlm_event_type"] == "put_down" and by["cv_0002"]["vlm_status"] == "confirmed", by["cv_0002"])

    out_path2 = tmp / "out_ts2" / "events_vlm.json"
    events_path2 = tmp / "events_ts2.json"
    events_path2.write_text(json.dumps({"video_id": "scene_a", "events": [
        {"event_id": "cv_0003", "event_type": "pickup_or_put_candidate", "needs_vlm": True,
         "clip_path": "cv_0001.mp4", "vlm_status": "not_checked", "vlm_event_type": None,
         "vlm_description": None, "prompt_variant": None}]}), encoding="utf-8")
    with FakeOllama(lambda p: yesno("unclear")) as srv:
        code, out = run(["--events", str(events_path2), "--clips-dir", str(clips_dir), "--out", str(out_path2),
                         "--model", "fake-model", "--frames", "4", "--max-width", "160", "--mode", "two_step",
                         "--api-url", srv.url])
        check("контакт неясен -> unclear, один запрос", code == 0 and len(srv.requests) == 1, out)
    doc2 = json.loads(out_path2.read_text(encoding="utf-8"))
    check("unclear/not_checked записан", doc2["events"][0]["vlm_event_type"] == "unclear"
          and doc2["events"][0]["vlm_status"] == "not_checked", doc2["events"][0])


def test_before_after_mode(tmp):
    print("== --mode before_after ==")
    clips_dir = tmp / "clips_ba"
    clips_dir.mkdir()
    clip = clips_dir / "cv_0001.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=size=640x480:rate=10:duration=6", "-pix_fmt", "yuv420p", "-y", str(clip)],
                   check=True)
    zones_path = tmp / "zones.json"
    zones_path.write_text(json.dumps({"width": 640, "height": 480, "zones": [
        {"zone_id": "table_1", "polygon": [[100, 100], [300, 100], [300, 300], [100, 300]]}]}), encoding="utf-8")

    events_path = tmp / "events_ba.json"
    events_path.write_text(json.dumps({"video_id": "scene_a", "events": [
        {"event_id": "cv_0001", "event_type": "pickup_or_put_candidate", "needs_vlm": True,
         "clip_path": "cv_0001.mp4", "zone_id": "table_1", "vlm_status": "not_checked", "vlm_event_type": None,
         "vlm_description": None, "prompt_variant": None}]}), encoding="utf-8")

    def argv_for(out_path, with_zones=True):
        a = ["--events", str(events_path), "--clips-dir", str(clips_dir), "--out", str(out_path),
             "--model", "fake-model", "--frames", "4", "--max-width", "160", "--mode", "before_after"]
        return a + (["--zones", str(zones_path)] if with_zones else [])

    out_path = tmp / "out_ba" / "events_vlm.json"
    replies = [yesno("yes", "object visible"), yesno("no")]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code, out = run(argv_for(out_path) + ["--api-url", srv.url])
        check("код 0, 2 запроса (до и после)", code == 0 and len(srv.requests) == 2, out)
        p0 = srv.requests[0]
        check("обрезка по зоне в формулировке вопроса", "table_1" in p0["messages"][0]["content"], p0)
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    check("было=да, стало=нет -> pick_up/confirmed", doc["events"][0]["vlm_event_type"] == "pick_up"
          and doc["events"][0]["vlm_status"] == "confirmed", doc["events"][0])

    out_path2 = tmp / "out_ba2" / "events_vlm.json"
    replies2 = [yesno("no"), yesno("yes")]
    with FakeOllama(lambda p: replies2.pop(0)) as srv:
        code, out = run(argv_for(out_path2) + ["--api-url", srv.url])
        check("было=нет, стало=да -> put_down", code == 0, out)
    doc2 = json.loads(out_path2.read_text(encoding="utf-8"))
    check("put_down/confirmed", doc2["events"][0]["vlm_event_type"] == "put_down"
          and doc2["events"][0]["vlm_status"] == "confirmed", doc2["events"][0])

    out_path3 = tmp / "out_ba3" / "events_vlm.json"
    replies3 = [yesno("yes"), yesno("yes")]
    with FakeOllama(lambda p: replies3.pop(0)) as srv:
        run(argv_for(out_path3) + ["--api-url", srv.url])
    doc3 = json.loads(out_path3.read_text(encoding="utf-8"))
    check("одинаковый ответ до/после -> none/rejected", doc3["events"][0]["vlm_event_type"] == "none"
          and doc3["events"][0]["vlm_status"] == "rejected", doc3["events"][0])

    print("== before_after без --zones: полный кадр, без ошибки ==")
    out_path4 = tmp / "out_ba4" / "events_vlm.json"
    replies4 = [yesno("yes"), yesno("no")]
    with FakeOllama(lambda p: replies4.pop(0)) as srv:
        code, out = run(argv_for(out_path4, with_zones=False) + ["--api-url", srv.url])
        check("без --zones тоже работает (весь кадр)", code == 0 and len(srv.requests) == 2, out)


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_parse()
        test_parse_yesno()
        test_zone_bbox()
        test_guards(tmp)
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            test_run(tmp)
            test_two_step_mode(tmp)
            test_before_after_mode(tmp)
        else:
            print("ПРОПУСК прогона на видео: нет ffmpeg (brew install ffmpeg)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
