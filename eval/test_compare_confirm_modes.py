"""Тесты eval/compare_confirm_modes.py: чистая логика (confusion, synthetic events) + сквозной прогон
--mode direct на поддельном Ollama (без подпроцесса — через импорт vlm.confirm_events_ollama.main()).
Запуск из корня проекта: python -m eval.test_compare_confirm_modes"""
import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from eval import compare_confirm_modes as ccm
from eval.test_scan_video import FakeOllama

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def test_read_labels(tmp):
    print("== read_labels ==")
    clips_dir = tmp / "clips1"
    clips_dir.mkdir()
    with open(clips_dir / "labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "event_type", "clip", "zone_id"])
        w.writerow(["e1", "pick_up", "e1.mp4", "table_1"])
        w.writerow(["e2", "put_down", "e2.mp4", ""])
        w.writerow(["e3", "other", "e3.mp4", ""])  # не pick/put -> пропущено
    rows = ccm.read_labels(clips_dir)
    check("только pick_up/put_down, other пропущен", [r["event_id"] for r in rows] == ["e1", "e2"], rows)
    check("zone_id пустая строка -> None", rows[1]["zone_id"] is None, rows[1])
    check("zone_id непустая сохраняется", rows[0]["zone_id"] == "table_1", rows[0])

    empty_dir = tmp / "clips_empty"
    empty_dir.mkdir()
    (empty_dir / "labels.csv").write_text("event_id,event_type,clip,zone_id\ne1,other,e1.mp4,\n", encoding="utf-8")
    try:
        ccm.read_labels(empty_dir)
        check("нет pick/put -> CompareError", False)
    except ccm.CompareError:
        check("нет pick/put -> CompareError", True)
    try:
        ccm.read_labels(tmp / "no_such_dir")
        check("нет labels.csv -> CompareError", False)
    except ccm.CompareError:
        check("нет labels.csv -> CompareError", True)


def test_build_synthetic_events():
    print("== build_synthetic_events ==")
    rows = [{"event_id": "e1", "event_type": "pick_up", "clip": "e1.mp4", "zone_id": "table_1"},
            {"event_id": "e2", "event_type": "put_down", "clip": "e2.mp4", "zone_id": None}]
    doc = ccm.build_synthetic_events(rows, video_id="t")
    check("video_id и число событий", doc["video_id"] == "t" and len(doc["events"]) == 2, doc)
    e1 = doc["events"][0]
    check("needs_vlm=true, тип pickup_or_put_candidate, zone_id сохранён",
          e1["needs_vlm"] is True and e1["event_type"] == "pickup_or_put_candidate" and e1["zone_id"] == "table_1", e1)
    check("clip_path = имя клипа", e1["clip_path"] == "e1.mp4", e1)


def test_confusion():
    print("== confusion ==")
    rows = [{"event_id": "e1", "event_type": "pick_up"}, {"event_id": "e2", "event_type": "pick_up"},
            {"event_id": "e3", "event_type": "put_down"}, {"event_id": "e4", "event_type": "put_down"}]
    preds = {"e1": "pick_up", "e2": "none", "e3": "put_down", "e4": "pick_up"}
    c = ccm.confusion(rows, preds)
    check("accuracy 2/4", c["accuracy"] == 0.5, c)
    check("n=4, нет missing", c["n"] == 4 and c["missing"] == [], c)
    check("матрица: pick_up истина -> {pick_up:1, none:1}", c["matrix"]["pick_up"]["pick_up"] == 1
          and c["matrix"]["pick_up"]["none"] == 1, c["matrix"])
    check("матрица: put_down истина -> {put_down:1, pick_up:1}", c["matrix"]["put_down"]["put_down"] == 1
          and c["matrix"]["put_down"]["pick_up"] == 1, c["matrix"])

    preds_missing = {"e1": "pick_up"}
    c2 = ccm.confusion(rows, preds_missing)
    check("недостающие предсказания в missing, не считаются в n",
          c2["n"] == 1 and set(c2["missing"]) == {"e2", "e3", "e4"}, c2)

    c3 = ccm.confusion([], {})
    check("пустой список -> accuracy None", c3["accuracy"] is None, c3)


def run_confirm_main(argv):
    from vlm import confirm_events_ollama as co
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = co.main(argv)
    return code


def test_run_mode_direct_fake(tmp):
    print("== run_mode (прямой вызов confirm_events_ollama, direct) через поддельный Ollama ==")
    clips_dir = tmp / "clips2"
    clips_dir.mkdir()
    for name in ("e1.mp4", "e2.mp4"):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc=size=320x240:rate=5:duration=2", "-pix_fmt", "yuv420p", "-y",
                        str(clips_dir / name)], check=True)
    rows = [{"event_id": "e1", "event_type": "pick_up", "clip": "e1.mp4", "zone_id": None},
            {"event_id": "e2", "event_type": "put_down", "clip": "e2.mp4", "zone_id": None}]
    events_path = tmp / "events.json"
    events_path.write_text(json.dumps(ccm.build_synthetic_events(rows)), encoding="utf-8")
    out_path = tmp / "out" / "events_vlm_direct.json"

    def answer(event):
        return json.dumps({"event": event, "object": "", "note": ""})

    replies = [answer("pick_up"), answer("put_down")]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code = run_confirm_main(["--events", str(events_path), "--clips-dir", str(clips_dir), "--out", str(out_path),
                                 "--model", "fake-model", "--frames", "3", "--max-width", "120", "--mode", "direct",
                                 "--api-url", srv.url])
    check("confirm_events_ollama код 0", code == 0)
    preds = ccm.load_predictions(out_path)
    check("предсказания загружены верно", preds == {"e1": "pick_up", "e2": "put_down"}, preds)
    c = ccm.confusion(rows, preds)
    check("accuracy 100% на этом примере", c["accuracy"] == 1.0, c)


def test_dry_run_cli(tmp):
    print("== CLI --dry-run: команды и оценка времени, без вызовов ==")
    clips_dir = tmp / "clips3"
    clips_dir.mkdir()
    with open(clips_dir / "labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "event_type", "clip", "zone_id"])
        w.writerow(["e1", "pick_up", "e1.mp4", ""])
    out_dir = tmp / "cmp_out"
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = ccm.main(["--test-clips", str(clips_dir), "--out-dir", str(out_dir), "--dry-run"])
    text = out.getvalue() + err.getvalue()
    check("код 0, команды для всех трёх режимов напечатаны", code == 0 and text.count("confirm_events_ollama") == 3, text)
    check("оценка времени напечатана", "оценка времени" in text, text)
    check("report.md не создан (--dry-run)", not (out_dir / "report.md").exists())


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_read_labels(tmp)
        test_build_synthetic_events()
        test_confusion()
        test_dry_run_cli(tmp)
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            test_run_mode_direct_fake(tmp)
        else:
            print("ПРОПУСК прогона на видео: нет ffmpeg (brew install ffmpeg)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
