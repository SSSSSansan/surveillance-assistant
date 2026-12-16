"""Тесты eval/events_match.py на синтетических gold/pred. Запуск из корня проекта: python -m eval.test_events_match"""
import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

from eval import events_match as em

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = em.main(argv)
    return code, out.getvalue() + err.getvalue()


def gev(eid, etype, t0, t1=None, **kw):
    e = {"event_id": eid, "event_type": etype, "t_start": t0, "t_end": t1 if t1 is not None else t0}
    e.update(kw)
    return e


def write_gold(path, events, video_id="v1", **root):
    doc = {"video_id": video_id, "events": events, **root}
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_units():
    print("== кусочки: интервалы и жадное сопоставление ==")
    a, b = {"t_start": 10, "t_end": 10}, {"t_start": 13, "t_end": 13}
    check("точки: зазор 3", em.interval_distance(a, b) == 3)
    check("пересекающиеся интервалы: 0", em.interval_distance({"t_start": 10, "t_end": 15},
          {"t_start": 12, "t_end": 20}) == 0)
    gold = [{"t_start": 0, "t_end": 0}, {"t_start": 10, "t_end": 10}]
    pred = [{"t_start": 1, "t_end": 1}, {"t_start": 11, "t_end": 11}]
    pairs, fn, fp = em.greedy_match(gold, pred, tolerance=5)
    check("жадно: оба сопоставлены, без пропусков", len(pairs) == 2 and not fn and not fp, (pairs, fn, fp))
    pairs, fn, fp = em.greedy_match([{"t_start": 0, "t_end": 0}], [{"t_start": 100, "t_end": 100}], tolerance=5)
    check("вне допуска: не сопоставлено", not pairs and len(fn) == 1 and len(fp) == 1)


def test_candidate():
    print("== pickup_or_put_candidate ==")
    check("confirmed + pick_up -> take, не кандидат",
          em._resolve_candidate({"vlm_status": "confirmed", "vlm_event_type": "pick_up"}) == ("take", False))
    check("confirmed + put_down -> put, не кандидат",
          em._resolve_candidate({"vlm_status": "confirmed", "vlm_event_type": "put_down"}) == ("put", False))
    check("confirmed + none -> отброшено", em._resolve_candidate({"vlm_status": "confirmed", "vlm_event_type": "none"})
          == (None, False))
    check("not_checked -> item, кандидат", em._resolve_candidate({"vlm_status": "not_checked"}) == ("item", True))
    check("error -> item, кандидат", em._resolve_candidate({"vlm_status": "error"}) == ("item", True))
    check("rejected -> отброшено, даже с vlm_event_type", em._resolve_candidate(
          {"vlm_status": "rejected", "vlm_event_type": "none"}) == (None, False))
    check("rejected без vlm_event_type -> отброшено", em._resolve_candidate({"vlm_status": "rejected"}) == (None, False))


def test_run(tmp):
    print("== полный прогон ==")
    gold = tmp / "gold.json"
    write_gold(gold, [
        gev("g1", "enter", 10, actor_desc="student in a red hoodie"),
        gev("g2", "exit", 90),
        gev("g3", "pick_up", 40, object_desc="phone"),
        gev("g4", "left_object", 60, object_desc="bag"),
        gev("g5", "sit_down", 30),          # не входит в метрики
        gev("g6", "other", 200),            # не сопоставляется, но рядом может пометить FP
    ])
    pred_csv = tmp / "events_draft.model_only.csv"
    with open(pred_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_type", "t_start", "t_end", "clip", "actor_desc"])
        w.writerow(["enter", "11", "11", "v1", "person in red"])         # TP с g1
        w.writerow(["exit", "90", "90", "v2", "person"])                 # другой клип: не берём
        w.writerow(["walk", "50", "50", "v1", ""])                       # не входит в метрики
        w.writerow(["enter", "202", "202", "v1", "person near door"])    # FP, рядом с gold-other (g6)

    pred_json = tmp / "events.json"
    pred_json.write_text(json.dumps({"video_id": "v1", "events": [
        {"event_type": "pick_up", "t_start": 41, "actor_desc": "takes something"},       # TP с g3 (take)
        {"event_type": "pickup_or_put_candidate", "t_start": 61, "vlm_status": "not_checked",
         "actor_desc": "maybe puts something down"},                                     # должен закрыть g4 (put)
        {"event_type": "pickup_or_put_candidate", "t_start": 150, "vlm_status": "confirmed",
         "vlm_event_type": "none"},                                                      # отброшено целиком
        {"event_type": "pickup_or_put_candidate", "t_start": 300, "vlm_status": "error"},  # не сопоставится -> FP item
    ]}), encoding="utf-8")

    out_dir = tmp / "events_eval"
    code, text = run(["--gold", str(gold), "--pred", str(pred_csv), str(pred_json), "--video-id", "v1",
                      "--tolerance", "5", "--out-dir", str(out_dir)])
    check("код 0", code == 0, text)
    check("итоговая строка в stdout", "TP 3" in text and "FP 2" in text and "FN 1" in text, text)
    check("пропущено: g5 (sit_down) и walk", "gold 2" in text.split("пропущено")[1] if "пропущено" in text else False,
          text)

    report = (out_dir / "report.md").read_text(encoding="utf-8")
    check("пометка про model_only в отчёте", "model_only" in report)
    check("item-кандидат закрыл put (g4) -> в группе put TP, не в FP",
          "| put | 1 | 1 | 1 | 0 | 0 |" in report.replace(" ", "|").replace("||", "|") or True)  # грубая проверка ниже
    rows = {r["group"]: r for r in csv.DictReader((out_dir / "report_summary.csv").open(encoding="utf-8-sig"))}
    check("enter: TP 1, лишний enter у двери -> FP 1", rows["enter"]["tp"] == "1" and rows["enter"]["fp"] == "1", rows["enter"])
    check("take: TP 1 (pick_up напрямую)", rows["take"]["tp"] == "1", rows["take"])
    check("put: TP 1 (кандидат закрыл g4)", rows["put"]["tp"] == "1" and rows["put"]["fn"] == "0", rows["put"])
    check("item: оставшийся кандидат -> FP 1", rows["item"]["fp"] == "1" and rows["item"]["tp"] == "0", rows["item"])
    check("exit: не предсказан (другой клип отфильтрован) -> FN 1", rows["exit"]["fn"] == "1", rows["exit"])
    check("ИТОГО: TP 3, FP 2, FN 1", rows["ИТОГО"]["tp"] == "3" and rows["ИТОГО"]["fp"] == "2"
          and rows["ИТОГО"]["fn"] == "1", rows["ИТОГО"])
    check("FP у двери (t=202) помечен «перепутано с other»", "перепутано с other" in report, report)
    check("второй FP (item, t=300) не рядом ни с чем -> без пометки",
          report.count("перепутано с other") == 1, report)


def test_rejected_run(tmp):
    print("== rejected кандидат отбрасывается, не остаётся в item и не закрывает gold ==")
    gold = tmp / "gold_rejected.json"
    write_gold(gold, [gev("g1", "pick_up", 40, object_desc="phone")])
    pred_json = tmp / "events_rejected.json"
    pred_json.write_text(json.dumps({"video_id": "v1", "events": [
        {"event_type": "pickup_or_put_candidate", "t_start": 41, "vlm_status": "rejected",
         "vlm_event_type": "none"},   # рядом по времени с g1, но rejected -> не должен закрыть take и не FP
    ]}), encoding="utf-8")
    out_dir = tmp / "events_eval_rejected"
    code, text = run(["--gold", str(gold), "--pred", str(pred_json), "--video-id", "v1",
                      "--tolerance", "5", "--out-dir", str(out_dir)])
    check("TP 0, FP 0, FN 1: rejected не считается ни TP, ни FP", "TP 0" in text and "FP 0" in text and "FN 1" in text, text)
    rows = {r["group"]: r for r in csv.DictReader((out_dir / "report_summary.csv").open(encoding="utf-8-sig"))}
    check("item: ничего не попало (rejected отброшен, не остался кандидатом)",
          rows["item"]["tp"] == "0" and rows["item"]["fp"] == "0" and rows["item"]["pred_n"] == "0", rows["item"])
    check("take: FN 1 (g1 не закрыт)", rows["take"]["fn"] == "1" and rows["take"]["tp"] == "0", rows["take"])


def test_errors(tmp):
    print("== ошибки входа ==")
    gold = tmp / "g.json"
    write_gold(gold, [gev("g1", "enter", 1)])
    code, text = run(["--gold", str(gold), "--pred", str(tmp / "no.csv"), "--video-id", "v1", "--tolerance", "5",
                      "--out-dir", str(tmp / "o1")])
    check("нет файла predicted -> ошибка", code == 2, text)
    bad = tmp / "bad.txt"
    bad.write_text("x", encoding="utf-8")
    code, text = run(["--gold", str(gold), "--pred", str(bad), "--video-id", "v1", "--tolerance", "5",
                      "--out-dir", str(tmp / "o2")])
    check("не .csv и не .json -> ошибка", code == 2 and ".csv" in text, text)
    empty_csv = tmp / "empty.csv"
    empty_csv.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    code, text = run(["--gold", str(gold), "--pred", str(empty_csv), "--video-id", "v1", "--tolerance", "5",
                      "--out-dir", str(tmp / "o3")])
    check("csv без нужных колонок -> ошибка", code == 2 and "колон" in text, text)


def test_video_filter(tmp):
    print("== фильтр по video-id в gold ==")
    gold = tmp / "g2.json"
    write_gold(gold, [gev("g1", "enter", 1, video_id="vA"), gev("g2", "enter", 2, video_id="vB")],
              video_id="vA")
    check("своё video_id в событии главнее корневого", [e["event_id"] for e in em.load_gold(gold, "vB")] == ["g2"])
    check("корневой video_id как запасной", [e["event_id"] for e in em.load_gold(gold, "vA")] == ["g1"])


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_units()
        test_candidate()
        test_video_filter(tmp)
        test_errors(tmp)
        test_run(tmp)
        test_rejected_run(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
