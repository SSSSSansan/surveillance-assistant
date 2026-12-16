"""Тесты eval/cascade_video_folds.py на синтетических jsonl/CSV.
Запуск из корня проекта: python -m eval.test_cascade_video_folds"""
import csv
import json
import sys
import tempfile
from pathlib import Path

from eval import cascade_video_folds as cvf

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def sig_row(video_id, sid, pidx, color, type_, conf_color, conf_type):
    return {"video_id": video_id, "snapshot_id": sid, "person_idx": pidx, "crop_id": f"{sid}_p{pidx:02d}",
            "color": color, "type": type_, "conf_color": conf_color, "conf_type": conf_type}


def vlm_row(video_id, sid, pidx, color, type_):
    return {"video_id": video_id, "snapshot_id": sid, "person_idx": pidx,
            "record": {"color": color, "type": type_}}


def gold_row(video_id, sid, pidx, color, type_, labeler):
    return {"video_id": video_id, "snapshot_id": sid, "person_idx": str(pidx), "color": color, "type": type_,
            "labeler": labeler}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_route_and_majority():
    print("== route / majority ==")
    check("низкая уверенность -> в VLM", cvf.route({"conf_color": 0.2, "conf_type": 0.9}, 0.5) is True)
    check("высокая уверенность -> классификатор", cvf.route({"conf_color": 0.9, "conf_type": 0.9}, 0.5) is False)
    check("нет conf -> в VLM (безопасный дефолт)", cvf.route({"conf_color": None, "conf_type": 0.9}, 0.5) is True)
    check("majority 2 из 3", cvf.majority(["black", "black", "white"]) == "black")
    check("majority все разные -> None (тай)", cvf.majority(["black", "white", "gray"]) is None)


def test_end_to_end():
    print("== сквозной прогон на синтетике, 2 видео ==")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        vA, vB = "videoA", "videoB"
        # videoA: 4 кропа. 2 уверенных и верных у классификатора, 2 неуверенных (в VLM), VLM тоже верен.
        sig_rows = [
            sig_row(vA, "sn_0000", 0, "black", "jacket", 0.95, 0.95),
            sig_row(vA, "sn_0001", 0, "white", "shirt", 0.95, 0.95),
            sig_row(vA, "sn_0002", 0, "red", "coat", 0.2, 0.2),
            sig_row(vA, "sn_0003", 0, "blue", "hoodie", 0.2, 0.2),
            sig_row(vB, "sn_0000", 0, "black", "jacket", 0.95, 0.95),
            sig_row(vB, "sn_0001", 0, "white", "shirt", 0.95, 0.95),
            sig_row(vB, "sn_0002", 0, "red", "coat", 0.2, 0.2),
            sig_row(vB, "sn_0003", 0, "blue", "hoodie", 0.2, 0.2),
        ]
        vlm_rows = [
            vlm_row(vA, "sn_0000", 0, "gray", "vest"),     # классификатор его не отдаёт (уверен), неважно
            vlm_row(vA, "sn_0001", 0, "gray", "vest"),
            vlm_row(vA, "sn_0002", 0, "red", "coat"),       # верно -- спасает низкую уверенность
            vlm_row(vA, "sn_0003", 0, "blue", "hoodie"),    # верно
            vlm_row(vB, "sn_0000", 0, "gray", "vest"),
            vlm_row(vB, "sn_0001", 0, "gray", "vest"),
            vlm_row(vB, "sn_0002", 0, "red", "coat"),
            vlm_row(vB, "sn_0003", 0, "blue", "hoodie"),
        ]
        gold_rows = [
            gold_row(vA, "sn_0000", 0, "black", "jacket", "a"), gold_row(vA, "sn_0000", 0, "black", "jacket", "b"),
            gold_row(vA, "sn_0001", 0, "white", "shirt", "a"), gold_row(vA, "sn_0001", 0, "white", "shirt", "b"),
            gold_row(vA, "sn_0002", 0, "red", "coat", "a"), gold_row(vA, "sn_0002", 0, "red", "coat", "b"),
            gold_row(vA, "sn_0003", 0, "blue", "hoodie", "a"), gold_row(vA, "sn_0003", 0, "blue", "hoodie", "b"),
            gold_row(vB, "sn_0000", 0, "black", "jacket", "a"), gold_row(vB, "sn_0000", 0, "black", "jacket", "b"),
            gold_row(vB, "sn_0001", 0, "white", "shirt", "a"), gold_row(vB, "sn_0001", 0, "white", "shirt", "b"),
            gold_row(vB, "sn_0002", 0, "red", "coat", "a"), gold_row(vB, "sn_0002", 0, "red", "coat", "b"),
            gold_row(vB, "sn_0003", 0, "blue", "hoodie", "a"), gold_row(vB, "sn_0003", 0, "blue", "hoodie", "b"),
        ]
        sig_path, vlm_path, gold_path = tmp / "sig.jsonl", tmp / "vlm.jsonl", tmp / "gold.csv"
        write_jsonl(sig_path, sig_rows)
        write_jsonl(vlm_path, vlm_rows)
        write_csv(gold_path, gold_rows, ["video_id", "snapshot_id", "person_idx", "color", "type", "labeler"])

        folds = cvf.run_folds(sig_path, vlm_path, [str(gold_path)], thresholds=[0.1, 0.5, 0.9])
        check("2 фолда", len(folds) == 2, folds)
        for fold in folds:
            check(f"фолд {fold['train_vid']}->{fold['test_vid']}: порог найден", fold["threshold"] is not None, fold)
            m = fold["test_metrics"]
            check(f"фолд {fold['train_vid']}->{fold['test_vid']}: каскад цвет/тип = 100% (все верны)",
                  m["cascade_color_acc"] == 1.0 and m["cascade_type_acc"] == 1.0, m)
            check(f"фолд {fold['train_vid']}->{fold['test_vid']}: доля в VLM = 50% при пороге >0.2",
                  m["frac_vlm"] == 0.5 if fold["threshold"] > 0.2 else True, m)

        out_path = tmp / "report.md"
        cvf.write_report(folds, out_path)
        text = out_path.read_text(encoding="utf-8")
        check("отчёт содержит оба видео и слово 'порог'", vA in text and vB in text and "порог" in text)

        for p in (sig_path, vlm_path, gold_path):
            check(f"оригинал {p.name} не тронут", p.is_file() and p.stat().st_size > 0)


def test_no_valid_threshold():
    print("== нет ни одного валидного порога на train-видео (нет эталона) ==")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        vA, vB = "videoA", "videoB"
        sig_rows = [sig_row(vA, "sn_0000", 0, "black", "jacket", 0.9, 0.9),
                    sig_row(vB, "sn_0000", 0, "black", "jacket", 0.9, 0.9)]
        vlm_rows = [vlm_row(vA, "sn_0000", 0, "black", "jacket"), vlm_row(vB, "sn_0000", 0, "black", "jacket")]
        gold_rows = []  # эталона вообще нет
        sig_path, vlm_path, gold_path = tmp / "sig.jsonl", tmp / "vlm.jsonl", tmp / "gold.csv"
        write_jsonl(sig_path, sig_rows)
        write_jsonl(vlm_path, vlm_rows)
        write_csv(gold_path, gold_rows, ["video_id", "snapshot_id", "person_idx", "color", "type", "labeler"])
        folds = cvf.run_folds(sig_path, vlm_path, [str(gold_path)], thresholds=[0.5])
        check("оба фолда без порога, без падения", all(f["threshold"] is None for f in folds), folds)


def main():
    test_route_and_majority()
    test_end_to_end()
    test_no_valid_threshold()
    print(f"\nИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
