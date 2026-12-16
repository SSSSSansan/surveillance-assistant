"""Тесты eval/apply_majority_decisions.py на синтетических CSV.
Запуск из корня проекта: python -m eval.test_apply_majority_decisions"""
import csv
import sys
import tempfile
from pathlib import Path

from eval import apply_majority_decisions as amd

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


FULL_FIELDS = ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h",
               "labeler", "gender", "dataset"]


def full_row(video_id, snapshot_id, person_idx, color, type_, labeler):
    return {"video_id": video_id, "snapshot_id": snapshot_id, "person_idx": person_idx, "color": color,
            "color_2": "", "type": type_, "visible": "да", "box_h": "100", "labeler": labeler,
            "gender": "unknown", "dataset": "kbtu"}


def test_resolve_row():
    print("== resolve_row: правило большинства ==")
    d, r = amd.resolve_row("black", "white", "black")
    check("третий совпал с Санией -> black, 2 из 3", d == "black" and r == "", (d, r))
    d, r = amd.resolve_row("Black", "white", "white")
    check("регистр не важен; третий совпал с Айгерим -> white", d == "white", d)
    d, r = amd.resolve_row("black", "white", "gray")
    check("все три разные -> не решено", d == "" and r == "все ответы разные", (d, r))
    d, r = amd.resolve_row("black", "white", "")
    check("третий пуст, только 2 ответа и они разные -> не решено", d == "" and "2 непустых" in r, (d, r))
    d, r = amd.resolve_row("black", "white", None)
    check("третий None -> то же самое", d == "" and "2 непустых" in r, (d, r))
    d, r = amd.resolve_row(" Black ", "white", "black")
    check("пробелы по краям не мешают", d.strip().lower() == "black", d)


def test_crop_id_of():
    check("crop_id_of форматирует person_idx с ведущим нулём",
          amd.crop_id_of("sn_0008", "0") == "sn_0008_p00" and amd.crop_id_of("sn_0008", 12) == "sn_0008_p12")


def test_end_to_end(tmp):
    print("== сквозной прогон на синтетике ==")
    vid = "D01_test"
    saniya_path = tmp / "saniya.csv"
    aigerim_path = tmp / "aigerim.csv"
    disputes_path = tmp / "disputes.csv"
    third_path = tmp / "third.csv"
    out_path = tmp / "resolved.csv"

    write_csv(saniya_path, [
        full_row(vid, "sn_0000", "0", "beige", "sweater", "saniya"),   # color-спор, третий=beige -> решено
        full_row(vid, "sn_0001", "0", "black", "jacket", "saniya"),    # color-спор, все разные -> не решено
        full_row(vid, "sn_0002", "0", "red", "shirt", "saniya"),       # type-спор, третий пуст -> не решено
    ], FULL_FIELDS)
    write_csv(aigerim_path, [
        full_row(vid, "sn_0000", "0", "white", "sweater", "aigerim"),
        full_row(vid, "sn_0001", "0", "gray", "jacket", "aigerim"),
        full_row(vid, "sn_0002", "0", "red", "t-shirt", "aigerim"),
    ], FULL_FIELDS)
    write_csv(disputes_path, [
        {"video_id": vid, "snapshot_id": "sn_0000", "person_idx": "0", "поле": "color",
         "значение_Сании": "beige", "значение_Айгерим": "white", "решение": ""},
        {"video_id": vid, "snapshot_id": "sn_0001", "person_idx": "0", "поле": "color",
         "значение_Сании": "black", "значение_Айгерим": "gray", "решение": ""},
        {"video_id": vid, "snapshot_id": "sn_0002", "person_idx": "0", "поле": "type",
         "значение_Сании": "shirt", "значение_Айгерим": "t-shirt", "решение": ""},
    ], ["video_id", "snapshot_id", "person_idx", "поле", "значение_Сании", "значение_Айгерим", "решение"])
    write_csv(third_path, [
        {"crop_id": "sn_0000_p00", "video_id": vid, "поле": "color", "значение_третьего": "beige"},
        {"crop_id": "sn_0001_p00", "video_id": vid, "поле": "color", "значение_третьего": "orange"},
        {"crop_id": "sn_0002_p00", "video_id": vid, "поле": "type", "значение_третьего": ""},
    ], ["crop_id", "video_id", "поле", "значение_третьего"])

    res = amd.apply_majority(saniya_path, aigerim_path, disputes_path, third_path, out_path)
    check("3 спорных строки, решена 1 из 3", res["n_total"] == 3 and res["n_resolved"] == 1, res)
    check("2 нерешённых", len(res["unresolved"]) == 2, res["unresolved"])

    rows = {r["crop_id"] + ":" + r["поле"]: r for r in csv.DictReader(open(out_path, encoding="utf-8-sig"))}
    check("sn_0000 color -> решено beige (третий совпал с Санией)",
          rows["sn_0000_p00:color"]["решение"] == "beige", rows["sn_0000_p00:color"])
    check("sn_0001 color -> не решено (все три разные)",
          rows["sn_0001_p00:color"]["решение"] == "" and "разные" in rows["sn_0001_p00:color"]["причина_нерешённости"])
    check("sn_0002 type -> не решено (третий пуст, 2 разных)",
          rows["sn_0002_p00:type"]["решение"] == "" and "2 непустых" in rows["sn_0002_p00:type"]["причина_нерешённости"])

    for p in (saniya_path, aigerim_path, disputes_path, third_path):
        check(f"оригинал {p.name} не тронут (есть, непустой)", p.is_file() and p.stat().st_size > 0)


def main():
    test_resolve_row()
    test_crop_id_of()
    with tempfile.TemporaryDirectory() as d:
        test_end_to_end(Path(d))
    print(f"\nИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
