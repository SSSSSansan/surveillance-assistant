"""Тесты T27 (eval/make_questions.py): правда считается по эталону, «нет» не ломается спорными людьми,
слова вопросов понимает агент. Только файлы во временной папке; настоящий эталон не нужен.
Запуск из корня проекта: py -m eval.test_make_questions"""
import csv, tempfile
from pathlib import Path

from agent import snapshot_tools as st
from eval import eval_snapshots as es
from eval import make_questions as mq

FAILS = 0
V, V2 = "vidA", "vidB"


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


TMP = Path(tempfile.mkdtemp())
PH = "video_id,snapshot_id,person_idx,color,color_2,type,visible,box_h,labeler".split(",")


def wpeople(name, rows):
    with open(TMP / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(PH); w.writerows(rows)


def wframes(name, rows):
    with open(TMP / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video_id", "snapshot_id", "true_people_count", "labeler"]); w.writerows(rows)


COL = ["red", "blue", "black", "white", "gray", "green"]
TYP = ["sweater", "hoodie", "t-shirt", "shirt", "jacket", "coat"]
rowsA, rowsB = [], []
for s in range(11):
    for i in range(3):
        c, t = COL[(s // 3 + i) % 6], TYP[(i * 2 + s) % 6]
        rowsA.append([V, f"sn_{s:04d}", i, c, "", t, "да", 100, "A"])
        rowsB.append([V, f"sn_{s:04d}", i, c, "pink" if i == 0 else "", t, "да", 100, "B"])
# человек со спором по цвету, человек «не видно», человек другого видео
rowsA.append([V, "sn_0000", 90, "purple", "", "dress", "да", 100, "A"]); rowsB.append([V, "sn_0000", 90, "orange", "", "dress", "да", 100, "B"])
rowsA.append([V, "sn_0000", 91, "brown", "", "vest", "не видно", 100, "A"]); rowsB.append([V, "sn_0000", 91, "brown", "", "vest", "не видно", 100, "B"])
rowsA.append([V2, "sn_0000", 0, "yellow", "", "coat", "да", 100, "A"])
wpeople("gold_people_a.csv", rowsA); wpeople("gold_people_b.csv", rowsB)
fr = [[V, f"sn_{s:04d}", 10 + s, "A"] for s in range(11)] + [[V, "sn_0003", 13, "B"], [V, "sn_0004", 99, "B"]]
fr.append([V2, "sn_0000", 5, "A"])
wframes("gold_frames_a.csv", fr)
P, F = [str(TMP / "gold_people_*.csv")], [str(TMP / "gold_frames_*.csv")]

people, st1 = mq.load_people(P, V)
check("люди: «не видно» и другое видео не учтены", (("sn_0000", 91) not in people) and not any(k[0] == "x" for k in people)
      and st1["people_used"] == 33 + 1, st1)
check("люди: ничья по цвету -> цвет не определён", people[("sn_0000", 90)]["color"] is None and st1["tie_color"] >= 1)
check("люди: color_2 попадает в претензии (для «нет»)", "pink" in people[("sn_0000", 0)]["claim_c"])
frames, ties = mq.load_frames(F, V)
check("кадры: большинство (sn_0003: 13 и 13 -> 13? A=13,B=13)", frames["sn_0003"] == 13)
check("кадры: ничья (sn_0004: 14 против 99) пропущена", "sn_0004" not in frames and ties == 1, (frames.get("sn_0004"), ties))
check("кадры: другое видео не примешано", mq.load_frames(F, V2)[0] == {"sn_0000": 5})

rows = mq.build(people, frames, {}, V, seed=0)
again = mq.build(people, frames, {}, V, seed=0)
check("детерминированно: тот же seed -> те же вопросы", [r["question"] for r in rows] == [r["question"] for r in again])
check("другой seed -> другой набор", [r["question"] for r in rows] != [r["question"] for r in mq.build(people, frames, {}, V, seed=5)])
check("id уникальны, вопросы без повторов", len({r["id"] for r in rows}) == len(rows) == len({r["question"] for r in rows}))

# правда
good = {(p["color"], p["type"]) for p in people.values() if p["color"] and p["type"]}
claimed = {(c, t) for p in people.values() for c in p["claim_c"] for t in p["claim_t"]}
claimed_c = {c for p in people.values() for c in p["claim_c"]}
ok_yes = ok_no = True
for r in rows:
    if r["category"] != "exists_color_type":
        continue
    c, t = r["note"].split()[:2]
    if r["kind"] == "yes":
        ok_yes &= (c, t) in good
    else:
        ok_no &= (c, t) not in claimed
check("«да»: такой человек есть в эталоне", ok_yes)
check("«нет»: ни один разметчик не называл такую пару (в т. ч. color_2)", ok_no)
check("«нет» про цвет: цвета нет ни в color, ни в color_2",
      all(r["note"] not in claimed_c for r in rows if r["category"] == "exists_color" and r["kind"] == "no"))
check("«нет» не берёт pink из color_2 одного человека",
      not any(r["negative"] and r["note"].startswith("pink") for r in rows))
check("число людей: ответ равен большинству кадра",
      all(r["want"] == str(frames[r["note"]]) for r in rows if r["category"] == "count_at"))
check("sn_0004 (ничья) вопроса не получил", not any(r["note"] == "sn_0004" for r in rows if r["category"] == "count_at"))
mx = [r for r in rows if r["category"] == "max_time"]
check("пик: одно максимальное значение -> вопрос есть", len(mx) == 1 and mx[0]["want"] == "20;300", mx)
tt = {"sn_0000": 5.0}
t2 = mq.build(people, frames, tt, V, seed=0)
check("время среза берётся из индекса, иначе номер*30", any("на 5 секунде" in r["question"] for r in t2)
      and any("на 90 секунде" in r["question"] for r in rows))
wc = [r for r in rows if r["category"] == "when_color"]
byc = {}
for (sn, _), p in people.items():
    if p["color"]:
        byc.setdefault(p["color"], set()).add(sn)
check("«когда»: моменты совпадают с эталоном",
      all(sorted(r["want"].split(";"), key=lambda x: float(x.split()[0])) ==
          [f"{mq.snap_time(sn, {}):g} с" for sn in sorted(byc[r["note"]])] for r in wc) and len(wc) > 0)

# агент понимает слова вопросов
bad = [(c, st.normalize_color(w)) for c, (f_, m_) in mq.COLOR_RU.items() for w in (f_, m_) if st.normalize_color(w) != c]
check("агент понимает все русские цвета", not bad, bad)
bad = [(t, st.type_set(w)) for t, (w, g, e) in mq.TYPE_RU.items() if st.type_set(w) != {t}]
check("агент понимает все русские типы", not bad, bad)
bad = [(t, st.canonical_type(e)) for t, (w, g, e) in mq.TYPE_RU.items() if st.canonical_type(e) != t]
check("агент понимает английские типы", not bad, bad)

# формат для eval_snapshots
out = TMP / "q.csv"
code = mq.main(["--people", *P, "--frames", *F, "--video", V, "--out", str(out)])
qs = mq.load_questions(out)
check("CSV читается в формате eval_snapshots (вопрос, kind, want)", len(qs) == len(rows) and all(k in ("yes", "no", "has") for _, k, _ in qs))
check("eval_snapshots.check_answer понимает kind и want", es.check_answer("Да, был.", "yes", None) and es.check_answer("Нет.", "no", None)
      and es.check_answer("Было 17 человек", "has", ["17"]) and not es.check_answer("Было 18", "has", ["17"]))
wpeople("gold_people_b.csv", [rowsA[0]]); (TMP / "gold_people_a.csv").unlink()
wframes("gold_frames_a.csv", [[V, "sn_0000", 12, "A"]])
code_small = mq.main(["--people", *P, "--frames", *F, "--video", V, "--out", str(TMP / "small.csv")])
check("мало данных -> код 2 и подсказка, что именно", code_small == 2 and any("число людей" in m for m in mq.check_requirements(
    list(csv.DictReader(open(TMP / "small.csv", encoding="utf-8-sig"))))), code_small)
wpeople("gold_people_a.csv", rowsA); wpeople("gold_people_b.csv", rowsB)

# несколько видео без --video
try:
    mq.pick_video(P, F, None)
    check("несколько видео без --video -> остановка", False)
except SystemExit as e:
    check("несколько видео без --video -> остановка с пояснением", "укажите --video" in str(e))
check("есть --video -> берётся оно", mq.pick_video(P, F, V2) == V2)

# достаточно данных: >=60 вопросов, >=15 «нет», >=10 про число людей
big = []
import random as _r
rr = _r.Random(3)
CC = list(mq.COLOR_RU); TT = list(mq.TYPE_RU)
for s in range(11):
    for i in range(14):
        c, t = rr.choice(CC[:7]), rr.choice(TT[:5])
        big.append([V, f"sn_{s:04d}", i, c, "", t, "да", 100, "A"])
        big.append([V, f"sn_{s:04d}", i, c, "", t, "да", 100, "B"])
wpeople("gold_people_a.csv", big); (TMP / "gold_people_b.csv").unlink()
wframes("gold_frames_a.csv", [[V, f"sn_{s:04d}", 12 + s % 3, "A"] for s in range(11)])
code = mq.main(["--people", *P, "--frames", *F, "--video", V, "--out", str(out)])
rows2 = list(csv.DictReader(open(out, encoding="utf-8-sig")))
check("достаточно данных: >=60, >=15 «нет», >=10 про число людей, код 0",
      code == 0 and len(rows2) >= 60 and sum(1 for r in rows2 if r["negative"]) >= 15
      and sum(1 for r in rows2 if r["category"] == "count_at") >= 10, (code, len(rows2)))
print(f"\nИТОГО провалов: {FAILS}")
raise SystemExit(1 if FAILS else 0)
