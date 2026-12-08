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

# ---------- этап 4 (T47): вопросы про пол и правда из базы ----------
print("== пол и база ==")
import sqlite3
from agent.demo_db import Shim
from database import gold_loader as gl, init_db
G = "vidG"
GH = PH + ["gender"]


def wpeople_g(name, rows):
    with open(TMP / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(GH); w.writerows(rows)


gA, gB, gC = [], [], []
for s in range(8):
    for i in range(4):
        c = COL[(s + i) % 6]; t = TYP[i % 6]
        g = "male" if i % 2 == 0 else "female"
        for lst, who in ((gA, "A"), (gB, "B"), (gC, "C")):
            lst.append([G, f"sn_{s:04d}", i, c, "", t, "да", 100, who, g])
# человек 50: красный, пол не определён всеми (unknown) -> «красный мужчина/женщина» нельзя считать «нет»
for lst, who in ((gA, "A"), (gB, "B"), (gC, "C")):
    lst.append([G, "sn_0000", 50, "red", "", "coat", "да", 100, who, "unknown"])
# человек 51: ничья по полу (male, female, unknown)
for lst, who, g in ((gA, "A", "male"), (gB, "B", "female"), (gC, "C", "unknown")):
    lst.append([G, "sn_0000", 51, "green", "", "coat", "да", 100, who, g])
GP = [str(TMP / "g_people_*.csv")]
wpeople_g("g_people_a.csv", gA); wpeople_g("g_people_b.csv", gB); wpeople_g("g_people_c.csv", gC)
wframes("g_frames_a.csv", [[G, f"sn_{s:04d}", 5, "A"] for s in range(8)])
gp, gst = mq.load_people(GP, G)
check("пол: большинство по людям", gp[("sn_0000", 0)]["gender"] == "male" and gp[("sn_0000", 1)]["gender"] == "female")
check("пол: все unknown -> None, ничья -> None", gp[("sn_0000", 50)]["gender"] is None and gp[("sn_0000", 51)]["gender"] is None)
check("пол: претензии разметчиков (без unknown)", gp[("sn_0000", 51)]["claim_g"] == {"male", "female"} and gp[("sn_0000", 50)]["claim_g"] == set())
grows = mq.build(gp, {}, {}, G, seed=0)
gq = [r for r in grows if r["category"] == "exists_gender_color"]
check("вопросы про пол есть, и «да» и «нет», ru и en", gq and any(r["kind"] == "yes" for r in gq) and any(r["kind"] == "no" for r in gq)
      and any(r["language"] == "en" for r in gq) and mq.check_gender(grows) == len(gq))
good_gc = {(p["gender"], p["color"]) for p in gp.values() if p["gender"] and p["color"]}
claimed_gc = {(g_, c_) for p in gp.values() for g_ in p["claim_g"] for c_ in p["claim_c"]}
yes_ok = all(tuple(r["note"].split()[:2]) in good_gc for r in gq if r["kind"] == "yes")
check("пол «да»: такой человек есть в эталоне", yes_ok)
check("пол «нет»: никто не назван этим полом в этом цвете", all(tuple(r["note"].split()[:2]) not in claimed_gc for r in gq if r["kind"] == "no"))
check("пол «нет»: цвет человека с неопределённым полом не даёт «нет» (red у unknown)",
      not any(r["kind"] == "no" and r["note"].split()[1] == "red" for r in gq))
check("слова про пол: «Был ли мужчина», «Была ли женщина»",
      all(r["question"].startswith(("Был ли мужчина", "Была ли женщина", "Was there a man", "Was there a woman")) for r in gq))
check("--no-gender: вопросов про пол нет", not [r for r in mq.build(gp, {}, {}, G, seed=0, with_gender=False) if r["category"] == "exists_gender_color"])
check("без колонки gender вопросов про пол нет (старый эталон)", not [r for r in rows if r["category"] == "exists_gender_color"])

# правда из базы = правда из CSV
conn = Shim(sqlite3.connect(":memory:", check_same_thread=False))
init_db.apply_all(conn)
for fn in ("g_people_a.csv", "g_people_b.csv", "g_people_c.csv"):
    with open(TMP / fn, newline="", encoding="utf-8") as f:
        rr_ = list(csv.DictReader(f))
    with open(TMP / ("db_" + fn), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rr_[0])); w.writeheader(); w.writerows(rr_)
    assert gl.import_people_csv(TMP / ("db_" + fn), conn)["ok"]
dbp, dbst = mq.load_people_db(conn, G)
same = all(dbp[k]["color"] == gp[k]["color"] and dbp[k]["type"] == gp[k]["type"] and dbp[k]["gender"] == gp[k]["gender"]
           and dbp[k]["claim_c"] == gp[k]["claim_c"] and dbp[k]["claim_g"] == gp[k]["claim_g"] for k in gp)
check("база: те же люди, цвет, тип, пол и претензии, что из CSV", set(dbp) == set(gp) and same, [k for k in gp if k not in dbp][:3])
check("база: статистика споров как из CSV", dbst["tie_color"] == gst["tie_color"] and dbst["tie_type"] == gst["tie_type"], (dbst, gst))
for fn_ in ("g_frames_a.csv",):
    assert gl.import_frames_csv(TMP / fn_, conn)["ok"]
check("база: кадры как из CSV", mq.load_frames_db(conn, G)[0] == mq.load_frames([str(TMP / "g_frames_*.csv")], G)[0])
check("база: видео выбирается и без --video, если оно одно", mq.pick_video_db(conn, None) == G)
try:
    mq.pick_video_db(conn, "нет_такого")
    check("база: чужое видео -> остановка", False)
except SystemExit as e_:
    check("база: чужое видео -> остановка с пояснением", "нет в базе" in str(e_))
# решение «Resolve disagreements» меняет правду из базы, а исходные метки остаются
from database import stage4_loader as s4
s4.save_resolution(conn, G, "sn_0000", 51, "Lead", "green", "coat", "да", "female")
dbp2, _ = mq.load_people_db(conn, G)
check("база: решение лида главнее (пол ничьи -> female)", dbp2[("sn_0000", 51)]["gender"] == "female" and dbp[("sn_0000", 51)]["gender"] is None)
check("база: претензии берутся из исходных меток, а не из решения", dbp2[("sn_0000", 51)]["claim_g"] == {"male", "female"})

print(f"\nИТОГО провалов: {FAILS}")
raise SystemExit(1 if FAILS else 0)