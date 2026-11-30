"""T27: вопросы для агента и правильные ответы из ЭТАЛОННОЙ разметки (labels_gold_people / labels_gold_frames).

Одна команда из корня проекта (после доразметки просто запустить ещё раз):
    py -m eval.make_questions --video 2018-03-15.15-00-00.15-05-00.school.G421.r13
Без --video берётся DEFAULT_VIDEO_ID, а если его нет и видео в эталоне одно, то оно.
Входные файлы (по одному на разметчика, как для score_methods):
    --people eval/gold_real/gold_people_*.csv   --frames eval/gold/gold_frames_*.csv
    --frames-index data/video1/video1_frames_index.json   (время среза t; без него t = номер среза * 30 с)
Выход: eval/questions_gold.csv. Проверка агента на этих вопросах:
    py -m eval.eval_snapshots --model qwen2.5:7b --questions eval/questions_gold.csv

Как считается правда:
  * человек: цвет и тип верха по большинству голосов разметчиков (ничья или «не видно» = человек не учитывается);
  * «да»: есть человек с таким цветом и типом по большинству голосов;
  * «нет»: НИ ОДИН разметчик не писал такой цвет (color или color_2) и тип у одного человека. Так спорные люди
    не превращают «нет» в ошибку;
  * число людей на кадре: большинство голосов разметчиков; ничья = кадр пропускается;
  * «кофта» = sweater или hoodie (так ищет агент); остальные русские названия строгие.
Это ответы по ЭТАЛОНУ, а агент отвечает по базе (по результатам детектора и VLM). Расхождение и есть измеряемое.
Требования плана: минимум 60 вопросов, 15 отрицательных, 10 про число людей. Если данных не хватает, скрипт
пишет, чего именно, и завершается с кодом 2 (файл при этом всё равно записывается).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from eval.score_methods import _expand, _majority

EVAL_DIR = Path(__file__).resolve().parent
FIELDS = ["id", "video_id", "category", "language", "question", "kind", "want", "negative", "note"]
MIN_TOTAL, MIN_NEG, MIN_COUNT = 60, 15, 10
STEP_SEC = 30.0

# Русские прилагательные: (женский род, мужской/средний), предложный падеж: «в красной куртке», «в красном свитере».
COLOR_RU = {
    "red": ("красной", "красном"), "orange": ("оранжевой", "оранжевом"), "yellow": ("жёлтой", "жёлтом"),
    "green": ("зелёной", "зелёном"), "blue": ("синей", "синем"), "purple": ("фиолетовой", "фиолетовом"),
    "pink": ("розовой", "розовом"), "brown": ("коричневой", "коричневом"), "black": ("чёрной", "чёрном"),
    "white": ("белой", "белом"), "gray": ("серой", "сером"), "beige": ("бежевой", "бежевом"),
    "multicolor": ("разноцветной", "разноцветном"),
}
COLOR_EN = {c: c for c in COLOR_RU}
# тип -> (слово в предложном падеже, род: 0 женский, 1 мужской/средний, English)
TYPE_RU = {
    "sweater": ("свитере", 1, "sweater"), "hoodie": ("толстовке", 0, "hoodie"), "t-shirt": ("футболке", 0, "t-shirt"),
    "shirt": ("рубашке", 0, "shirt"), "jacket": ("куртке", 0, "jacket"), "coat": ("пальто", 1, "coat"),
    "dress": ("платье", 1, "dress"), "vest": ("жилете", 1, "vest"),
}
SKIP = {"unknown", "other", "uniform", ""}


def adj(color, gender):
    return COLOR_RU[color][gender]


def _num(x):
    try:
        v = float(x)
        return int(v) if v == int(v) else v
    except (TypeError, ValueError):
        return None


# ---------- чтение эталона ----------

def load_people(paths, video):
    """-> {(snapshot_id, person_idx): {"color","type","claims": [(цвета), (типы)]}}; без «не видно» и без ничьих."""
    groups = defaultdict(list)
    for one in _expand(paths):
        with open(one, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("video_id") != video or not (r.get("color") or "").strip():
                    continue
                groups[(str(r["snapshot_id"]).strip(), int(r["person_idx"]))].append(r)
    people, tie_color, tie_type = {}, 0, 0
    for k, rs in groups.items():
        vis, _ = _majority(rs, "visible")
        if vis in ("не видно", "not_visible"):
            continue
        col, c1 = _majority(rs, "color")
        typ, c2 = _majority(rs, "type")
        tie_color += int(c1)
        tie_type += int(c2)
        claim_c = {v for r in rs for v in (r.get("color"), r.get("color_2")) if v and v != "unknown"}
        claim_t = {r["type"] for r in rs if r.get("type") and r["type"] != "unknown"}
        people[k] = {"color": col if col != "unknown" else None, "type": typ if typ not in (None, "unknown") else None,
                     "claim_c": claim_c, "claim_t": claim_t}
    return people, {"people_total": len(groups), "people_used": len(people), "tie_color": tie_color, "tie_type": tie_type}


def load_frames(paths, video):
    """-> {snapshot_id: число людей по большинству}; кадры с ничьей пропущены."""
    counts = defaultdict(list)
    for one in _expand(paths):
        with open(one, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("video_id") != video:
                    continue
                n = _num(r.get("true_people_count"))
                if n is not None:
                    counts[str(r["snapshot_id"]).strip()].append(int(n))
    out, ties = {}, 0
    for sn, vals in counts.items():
        c = Counter(vals).most_common()
        if len(c) > 1 and c[0][1] == c[1][1]:
            ties += 1
            continue
        out[sn] = c[0][0]
    return out, ties


def load_times(index_paths, video):
    t = {}
    for p in index_paths or []:
        for one in _expand([p]):
            with open(one, encoding="utf-8-sig") as f:
                for r in json.load(f):
                    if r.get("video_id") == video and r.get("t") is not None:
                        t[r["snapshot_id"]] = float(r["t"])
    return t


def snap_time(sn, times):
    if sn in times:
        return times[sn]
    try:
        return int(sn.split("_")[-1]) * STEP_SEC
    except ValueError:
        return None


def pick_video(people_paths, frames_paths, wanted):
    seen = Counter()
    for paths in (people_paths, frames_paths):
        for one in _expand(paths):
            with open(one, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r.get("video_id"):
                        seen[r["video_id"]] += 1
    wanted = wanted or os.environ.get("DEFAULT_VIDEO_ID", "").strip() or None
    if wanted:
        if wanted not in seen:
            raise SystemExit(f"Видео {wanted} нет в файлах эталона. Есть: {', '.join(seen) or 'ничего'}")
        return wanted
    if len(seen) == 1:
        return next(iter(seen))
    raise SystemExit("В эталоне несколько видео: укажите --video. Есть: " + ", ".join(seen))


# ---------- генерация ----------

def build(people, frames, times, video, seed=0):
    rnd = random.Random(seed)
    rows = []

    def add(cat, lang, q, kind, want="", neg=False, note=""):
        rows.append({"id": "", "video_id": video, "category": cat, "language": lang, "question": q, "kind": kind,
                     "want": want, "negative": "1" if neg else "", "note": note})

    pairs_pos = sorted({(p["color"], p["type"]) for p in people.values()
                        if p["color"] in COLOR_RU and p["type"] in TYPE_RU})
    colors_pos = sorted({p["color"] for p in people.values() if p["color"] in COLOR_RU})
    claimed_c = {c for p in people.values() for c in p["claim_c"]}
    claimed_pairs = {(c, t) for p in people.values() for c in p["claim_c"] for t in p["claim_t"]}
    types_seen = sorted({p["type"] for p in people.values() if p["type"] in TYPE_RU})

    def en_q(c, t):
        art = "an" if c[0] in "aeiou" else "a"
        return f"Was there anyone in {art} {c} {TYPE_RU[t][2]}?"

    def q_pair(c, t):
        word, g, _ = TYPE_RU[t]
        return f"Был ли кто-то в {adj(c, g)} {word}?"

    # 1. цвет + тип: «да»
    for c, t in rnd.sample(pairs_pos, min(24, len(pairs_pos))):
        add("exists_color_type", "ru", q_pair(c, t), "yes", note=f"{c} {t}")
    # 1b. цвет + тип: «нет» (сначала трудные: и цвет, и тип встречаются, а вместе нет)
    neg_pairs = [(c, t) for c in COLOR_RU for t in TYPE_RU if (c, t) not in claimed_pairs]
    hard = [p for p in neg_pairs if p[0] in colors_pos and p[1] in types_seen]
    easy = [p for p in neg_pairs if p not in hard]
    chosen = rnd.sample(hard, min(16, len(hard)))
    chosen += rnd.sample(easy, min(16 - len(chosen), len(easy))) if len(chosen) < 16 else []
    for c, t in chosen:
        add("exists_color_type", "ru", q_pair(c, t), "no", neg=True, note=f"{c} {t}" + (" (трудный)" if (c, t) in hard else ""))
    # 2. только цвет
    for c in rnd.sample(colors_pos, min(10, len(colors_pos))):
        add("exists_color", "ru", f"Был ли кто-то в {adj(c, 0)} одежде?", "yes", note=c)
    absent = [c for c in COLOR_RU if c not in claimed_c]
    for c in rnd.sample(absent, min(6, len(absent))):
        add("exists_color", "ru", f"Был ли кто-то в {adj(c, 0)} одежде?", "no", neg=True, note=c)
    # 3. число людей на кадре
    for sn in sorted(frames):
        t = snap_time(sn, times)
        if t is not None:
            add("count_at", "ru", f"Сколько людей было на {t:g} секунде?", "has", str(frames[sn]), note=sn)
    en = [sn for sn in sorted(frames) if snap_time(sn, times) is not None]
    for sn in rnd.sample(en, min(4, len(en))):
        add("count_at", "en", f"How many people were there at {snap_time(sn, times):g} seconds?", "has", str(frames[sn]), note=sn)
    # 4. когда было больше всего людей (если пик один)
    if frames:
        top = max(frames.values())
        peaks = [sn for sn, n in frames.items() if n == top]
        if len(peaks) == 1 and snap_time(peaks[0], times) is not None:
            add("max_time", "ru", "Когда было больше всего людей?", "has", f"{top};{snap_time(peaks[0], times):g}", note=peaks[0])
    # 5. когда был человек в такой одежде (цвет; 1-5 моментов)
    by_color = defaultdict(set)
    for (sn, _), p in people.items():
        if p["color"] in COLOR_RU:
            by_color[p["color"]].add(sn)
    cand = [c for c in sorted(by_color) if 1 <= len(by_color[c]) <= 8
            and all(snap_time(sn, times) is not None for sn in by_color[c])]
    for c in rnd.sample(cand, min(8, len(cand))):
        ts = sorted(snap_time(sn, times) for sn in by_color[c])
        add("when_color", "ru", f"Когда был кто-то в {adj(c, 0)} одежде?", "has", ";".join(f"{t:g} с" for t in ts), note=c)
    # 6. английские «был ли»
    for c, t in rnd.sample(pairs_pos, min(5, len(pairs_pos))):
        add("exists_color_type", "en", en_q(c, t), "yes", note=f"{c} {t}")
    en_neg = [p for p in hard if p not in chosen] or [p for p in neg_pairs if p not in chosen]
    for c, t in rnd.sample(en_neg, min(5, len(en_neg))):
        add("exists_color_type", "en", en_q(c, t), "no", neg=True, note=f"{c} {t}")

    seen, out = set(), []
    for r in rows:
        if r["question"] in seen:
            continue
        seen.add(r["question"])
        out.append(r)
    for i, r in enumerate(out, 1):
        r["id"] = f"g{i:03d}"
    return out


def check_requirements(rows):
    total, neg = len(rows), sum(1 for r in rows if r["negative"])
    cnt = sum(1 for r in rows if r["category"] == "count_at")
    miss = []
    if total < MIN_TOTAL:
        miss.append(f"вопросов {total}, нужно {MIN_TOTAL}")
    if neg < MIN_NEG:
        miss.append(f"отрицательных {neg}, нужно {MIN_NEG}")
    if cnt < MIN_COUNT:
        miss.append(f"про число людей {cnt}, нужно {MIN_COUNT} (нужны метки кадров)")
    return miss


def load_questions(path):
    """-> [(вопрос, kind, want)] в формате eval/eval_snapshots.py."""
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.append((r["question"], r["kind"], [w for w in r["want"].split(";") if w] or None))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Вопросы из эталонной разметки (T27)")
    ap.add_argument("--people", nargs="+", default=[str(EVAL_DIR / "gold_real" / "gold_people_*.csv")])
    ap.add_argument("--frames", nargs="+", default=[str(EVAL_DIR / "gold" / "gold_frames_*.csv")])
    ap.add_argument("--frames-index", nargs="*", default=[])
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=str(EVAL_DIR / "questions_gold.csv"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    video = pick_video(a.people, a.frames, a.video)
    people, pst = load_people(a.people, video)
    frames, fties = load_frames(a.frames, video)
    times = load_times(a.frames_index, video)
    if not a.frames_index:
        print(f"Внимание: --frames-index не указан, время среза считается как номер * {STEP_SEC:g} с.")
    rows = build(people, frames, times, video, a.seed)

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    neg = sum(1 for r in rows if r["negative"])
    print(f"Видео: {video}")
    print(f"Люди: размечено {pst['people_total']}, учтено {pst['people_used']} (без «не видно»); "
          f"споров по цвету {pst['tie_color']}, по типу {pst['tie_type']}. Кадров со счётом {len(frames)}, ничьих {fties}.")
    print(f"Вопросов: {len(rows)} (отрицательных {neg}, про число людей {sum(1 for r in rows if r['category'] == 'count_at')})")
    for cat, n in Counter(r["category"] for r in rows).items():
        print(f"  {cat}: {n}")
    print(f"Файл: {a.out}")
    miss = check_requirements(rows)
    if miss:
        print("НЕ ХВАТАЕТ ДО ТРЕБОВАНИЙ ПЛАНА: " + "; ".join(miss), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
