"""Эталон по кропам из CSV разметчиков: большинство голосов.

Правило то же, что в eval/score_methods.py: из ответов берём тот, что дали минимум двое; ничья -> поля нет
(кроп не оценивается по этому полю и считается "спорным"). Исходные файлы не меняются.

    from ml.gold import load_consensus
    gold, info = load_consensus()                   # eval/gold_real + eval/gold
    gold[(video_id, "sn_0003", 5)]  ->  {"color": "black", "type": "jacket", "gender": None, ...}

Защита от дублей: если один разметчик лежит в нескольких файлах (как Арай: 210 строк в eval/gold_real и 303 в
eval/gold), берётся файл с БОЛЬШИМ числом размеченных строк, остальные игнорируются, и это печатается.
Кропы, у которых большинство по `visible` = "не видно", пропускаются (как в eval.score_methods).
Гендер: колонка `gender` (male / female / unknown) появится после T54; пока её нет, поле просто пустое.
Ручное решение по спорным кропам: --resolved файл с колонками video_id,snapshot_id,person_idx и полями
(color / type / gender); значения оттуда имеют приоритет над большинством.
"""
from __future__ import annotations

import csv
import glob
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("color", "type", "gender")
SKIP_VISIBLE = ("не видно", "not_visible")
DEFAULT_GLOBS = ("eval/gold_real/gold_people_*.csv", "eval/gold/gold_people_*.csv")


def _key(r):
    return (r["video_id"], str(r["snapshot_id"]).strip(), int(r["person_idx"]))


def _majority(values):
    """-> (значение | None, был_конфликт)."""
    vals = [v for v in values if v not in (None, "")]
    if not vals:
        return None, False
    c = Counter(vals).most_common()
    if len(c) > 1 and c[0][1] == c[1][1]:
        return None, True
    return c[0][0], False


def _read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["color"] = r.get("color") or r.get("clothing_color") or ""
        r["type"] = r.get("type") or r.get("clothing_type") or ""
    return [r for r in rows if r["color"]]  # строка без цвета = ещё не размечена


def load_consensus(globs=DEFAULT_GLOBS, resolved=None, verbose=True):
    """-> (gold: {key: {color, type, gender, visible, box_h, n_raters}}, info: dict)."""
    files = []
    for g in globs:
        files += sorted(glob.glob(g))
    per_labeler: dict = defaultdict(list)  # labeler -> [(path, rows)]
    for p in files:
        rows = _read(p)
        if not rows:
            continue
        for lab in {r.get("labeler", "").strip().lower() for r in rows}:
            per_labeler[lab].append((p, [r for r in rows if r.get("labeler", "").strip().lower() == lab]))
    chosen, skipped = {}, []
    for lab, lst in per_labeler.items():
        lst.sort(key=lambda t: -len(t[1]))
        chosen[lab] = lst[0]
        skipped += [(lab, p, len(rs)) for p, rs in lst[1:]]
    if verbose:
        for lab, (p, rs) in sorted(chosen.items()):
            print(f"  эталон: {lab:10s} {len(rs):4d} строк  {p}")
        for lab, p, n in skipped:
            print(f"  ! {lab}: файл {p} ({n} строк) пропущен: взят файл с большим числом строк")

    groups: dict = defaultdict(list)
    for lab, (_, rs) in chosen.items():
        for r in rs:
            groups[_key(r)].append(r)

    over = {}
    if resolved:
        for r in _read_resolved(resolved):
            over[_key(r)] = r

    gold, conflicts, not_visible = {}, Counter(), 0
    for k, rows in groups.items():
        vis, _ = _majority([r.get("visible") for r in rows])
        if vis in SKIP_VISIBLE:
            not_visible += 1
            continue
        rec = {"visible": vis, "n_raters": len(rows)}
        h = [float(r["box_h"]) for r in rows if r.get("box_h") not in (None, "")]
        rec["box_h"] = h[0] if h else None
        for f in FIELDS:
            v, conf = _majority([r.get(f) for r in rows])
            if k in over and over[k].get(f):
                v, conf = over[k][f], False
            rec[f] = v
            if conf:
                conflicts[f] += 1
        gold[k] = rec
    info = {"labelers": sorted(chosen), "n_crops": len(gold), "not_visible_skipped": not_visible,
            "conflicts": dict(conflicts), "files_skipped": skipped}
    if verbose:
        print(f"  эталон: {len(gold)} кропов, спорных (ничья) {dict(conflicts)}, 'не видно' пропущено {not_visible}")
    return gold, info


def _read_resolved(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
