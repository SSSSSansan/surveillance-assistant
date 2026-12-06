"""Данные для классификатора (без torch): словари, выборки, псевдо-метки, веса классов.

Словари берутся из vlm/describers/base.py (то же, что у VLM и методов M1/M2), гендер добавлен здесь.

Псевдо-метки от Сании (T53) - CSV, один файл:
    video_id,snapshot_id,person_idx,color,type,gender,color_agree,type_agree,gender_agree
Обязательные: ключ + хотя бы одно из color / type / gender. Колонки *_agree (1/0, true/false) необязательные: если есть,
метка атрибута используется только где agree = 1; если нет - берутся все непустые значения (тогда в файле должны быть
ТОЛЬКО согласные кропы, как договорено в разделе 4 плана). Пустое значение = метки по этому атрибуту нет (не обучаем).
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

from vlm.describers.base import COLORS, TYPES

GENDERS = ("male", "female", "unknown")
VOCAB = {"color": list(COLORS), "type": list(TYPES), "gender": list(GENDERS)}
ATTRS = ("color", "type", "gender")


def key_of(c):
    return (c["video_id"], str(c["snapshot_id"]).strip(), int(c["person_idx"]))


def load_index(patterns, kept_only=True):
    """crops_index.json (маски можно) -> список кропов; повторы по ключу отбрасываются."""
    items, seen = [], set()
    for pat in ([patterns] if isinstance(patterns, str) else patterns):
        hits = sorted(glob.glob(pat)) or [pat]
        for p in hits:
            for c in json.loads(Path(p).read_text(encoding="utf-8")):
                k = key_of(c)
                if (c.get("kept") or not kept_only) and k not in seen:
                    seen.add(k)
                    items.append(c)
    return items


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "да", "y")


def load_pseudo(path):
    """-> {key: {attr: label}} только для согласных меток и значений из словаря."""
    out, bad = {}, 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = set(rd.fieldnames or [])
        for r in rd:
            lab = {}
            for a in ATTRS:
                v = (r.get(a) or "").strip()
                if not v:
                    continue
                if f"{a}_agree" in cols and not _truthy(r.get(f"{a}_agree")):
                    continue
                if v not in VOCAB[a]:
                    bad += 1
                    continue
                lab[a] = v
            if lab:
                out[(r["video_id"], str(r["snapshot_id"]).strip(), int(r["person_idx"]))] = lab
    if bad:
        print(f"  ! псевдо-меток со значением вне словаря пропущено: {bad}")
    return out


def build_samples(items, labels, attrs, videos=None, gold=False):
    """items: кропы; labels: {key: {attr: значение}}. -> список {item, y: {attr: индекс}}; кроп берётся, если есть
    метка хотя бы по одному атрибуту из attrs. videos: оставить только эти video_id."""
    out = []
    for c in items:
        if videos is not None and c["video_id"] not in videos:
            continue
        lab = labels.get(key_of(c))
        if not lab:
            continue
        y = {a: VOCAB[a].index(lab[a]) for a in attrs if lab.get(a) in VOCAB[a]}
        if y:
            out.append({"item": c, "y": y})
    return out


def gold_to_labels(gold):
    """Результат ml.gold.load_consensus -> {key: {attr: значение}} (None-поля пропускаем)."""
    return {k: {a: v[a] for a in ATTRS if v.get(a)} for k, v in gold.items()}


def class_weights(samples, attr, mode="none"):
    """none | inv | sqrt_inv. Вес класса, которого в обучении нет, = 0 (его нечему учить)."""
    n = len(VOCAB[attr])
    cnt = [0] * n
    for s in samples:
        if attr in s["y"]:
            cnt[s["y"][attr]] += 1
    tot = sum(cnt)
    if mode == "none" or tot == 0:
        return [1.0] * n
    pw = 1.0 if mode == "inv" else 0.5
    w = [(tot / (n * c)) ** pw if c else 0.0 for c in cnt]
    m = sum(w[i] * cnt[i] for i in range(n)) / tot  # нормировка: средний вес на пример = 1
    return [x / m for x in w]


def label_stats(samples, attr):
    cnt = {}
    for s in samples:
        if attr in s["y"]:
            c = VOCAB[attr][s["y"][attr]]
            cnt[c] = cnt.get(c, 0) + 1
    return dict(sorted(cnt.items(), key=lambda kv: -kv[1]))
