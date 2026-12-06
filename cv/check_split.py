"""T57. Проверка "пересечение train и test пусто" (раздел 4 плана, правила 1-3).

    python -m cv.check_split --split data/train/split.json \
        --train-index data/train/train_crops_index.json \
        --test-index data/video1/crops/video1_crops_index.json data/video2/crops/video2_crops_index.json

Проверяет:
  1. ни один video_id не лежит одновременно в train / val / test;
  2. ни один кроп (video_id, snapshot_id, person_idx) не лежит одновременно в обучающих и тестовых индексах;
  3. ни одна КАЛЕНДАРНАЯ ДАТА test не встречается в train / val (строже, чем просили: одно и то же утро в
     коридоре даёт почти одинаковые кадры; отключается --allow-same-date, если даты не хватает).
Код возврата 0 = всё чисто, 1 = есть проблемы (печатаются). Эту же функцию вызывает ml.train перед обучением.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path


def date_of(video_id: str) -> str:
    """'2018-03-15.15-00-00.15-05-00.school.G421.r13' -> '2018-03-15'."""
    return str(video_id).split(".")[0]


def check_leakage(train_videos, val_videos, test_videos, train_keys=(), test_keys=(),
                  allow_same_date=False) -> list:
    """-> список строк-проблем (пустой = чисто)."""
    tr, va, te = set(train_videos), set(val_videos), set(test_videos)
    problems = []
    for name, a, b in (("train", tr, te), ("val", va, te), ("train", tr, va)):
        both = a & b
        if both:
            problems.append(f"video_id одновременно в {name} и в {'test' if b is te else 'val'}: {sorted(both)[:3]}")
    if not allow_same_date:
        dte = {date_of(v) for v in te}
        for name, s in (("train", tr), ("val", va)):
            bad = sorted({v for v in s if date_of(v) in dte})
            if bad:
                problems.append(f"дата test совпадает с датой в {name}: {bad[:3]} (разные клипы одного дня похожи; "
                                f"--allow-same-date, если выбора нет)")
    both_keys = set(train_keys) & set(test_keys)
    if both_keys:
        problems.append(f"{len(both_keys)} кропов одновременно в обучении и в тесте, например {sorted(both_keys)[:2]}")
    return problems


def keys_of(items, only_kept=True):
    return {(c["video_id"], c["snapshot_id"], c["person_idx"]) for c in items if (c.get("kept") or not only_kept)}


def _load_many(patterns, what):
    """-> (кропы, список проблем). Индекс, которого нет на диске, - ошибка, а не 'ноль кропов': иначе проверка пересечения
    по кропам молча превращается в пустую."""
    items, problems = [], []
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if not hits:
            problems.append(f"{what}: файл не найден: {pat} (data/ не коммитится: индекс должен лежать у тебя на диске)")
        for p in hits:
            part = json.loads(Path(p).read_text(encoding="utf-8"))
            if not keys_of(part):
                problems.append(f"{what}: в {p} нет ни одного kept-кропа")
            items += part
    return items, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train-dir", help="папка запуска build_train_set (data/train_v2): split.json и train_crops_index.json берутся оттуда")
    ap.add_argument("--split", help="split.json: {train: [...], val: [...], test: [...]}")
    ap.add_argument("--train-index", nargs="+", default=[])
    ap.add_argument("--test-index", nargs="+", default=[])
    ap.add_argument("--allow-same-date", action="store_true")
    a = ap.parse_args()
    if a.train_dir:
        a.split = a.split or str(Path(a.train_dir) / "split.json")
        a.train_index = a.train_index or [str(Path(a.train_dir) / "train_crops_index.json")]
    if not a.split:
        raise SystemExit("нужен --split или --train-dir")
    sp = json.loads(Path(a.split).read_text(encoding="utf-8"))
    tr_items, p1 = _load_many(a.train_index, "train-index")
    te_items, p2 = _load_many(a.test_index, "test-index")
    problems = p1 + p2 + check_leakage(sp["train"], sp.get("val", []), sp["test"], keys_of(tr_items), keys_of(te_items),
                             a.allow_same_date)
    print(f"train: {len(sp['train'])} видео, val: {len(sp.get('val', []))}, test: {len(sp['test'])}; "
          f"кропов в обучающих индексах {len(keys_of(tr_items))}, в тестовых {len(keys_of(te_items))}")
    if problems:
        print("УТЕЧКА / НАРУШЕНИЕ:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("OK: пересечение train / val / test пусто")


if __name__ == "__main__":
    main()
