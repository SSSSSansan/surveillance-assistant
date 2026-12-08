"""Конвертер псевдо-меток train_v2 в формат классификатора (ml/data.py: load_pseudo), с проверкой утечки.

    python -m vlm.export_pseudo_for_ml --in data/pseudo_labels/train_v2/pseudo_labels_train.csv \
        --index data/train_v2/train_crops_index.json --split data/train_v2/split.json \
        --out data/train_v2/pseudo_labels.csv

Формат выхода (то, что читает ml.train через --pseudo, по умолчанию <train-dir>/pseudo_labels.csv):
    video_id,snapshot_id,person_idx,color,type,gender,color_agree,type_agree,gender_agree,crop_id,split,source
Пустое значение + agree=0 = метки по этому полю нет (кроп по этому полю не учится). Лишние колонки (crop_id, split, source) loader игнорирует.

Режимы (--mode):
  agreed        (по умолчанию) поле берётся, если V2 и V3 согласны именно по этому полю; остальные поля того же кропа пустые.
  all_agreed    кроп берётся, только если согласны ВСЕ три поля (меньше данных, чище метки).
  reviewed      только метки, которые проверили люди (--reviewed: CSV страницы eval.pseudo_review), значение человека, без псевдо-меток.
  agreed+reviewed  как agreed, но где человек проверил поле, берётся значение человека (оно перекрывает псевдо-метку; для кропа, где
                модели расходились, значение человека добавляет метку). Применимо, когда будет разметка (сейчас её нет).
--drop color:brown type:vest ...  убрать классы из обучения (решение за руководителем, по таблице eval.pseudo_review evaluate).
Что не входит в словарь классификатора (ml.data.VOCAB), в файл не попадает и считается в сводке (например color=other у человека).

Защита от утечки (выход 1, файл НЕ пишется): кропы выхода обязаны быть в индексе обучения (kept), их видео в split.train/val и не в test;
видео тестовых индексов MEVA (video1, video2) и split.test не пересекаются с выходом ни по video_id, ни по дате (cv.check_split);
dataset только meva; --bytes-check: ещё и совпадение содержимого кропов (md5) с кропами MEVA-теста.
КБТУ (data/kbtu, kbtu_crops_index.json) НЕ читается: защита от КБТУ = только dataset == meva в наших файлах и совпадение video_id с MEVA-форматом.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.check_split import check_leakage, keys_of  # noqa: E402
from ml.data import ATTRS, VOCAB  # noqa: E402

MEVA_VID = re.compile(r"^\d{4}-\d{2}-\d{2}\.\d{2}-\d{2}-\d{2}\.\d{2}-\d{2}-\d{2}\.school\.G421\.r13$")
OUT_COLS = ["video_id", "snapshot_id", "person_idx", "color", "type", "gender", "color_agree", "type_agree", "gender_agree",
            "crop_id", "split", "source"]
MODES = ("agreed", "all_agreed", "reviewed", "agreed+reviewed")
DEFAULT_TEST = ["data/video1/crops/*crops_index.json", "data/video2/crops/*crops_index.json"]


class InputError(Exception):
    pass


def key3(r):
    return (r["video_id"], str(r["snapshot_id"]).strip(), int(r["person_idx"]))


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "да", "y")


def load_json_index(patterns):
    items = []
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if not hits:
            raise InputError(f"нет индекса {pat}")
        for p in hits:
            items += json.loads(Path(p).read_text(encoding="utf-8"))
    return items


def load_human(paths):
    """CSV страницы eval.pseudo_review (несколько разметчиков) -> {key: {поле: значение человека}}; поле принимается, если проверено
    (checked=1, все три поля заполнены) и есть единое мнение (один проверяющий или строгое большинство >= 2). type=other + type_note из
    словаря -> тип из примечания (vest, dress, uniform)."""
    from eval.pseudo_review import majority
    by = {}
    for p in sorted(p for g in paths for p in glob.glob(g)):
        for r in read_csv(p):
            if not truthy(r.get("checked", "")) or not all((r.get(a) or "").strip() for a in ATTRS):
                continue
            t = (r.get("type") or "").strip()
            note = (r.get("type_note") or "").strip().lower()
            if t == "other" and note in VOCAB["type"] and note != "other":
                t = note
            by.setdefault(key3(r), []).append({"color": r["color"].strip(), "type": t, "gender": r["gender"].strip()})
    out = {}
    for k, rs in by.items():
        out[k] = {a: majority([x[a] for x in rs]) for a in ATTRS}
    return out


def convert(rows, mode="agreed", human=None, drop=()):
    """rows: строки нашего pseudo_labels_train.csv. -> (строки выхода, сводка). Пустое значение + agree=0, если метки нет."""
    drop = {tuple(d.split(":", 1)) for d in drop}
    stat = Counter()
    out = []
    hk = human or {}
    for r in rows:
        lab = {}
        src = {}
        all3 = all(truthy(r.get(f"{a}_agreed")) for a in ATTRS)
        for a in ATTRS:
            v = ""
            if mode in ("agreed", "all_agreed", "agreed+reviewed") and truthy(r.get(f"{a}_agreed")) and (mode != "all_agreed" or all3):
                v, s = (r.get(a) or "").strip(), "pseudo"
            if mode in ("reviewed", "agreed+reviewed"):
                hv = hk.get(key3(r), {}).get(a)
                if hv:
                    v, s = hv, "human"
            if not v:
                continue
            if v not in VOCAB[a]:
                stat[f"вне словаря {a}={v}"] += 1
                continue
            if (a, v) in drop:
                stat[f"убрано --drop {a}:{v}"] += 1
                continue
            lab[a], src[a] = v, s
        if not lab:
            stat["кропов без меток"] += 1
            continue
        out.append({"video_id": r["video_id"], "snapshot_id": str(r["snapshot_id"]).strip(), "person_idx": int(r["person_idx"]),
                    **{a: lab.get(a, "") for a in ATTRS}, **{f"{a}_agree": int(a in lab) for a in ATTRS},
                    "crop_id": r.get("crop_id", ""), "split": r.get("split", ""),
                    "source": "+".join(sorted(set(src.values())))})
        for a in lab:
            stat[f"{a}:{src[a]}"] += 1
    return out, stat


def file_md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_all(out_rows, in_rows, train_items, split, test_items, bytes_check=False):
    """-> список проблем (пусто = чисто)."""
    prob = []
    tr, va = set(split.get("train", [])), set(split.get("val", []))
    test_vids = {c["video_id"] for c in test_items} | set(split.get("test", []))
    kept = {(c["video_id"], str(c["snapshot_id"]).strip(), int(c["person_idx"])) for c in train_items if c.get("kept")}
    keys = {key3(r) for r in out_rows}
    vids = {r["video_id"] for r in out_rows}
    miss = keys - kept
    if miss:
        prob.append(f"{len(miss)} меток без кропа в индексе обучения (kept), например {sorted(miss)[:2]}")
    out_of_split = vids - tr - va
    if out_of_split:
        prob.append(f"видео не из split.train/val: {sorted(out_of_split)[:3]}")
    bad_split = {(r["video_id"], r["split"]) for r in out_rows if r["split"] and ((r["video_id"] in tr) != (r["split"] == "train"))}
    if bad_split:
        prob.append(f"колонка split не совпадает со split.json: {sorted(bad_split)[:2]}")
    ds = Counter(r.get("dataset", "meva") for r in in_rows)
    if set(ds) - {"meva"}:
        prob.append(f"в файле меток dataset не только meva: {dict(ds)} (КБТУ в обучение не идёт)")
    nonmeva = [v for v in vids if not MEVA_VID.match(v)]
    if nonmeva:
        prob.append(f"video_id не в формате MEVA G421 (КБТУ?): {nonmeva[:3]}")
    prob += check_leakage(sorted(vids & tr), sorted(vids & va), sorted(test_vids),
                          keys_of([c for c in train_items if c["video_id"] in vids]), keys_of(test_items))
    if bytes_check:
        tm = {}
        for c in test_items:
            if c.get("kept") and c.get("full_path") and Path(c["full_path"].replace("\\", "/")).is_file():
                tm[file_md5(c["full_path"].replace("\\", "/"))] = c["crop_id"]
        dup = [c["crop_id"] for c in train_items
               if c.get("kept") and key3(c) in keys and Path(c["full_path"]).is_file() and file_md5(c["full_path"]) in tm]
        if dup:
            prob.append(f"{len(dup)} кропов обучения совпадают по содержимому с кропами MEVA-теста: {dup[:3]}")
    return prob


def write_out(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, OUT_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summary(out_rows, stat, mode):
    lines = [f"режим {mode}: кропов с метками {len(out_rows)}; по сплитам {dict(Counter(r['split'] for r in out_rows))}"]
    for a in ATTRS:
        c = Counter(r[a] for r in out_rows if r[a])
        lines.append(f"  {a}: {sum(c.values())} меток; " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    lines.append("  причины пропуска/источники: " + ", ".join(f"{k}={v}" for k, v in sorted(stat.items())))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="data/pseudo_labels/train_v2/pseudo_labels_train.csv")
    ap.add_argument("--out", default="data/train_v2/pseudo_labels.csv")
    ap.add_argument("--index", default="data/train_v2/train_crops_index.json")
    ap.add_argument("--split", default="data/train_v2/split.json")
    ap.add_argument("--test-index", nargs="+", default=DEFAULT_TEST)
    ap.add_argument("--mode", choices=MODES, default="agreed")
    ap.add_argument("--reviewed", nargs="*", default=[], help="CSV страницы eval.pseudo_review (маски можно)")
    ap.add_argument("--drop", nargs="*", default=[], help="поле:класс, например color:brown type:vest")
    ap.add_argument("--bytes-check", action="store_true", help="сравнить md5 кропов обучения и MEVA-теста")
    a = ap.parse_args(argv)
    try:
        in_rows = read_csv(a.inp)
        if not in_rows:
            raise InputError(f"{a.inp} пуст")
        need = {"video_id", "snapshot_id", "person_idx", "color", "type", "gender", "color_agreed", "type_agreed", "gender_agreed"}
        if need - set(in_rows[0]):
            raise InputError(f"в {a.inp} нет колонок {sorted(need - set(in_rows[0]))}")
        for d in a.drop:
            f_, _, c_ = d.partition(":")
            if f_ not in ATTRS or c_ not in VOCAB[f_]:
                raise InputError(f"--drop {d}: поле из {ATTRS} и класс из словаря ml.data.VOCAB")
        human = None
        if a.mode in ("reviewed", "agreed+reviewed"):
            human = load_human(a.reviewed)
            if not human:
                raise InputError("режим с ручной проверкой: нет ни одной проверенной строки в --reviewed (разметки ещё нет?)")
        train_items = json.loads(Path(a.index).read_text(encoding="utf-8"))
        split = json.loads(Path(a.split).read_text(encoding="utf-8"))
        test_items = load_json_index(a.test_index)
        out_rows, stat = convert(in_rows, a.mode, human, a.drop)
        prob = check_all(out_rows, in_rows, train_items, split, test_items, a.bytes_check)
    except InputError as ex:
        print(f"Ошибка: {ex}", file=sys.stderr)
        return 2
    print(summary(out_rows, stat, a.mode))
    if prob:
        print("УТЕЧКА / НЕСОВПАДЕНИЕ, ФАЙЛ НЕ ЗАПИСАН:\n  - " + "\n  - ".join(prob), file=sys.stderr)
        return 1
    write_out(a.out, out_rows)
    print(f"проверка утечки: OK (тест: {len({c['video_id'] for c in test_items})} видео MEVA, split.test {split.get('test')})\nзаписано: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
