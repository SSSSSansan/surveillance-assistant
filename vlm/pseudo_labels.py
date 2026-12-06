"""T53. Псевдо-метки двумя VLM: оставляем кропы, где обе модели согласны, остальные идут в очередь ручной проверки (T59).

Сами модели гоняет vlm/run_predictions.py (по одной на общем сервере, перед запуском bash vlm/server/check_gpu.sh,
после — остановка vLLM): сначала V2 промпт A, потом V3 промпт A, каждая даёт плоский файл predictions
(server_runs*/flat/pred_clothing_<модель>_R1_A.jsonl). Этот скрипт их только сводит и проверяет. GPU ему не нужен.

1) Проверка входа и утечки (до любых прогонов и перед обучением):
    python -m vlm.pseudo_labels check --crops-index "<папка>/*/*_crops_index.json" \
        [--splits splits.json] [--test-videos id1 id2 ...] [--kbtu-test-index kbtu_crops_index.json]
   Падает (код 1), если: video_id обучения есть среди тестовых (MEVA-тест = video_id из eval/gold_real/gold_people_*.csv
   плюс --test-videos / --kbtu-test-index), списки train/val/test в --splits пересекаются, один crop_id встречается дважды
   в одном видео. Предупреждает, если обучающее видео снято в тот же день, что тестовое.
   --splits: JSON {"train": [video_id, ...], "val": [...], "test": [...]} или CSV video_id,split.

2) Сведение двух прогонов:
    python -m vlm.pseudo_labels merge --preds-a pred_v2_A.jsonl --preds-b pred_v3_A.jsonl \
        --crops-index "<папка>/*/*_crops_index.json" --out-dir <папка вывода> [--agree-on color,type] [--dry-run]
        [--runs-jsonl runs.jsonl] [--gold-consensus eval/results/consensus/people_consensus.csv]
   Вход: два плоских файла (формат vlm/run_predictions.py: video_id, snapshot_id, person_idx, crop_id, color, type,
   [gender], sec, status, method, prompt_variant, box_h) и индексы кропов Арай (crop_id, video_id, snapshot_id,
   person_idx, kept, box_h; флаги flags_* и flag_* (T58), hard, split, dataset копируются, если есть).
   Выход в --out-dir:
     pseudo_labels.csv  кропы, где модели согласны по ВСЕМ полям из --agree-on (по умолчанию color,type):
                        crop_id, video_id, snapshot_id, person_idx, box_h, color, type, [gender], model_a, model_b
                        (+ color_agreed / type_agreed: поле согласовано, даже если кроп целиком не прошёл)
     review_queue.csv   остальные кропы с ответами обеих моделей и причиной, где не согласны больше всего — первыми
     pseudo_stats.md    сколько кропов, доля согласных (цвет, тип, оба), с/кроп каждой модели, время прогона
   Статус не ok у любой из моделей = кроп в очередь (причина status). Ответ unknown у обеих — это согласие, но
   такие кропы в pseudo_labels.csv не попадают (нечему учить): --keep-unknown их оставляет.
   Гендер: если в обоих файлах есть ключ gender (промпт E), он согласуется так же (колонка gender_agreed), в --agree-on
   его по умолчанию нет: тип у лучшей VLM верен ~59 %, гендер здесь проверяется отдельно.
   --gold-consensus: для кропов, которые есть в эталоне (MEVA-тест), считает точность согласных меток против эталона
   (оценка шума псевдо-меток; на тестовых кропах это только оценка, обучать на них нельзя).
   Утечка: если среди кропов есть video_id тестовых наборов, merge отказывается писать файлы
   (--allow-test-videos разрешает ТОЛЬКО режим --dry-run, для проверки кода на 303 кропах MEVA-тест).
Приватность: в выходные файлы идут id и атрибуты, без путей к картинкам и без описаний (description).
"""
import argparse
import csv
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

FIELDS_ALL = ("color", "type", "gender")
LEAK, OK = "утечка", "ок"


# ------------------------------------------------------------------ чтение ---
def expand(paths) -> list:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out = []
    for p in paths or []:
        hit = sorted(glob.glob(str(p)))
        out += hit if hit else [str(p)]
    return out


def read_index(paths) -> list:
    """Индексы кропов Арай -> список записей; запись без kept считается kept=true."""
    items = []
    for one in expand(paths):
        data = json.loads(Path(one).read_text(encoding="utf-8"))
        data = data.get("crops", []) if isinstance(data, dict) else data
        for it in data:
            if "snapshot_id" in it and "person_idx" in it:
                items.append({**it, "_index_file": one})
    return items


def crop_key(r) -> tuple:
    return (r["video_id"], str(r["snapshot_id"]).strip(), int(r["person_idx"]))


def read_flat(path) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out[crop_key(r)] = r
    return out


def test_video_ids(gold_glob="eval/gold_real/gold_people_*.csv", extra=(), kbtu_index=None) -> set:
    """MEVA-тест = video_id в разметке gold_real; КБТУ-тест = video_id из его индекса кропов; плюс явный список."""
    ids = set(extra or [])
    for one in expand(gold_glob):
        if Path(one).is_file():
            with open(one, newline="", encoding="utf-8-sig") as f:
                ids |= {r["video_id"] for r in csv.DictReader(f) if r.get("video_id")}
    if kbtu_index:
        ids |= {it["video_id"] for it in read_index(kbtu_index) if it.get("video_id")}
    return ids


def read_splits(path) -> dict:
    p = Path(path)
    if p.suffix.lower() == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        return {k: set(v) for k, v in d.items()}
    out = {}
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["split"], set()).add(r["video_id"])
    return out


def day_of(video_id: str) -> str:
    m = re.match(r"(\d{4}-\d{2}-\d{2})\.", video_id)
    return m.group(1) if m else ""


# ------------------------------------------------------------------ check ---
def check(items: list, test_ids: set, splits: dict = None) -> dict:
    """-> {"errors": [...], "warnings": [...], "stats": {...}}; пустой errors = можно обучать."""
    errors, warnings = [], []
    kept = [it for it in items if it.get("kept") is not False]
    vids = {it["video_id"] for it in kept if it.get("video_id")}
    leak = sorted(vids & test_ids)
    if leak:
        errors.append(f"{LEAK}: video_id обучения есть среди тестовых: {leak}")
    dup = [k for k, n in Counter((it.get("video_id"), it.get("crop_id")) for it in items if it.get("crop_id")).items() if n > 1]
    if dup:
        errors.append(f"дубли crop_id внутри видео: {len(dup)} (например {dup[0]})")
    dupk = [k for k, n in Counter(crop_key(it) for it in kept if it.get("video_id")).items() if n > 1]
    if dupk:
        errors.append(f"дубли (video_id, snapshot_id, person_idx): {len(dupk)} (например {dupk[0]})")
    test_days = {day_of(v) for v in test_ids if day_of(v)}
    same_day = sorted({v for v in vids if day_of(v) in test_days} - set(leak))
    if same_day:
        warnings.append(f"обучающие видео снято в тот же день, что тестовое (люди могут повторяться): {same_day}")
    if splits:
        names = sorted(splits)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = splits[a] & splits[b]
                if both:
                    errors.append(f"в splits пересекаются {a} и {b}: {sorted(both)}")
        if "train" in splits and splits["train"] & test_ids:
            errors.append(f"{LEAK}: в splits.train есть тестовые video_id: {sorted(splits['train'] & test_ids)}")
        extra = vids - set().union(*splits.values())
        if extra:
            warnings.append(f"видео из индекса нет ни в одном списке splits: {sorted(extra)}")
    stats = {"crops_total": len(items), "crops_kept": len(kept), "videos": len(vids),
             "dropped_not_kept": len(items) - len(kept)}
    return {"errors": errors, "warnings": warnings, "stats": stats}


# ------------------------------------------------------------------- merge ---
def field_value(row, field):
    if row is None or row.get("status") != "ok":
        return None
    v = row.get(field)
    return v if v not in ("", None) else None


def merge(preds_a: dict, preds_b: dict, items: list, agree_on=("color", "type"), keep_unknown=False) -> dict:
    """-> {"agreed": [...], "review": [...], "stats": {...}}. Кроп берётся из индекса (kept) и из обоих файлов."""
    kept = {crop_key(it): it for it in items if it.get("kept") is not False and it.get("video_id")}
    has_gender = any("gender" in r for r in preds_a.values()) and any("gender" in r for r in preds_b.values())
    fields = [f for f in FIELDS_ALL if f != "gender" or has_gender]
    agreed, review = [], []
    cnt = Counter()
    for key in sorted(kept):
        it, a, b = kept[key], preds_a.get(key), preds_b.get(key)
        base = {"crop_id": it.get("crop_id", ""), "video_id": key[0], "snapshot_id": key[1], "person_idx": key[2],
                "box_h": it.get("box_h", ""),
                **{k: it[k] for k in sorted(it) if k.startswith(("flags_", "flag_")) or k in ("hard", "split", "dataset")}}
        va = {f: field_value(a, f) for f in fields}
        vb = {f: field_value(b, f) for f in fields}
        same = {f: (va[f] is not None and va[f] == vb[f]) for f in fields}
        for f in fields:
            cnt[f"{f}_agree"] += same[f]
        reasons = []
        if a is None or b is None:
            reasons.append("нет ответа модели " + ("A" if a is None else "B"))
        else:
            for tag, r in (("A", a), ("B", b)):
                if r.get("status") != "ok":
                    reasons.append(f"status {tag}={r.get('status')}")
        reasons += [f"{f}: {va[f]} vs {vb[f]}" for f in agree_on if not same[f] and not reasons]
        all_same = all(same[f] for f in agree_on)
        all_unknown = all(va[f] == "unknown" for f in agree_on if va[f] is not None) and all_same
        row = {**base, **{f"{f}_agreed": (va[f] if same[f] else "") for f in fields}}
        if all_same and (keep_unknown or not all_unknown):
            agreed.append({**row, **{f: (va[f] if same[f] else "") for f in fields},
                           "model_a": (a or {}).get("method", ""), "model_b": (b or {}).get("method", "")})
        else:
            if all_same and all_unknown:
                reasons.append("обе модели ответили unknown")
            review.append({**base, **{f"{f}_a": va[f] or "" for f in fields}, **{f"{f}_b": vb[f] or "" for f in fields},
                           "n_disagree": sum(1 for f in agree_on if not same[f]), "reason": "; ".join(reasons)})
    review.sort(key=lambda r: (-r["n_disagree"], r["video_id"], r["snapshot_id"], r["person_idx"]))
    n = len(kept)
    stats = {"n_crops": n, "n_agreed": len(agreed), "n_review": len(review), "fields": fields,
             "agree_on": list(agree_on), "share_agreed": len(agreed) / n if n else float("nan"),
             **{f"share_{f}_agree": cnt[f"{f}_agree"] / n if n else float("nan") for f in fields},
             "n_without_answer": sum(1 for k in kept if k not in preds_a or k not in preds_b),
             "n_preds_not_in_index": len((set(preds_a) | set(preds_b)) - set(kept))}
    return {"agreed": agreed, "review": review, "stats": stats}


def accuracy_vs_consensus(agreed: list, consensus_csv, fields=("color", "type")) -> dict:
    """Точность согласных меток против эталона-большинства на тех кропах, что есть в эталоне. -> {field: (k, n)}."""
    gold = {}
    with open(consensus_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold[(r["video_id"], r["snapshot_id"], int(r["person_idx"]))] = r
    out = {}
    for fld in fields:
        pairs = [(a[fld], gold[crop_key(a)].get(f"{fld}_final")) for a in agreed
                 if crop_key(a) in gold and a.get(fld) and gold[crop_key(a)].get(f"{fld}_final")]
        out[fld] = (sum(1 for p, g in pairs if p == g), len(pairs))
    return out


def timing(preds: dict, runs_jsonl=None) -> dict:
    secs = [r["sec"] for r in preds.values() if r.get("sec") is not None and r.get("status") == "ok"]
    first = next(iter(preds.values()), {})
    out = {"method": first.get("method"), "variant": first.get("prompt_variant"), "n_ok": len(secs),
           "mean_sec": sum(secs) / len(secs) if secs else float("nan")}
    if runs_jsonl and Path(runs_jsonl).is_file():
        runs = {}
        for line in open(runs_jsonl, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("method") == out["method"] and r.get("prompt_variant") == out["variant"] and r.get("mode") == "crop":
                    runs[r["run_id"]] = r  # по строке на видео: duration_sec у них общий
        if runs:
            last = max(runs.values(), key=lambda r: r.get("started_at") or "")
            out.update(run_id=last["run_id"], started_at=last.get("started_at"), duration_sec=last.get("duration_sec"),
                       workers=(last.get("params") or {}).get("workers"))
    return out


def stats_md(res: dict, ta: dict, tb: dict, acc: dict = None, note: str = "") -> str:
    s = res["stats"]
    pct = lambda v: "n/a" if v != v else f"{v * 100:.1f} %"  # noqa: E731
    rows = [["кропов (kept) в индексе", s["n_crops"]], ["оба ответили и согласны по " + "+".join(s["agree_on"]),
            f"{s['n_agreed']} ({pct(s['share_agreed'])})"], ["в очередь проверки (T59)", s["n_review"]]]
    rows += [[f"доля согласных по {f}", pct(s[f"share_{f}_agree"])] for f in s["fields"]]
    rows += [["кропов без ответа одной из моделей", s["n_without_answer"]],
             ["ответов вне индекса (kept)", s["n_preds_not_in_index"]]]
    parts = ["# Псевдо-метки двумя VLM", "", note, "", "| показатель | значение |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    parts += ["", "## Время", "", "| модель | промпт | ответов ok | с/кроп (среднее по запросу) | прогон (run_id) | длительность, с | параллельных запросов |",
              "|---|---|---|---|---|---|---|"]
    for t in (ta, tb):
        parts.append(f"| {t['method']} | {t['variant']} | {t['n_ok']} | {t['mean_sec']:.2f} | {t.get('run_id', '—')} | "
                     f"{t.get('duration_sec', '—')} | {t.get('workers', '—')} |")
    if acc:
        parts += ["", "## Точность согласных меток против эталона-большинства (только кропы, что есть в эталоне)", "",
                  "| поле | верно / всего | accuracy |", "|---|---|---|"]
        parts += [f"| {f} | {k} / {n} | {pct(k / n) if n else 'n/a'} |" for f, (k, n) in acc.items()]
    return "\n".join(parts) + "\n"


def write_rows(path, rows: list, header=None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    header = header or (list(rows[0].keys()) if rows else ["crop_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def cmd_check(a) -> int:
    items = read_index(a.crops_index)
    if not items:
        print("в индексах кропов нет записей", file=sys.stderr)
        return 1
    test = test_video_ids(a.gold, a.test_videos, a.kbtu_test_index)
    res = check(items, test, read_splits(a.splits) if a.splits else None)
    print(f"индекс: {res['stats']}; тестовых video_id: {len(test)}")
    for w in res["warnings"]:
        print("WARN:", w)
    for e in res["errors"]:
        print("ОШИБКА:", e)
    print("ИТОГ:", "можно использовать" if not res["errors"] else "НЕЛЬЗЯ: исправь ошибки выше")
    return 1 if res["errors"] else 0


def cmd_merge(a) -> int:
    items = read_index(a.crops_index)
    if not items:
        print("в индексах кропов нет записей", file=sys.stderr)
        return 1
    test = test_video_ids(a.gold, a.test_videos, a.kbtu_test_index)
    chk = check(items, test)
    leak = [e for e in chk["errors"] if e.startswith(LEAK)]
    if leak and not (a.allow_test_videos and a.dry_run):
        for e in leak:
            print("ОШИБКА:", e, file=sys.stderr)
        print("Отказываюсь писать псевдо-метки: тестовые видео не должны попадать в обучение.", file=sys.stderr)
        return 1
    pa, pb = read_flat(a.preds_a), read_flat(a.preds_b)
    res = merge(pa, pb, items, tuple(x for x in a.agree_on.split(",") if x), a.keep_unknown)
    acc = accuracy_vs_consensus(res["agreed"], a.gold_consensus) if a.gold_consensus else None
    note = ("> **Прогон на тестовых кропах (--dry-run --allow-test-videos): это проверка кода и оценка шума, "
            "файлы не пишутся, обучать на этих кропах нельзя.**" if leak else "")
    md = stats_md(res, timing(pa, a.runs_jsonl), timing(pb, a.runs_jsonl), acc, note)
    print(md)
    if a.dry_run:
        print("--dry-run: файлы не записаны")
        return 0
    out = Path(a.out_dir)
    write_rows(out / "pseudo_labels.csv", res["agreed"], header=(
        ["crop_id", "video_id", "snapshot_id", "person_idx", "box_h"]
        + sorted({k for r in res["agreed"] for k in r if k.startswith(("flags_", "flag_")) or k in ("hard", "split", "dataset")}) + list(res["stats"]["fields"])
        + [f"{f}_agreed" for f in res["stats"]["fields"]] + ["model_a", "model_b"]))
    write_rows(out / "review_queue.csv", res["review"])
    (out / "pseudo_stats.md").write_text(md, encoding="utf-8")
    print(f"записано: {out}/pseudo_labels.csv ({len(res['agreed'])}), review_queue.csv ({len(res['review'])}), pseudo_stats.md")
    return 0


# ------------------------------------------- согласие по каждому полю отдельно (train_v2: A для цвета и типа, E для гендера) ---
FLAG_KEYS = ("flag_edge", "flag_overlap", "flag_small")


def agree_one(a, b, field, keep_unknown=False):
    """-> (значение или None, причина). Согласие = обе модели ok, значения равны. unknown у обеих по цвету и типу не учит
    (нечему), по гендеру unknown — настоящий класс («по кропу не определить»)."""
    va, vb = field_value(a, field), field_value(b, field)
    if va is None or vb is None:
        return None, f"{field}: нет ответа ({'A' if va is None else 'B'})"
    if va != vb:
        return None, f"{field}: {va} vs {vb}"
    if va == "unknown" and field != "gender" and not keep_unknown:
        return None, f"{field}: оба unknown"
    return va, ""


def merge_fields(items, ct_a, ct_b, g_a, g_b, split_of=None, keep_unknown=False) -> dict:
    """Все kept-кропы -> строка с итоговыми метками по полям и флагами согласия + очередь ручной проверки.
    split_of: {video_id: split}, если в индексе нет поля split."""
    kept = {crop_key(it): it for it in items if it.get("kept") is not False and it.get("video_id")}
    rows, review = [], []
    for key in sorted(kept):
        it = kept[key]
        sp = it.get("split") or (split_of or {}).get(key[0], "")
        row = {"video_id": key[0], "crop_id": it.get("crop_id", ""), "snapshot_id": key[1], "person_idx": key[2],
               "split": sp, "dataset": it.get("dataset", ""), "box_h": it.get("box_h", ""), "hard": int(bool(it.get("hard"))),
               **{k: int(bool(it.get(k))) for k in FLAG_KEYS}}
        reasons = []
        for fld, (xa, xb) in (("color", (ct_a.get(key), ct_b.get(key))), ("type", (ct_a.get(key), ct_b.get(key))),
                              ("gender", (g_a.get(key), g_b.get(key)))):
            v, why = agree_one(xa, xb, fld, keep_unknown)
            row[fld] = v or ""
            row[f"{fld}_agreed"] = int(v is not None)
            row[f"{fld}_a"] = field_value(xa, fld) or ""
            row[f"{fld}_b"] = field_value(xb, fld) or ""
            if why:
                reasons.append(why)
        row["all_agreed"] = int(all(row[f"{f}_agreed"] for f in FIELDS_ALL))
        rows.append(row)
        if reasons:
            review.append({**{k: row[k] for k in ("video_id", "crop_id", "snapshot_id", "person_idx", "split", "hard", *FLAG_KEYS)},
                           **{f"{f}_{m}": row[f"{f}_{m}"] for f in FIELDS_ALL for m in ("a", "b")},
                           "n_disagree": sum(1 for f in FIELDS_ALL if not row[f"{f}_agreed"]), "reason": "; ".join(reasons)})
    review.sort(key=lambda r: (-r["n_disagree"], r["video_id"], r["snapshot_id"], r["person_idx"]))
    return {"rows": rows, "review": review}


def share_table(rows) -> list:
    """Доля согласных кропов по полям: в целом, по split и среди hard / не hard."""
    groups = [("всего", lambda r: True), ("train", lambda r: r["split"] == "train"), ("val", lambda r: r["split"] == "val"),
              ("hard", lambda r: r["hard"] == 1), ("не hard", lambda r: r["hard"] == 0)]
    out = []
    for name, f in groups:
        sub = [r for r in rows if f(r)]
        n = len(sub)
        out.append([name, n] + [f"{sum(r[f'{fl}_agreed'] for r in sub)} ({100 * sum(r[f'{fl}_agreed'] for r in sub) / n:.1f} %)" if n else "n/a"
                                for fl in FIELDS_ALL] + [f"{sum(r['all_agreed'] for r in sub)} ({100 * sum(r['all_agreed'] for r in sub) / n:.1f} %)" if n else "n/a"])
    return out


def class_dist(rows, field) -> list:
    c = Counter(r[field] for r in rows if r[f"{field}_agreed"])
    n = sum(c.values())
    return [[k, v, f"{100 * v / n:.1f} %"] for k, v in c.most_common()] if n else []


def load_test_gold(consensus_csv, exclude=frozenset(), skip_visible=("не видно", "not_visible")) -> dict:
    gold = {}
    with open(consensus_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["video_id"], r["snapshot_id"], int(r["person_idx"]))
            if key in exclude or r.get("visible_final") in skip_visible:
                continue
            gold[key] = r
    return gold


def test_quality(gold, ct_a, ct_b, g_a, g_b, keep_unknown=False) -> list:
    """На эталоне MEVA-теста: точность согласных меток двух моделей. -> строки по полю."""
    from eval.metrics import wilson_interval
    out = []
    for fld, (xa, xb) in (("color", (ct_a, ct_b)), ("type", (ct_a, ct_b)), ("gender", (g_a, g_b))):
        rows = [(k, g[f"{fld}_final"]) for k, g in sorted(gold.items()) if g.get(f"{fld}_final")]
        agreed = []
        for k, gv in rows:
            v, _ = agree_one(xa.get(k), xb.get(k), fld, keep_unknown)
            if v is not None:
                agreed.append((k, v, gv))
        n, ka = len(rows), sum(1 for _, v, gv in agreed if v == gv)
        lo, hi = wilson_interval(ka, len(agreed)) if agreed else (float("nan"),) * 2
        base = {}
        for nm, x in (("A", xa), ("B", xb)):
            k_ok = sum(1 for k, gv in rows if field_value(x.get(k), fld) == gv)
            base[nm] = k_ok / n if n else float("nan")
        per_class = Counter()
        tot_class = Counter()
        for _, v, gv in agreed:
            tot_class[v] += 1
            per_class[v] += (v == gv)
        out.append({"field": fld, "n_gold": n, "n_agreed": len(agreed), "k_correct": ka, "lo": lo, "hi": hi,
                    "acc_a": base["A"], "acc_b": base["B"], "per_class": {c: (per_class[c], tot_class[c]) for c in tot_class}})
    return out


def runs_table(runs_jsonl) -> list:
    """runs.jsonl -> [[метод, промпт, видео, длительность с]] по каждому прогону (run_id)."""
    runs = {}
    for line in open(runs_jsonl, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("mode") == "crop":
                d = runs.setdefault(r["run_id"], {"method": r["method"], "variant": r["prompt_variant"], "videos": 0,
                                                  "sec": r.get("duration_sec"), "started": r.get("started_at") or ""})
                d["videos"] += 1
    return sorted(runs.values(), key=lambda d: d["started"])


def fields_md(res, qual, runs, meta) -> str:
    from eval.bench_common import md_table
    rows = res["rows"]
    parts = ["# Псевдо-метки train_v2: согласие двух VLM по каждому полю", "",
             f"Кропов (kept): {len(rows)}. Цвет и тип: {meta['ct_a']} и {meta['ct_b']} (промпт A); гендер: {meta['g_a']} и {meta['g_b']} (промпт E).",
             "Согласие = обе модели ответили ok и значения равны. unknown у обеих по цвету и типу не считается согласием (нечему учить); "
             "по гендеру unknown — класс «по кропу не определить», он считается согласием.", "",
             "## Доля согласных кропов", "",
             md_table(["группа", "кропов", "цвет", "тип", "гендер", "все три"], share_table(rows)), ""]
    for fld in FIELDS_ALL:
        dist = class_dist(rows, fld)
        parts += [f"## Классы согласных меток: {fld}", "", md_table(["класс", "кропов", "доля"], dist), ""]
    parts += ["## Качество согласных меток на MEVA-тесте (303 кропа, эталон = большинство трёх разметчиков)", ""]
    if qual:
        parts += [md_table(["поле", "в эталоне", "согласны", "доля согласных", "верно из согласных", "accuracy согласных [95 % интервал]",
                            "accuracy модели A на всём эталоне", "модели B"],
                           [[q["field"], q["n_gold"], q["n_agreed"], f"{100 * q['n_agreed'] / q['n_gold']:.1f} %" if q["n_gold"] else "n/a",
                             q["k_correct"], f"{100 * q['k_correct'] / q['n_agreed']:.1f} % [{100 * q['lo']:.1f}; {100 * q['hi']:.1f}]" if q["n_agreed"] else "n/a",
                             f"{100 * q['acc_a']:.1f} %", f"{100 * q['acc_b']:.1f} %"] for q in qual]), ""]
        for q in qual:
            parts += [f"Верность по классам согласных меток ({q['field']}): " + ", ".join(
                f"{c} {k}/{n}" for c, (k, n) in sorted(q["per_class"].items(), key=lambda x: -x[1][1])) + ".", ""]
        parts += ["Ограничения: оценка на 2 видео MEVA-теста (две даты, одна камера); train_v2 другие даты, перенос не гарантирован. Эталон гендера размечен "
                  "с подсказкой VLM (эффект якоря): точность гендера завышена. Эталон типа сам шумный (каппы пар 0.56–0.62).", ""]
    else:
        parts += ["Оценка на тесте не запрашивалась.", ""]
    parts += ["## Время прогонов (runs.jsonl)", "", md_table(["метод", "промпт", "видео", "длительность, с"],
                                                          [[d["method"], d["variant"], d["videos"], d["sec"]] for d in runs]), ""]
    return "\n".join(parts) + "\n"


def cmd_fields(a) -> int:
    items = read_index(a.crops_index)
    test = test_video_ids(a.gold, a.test_videos, a.kbtu_test_index)
    splits = read_splits(a.splits) if a.splits else None
    chk = check(items, test, splits)
    for w in chk["warnings"]:
        print("WARN:", w)
    if chk["errors"]:
        for e in chk["errors"]:
            print("ОШИБКА:", e)
        print("ИТОГ: НЕЛЬЗЯ писать псевдо-метки: исправь ошибки выше")
        return 1
    split_of = {v: sp for sp, vs in (splits or {}).items() for v in vs}
    ct_a, ct_b, g_a, g_b = (read_flat(x) for x in (a.ct_a, a.ct_b, a.g_a, a.g_b))
    res = merge_fields(items, ct_a, ct_b, g_a, g_b, split_of, a.keep_unknown)
    qual = []
    if a.test_consensus:
        ex = set()
        for fx in a.exclude_file or []:
            from eval.score_methods import load_exclude
            ex |= set(load_exclude([fx]))
        gold = load_test_gold(a.test_consensus, ex)
        tp = [read_flat(x) for x in (a.test_ct_a, a.test_ct_b, a.test_g_a, a.test_g_b)]
        qual = test_quality(gold, *tp, keep_unknown=a.keep_unknown)
    name = lambda d: (next(iter(d.values()), {}) or {}).get("method", "?")  # noqa: E731
    md = fields_md(res, qual, runs_table(a.runs_jsonl) if a.runs_jsonl else [],
                   {"ct_a": name(ct_a), "ct_b": name(ct_b), "g_a": name(g_a), "g_b": name(g_b)})
    print(md)
    if a.dry_run:
        print("--dry-run: файлы не записаны")
        return 0
    out = Path(a.out_dir)
    hdr = (["video_id", "crop_id", "snapshot_id", "person_idx", "split", "dataset", "box_h", "hard", *FLAG_KEYS, "color", "type", "gender",
            "color_agreed", "type_agreed", "gender_agreed", "all_agreed"] + [f"{f}_{m}" for f in FIELDS_ALL for m in ("a", "b")])
    write_rows(out / "pseudo_labels_train.csv", res["rows"], header=hdr)
    write_rows(out / "review_queue.csv", res["review"])
    (out / "pseudo_stats.md").write_text(md, encoding="utf-8")
    print(f"записано: {out}/pseudo_labels_train.csv ({len(res['rows'])}), review_queue.csv ({len(res['review'])}), pseudo_stats.md")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--crops-index", nargs="+", required=True, help="индексы кропов обучающих видео (маски можно)")
        p.add_argument("--gold", default="eval/gold_real/gold_people_*.csv", help="разметка MEVA-теста: её video_id = тест")
        p.add_argument("--test-videos", nargs="*", default=[], help="доп. тестовые video_id")
        p.add_argument("--kbtu-test-index", nargs="*", default=None, help="индекс кропов КБТУ-теста: его video_id = тест")
        if name == "check":
            p.add_argument("--splits", help="splits.json {train,val,test: [video_id]} или CSV video_id,split")
        else:
            p.add_argument("--preds-a", required=True, help="плоский файл первой модели (V2, промпт A)")
            p.add_argument("--preds-b", required=True, help="плоский файл второй модели (V3, промпт A)")
            p.add_argument("--out-dir", required=True)
            p.add_argument("--agree-on", default="color,type")
            p.add_argument("--keep-unknown", action="store_true")
            p.add_argument("--runs-jsonl", help="runs.jsonl сервера: время прогона")
            p.add_argument("--gold-consensus", help="people_consensus.csv: точность согласных меток на кропах эталона")
            p.add_argument("--dry-run", action="store_true", help="посчитать и показать, ничего не записывать")
            p.add_argument("--allow-test-videos", action="store_true",
                           help="только вместе с --dry-run: проверка кода на кропах MEVA-теста")
    pf = sub.add_parser("fields", help="согласие по каждому полю: цвет и тип по промпту A, гендер по промпту E")
    pf.add_argument("--crops-index", nargs="+", required=True)
    pf.add_argument("--splits")
    pf.add_argument("--gold", default="eval/gold_real/gold_people_*.csv")
    pf.add_argument("--test-videos", nargs="*", default=[])
    pf.add_argument("--kbtu-test-index", nargs="*", default=None)
    pf.add_argument("--ct-a", required=True, help="V2, промпт A, train")
    pf.add_argument("--ct-b", required=True, help="V3, промпт A, train")
    pf.add_argument("--g-a", required=True, help="V2, промпт E, train")
    pf.add_argument("--g-b", required=True, help="V3, промпт E, train")
    pf.add_argument("--test-ct-a"), pf.add_argument("--test-ct-b"), pf.add_argument("--test-g-a"), pf.add_argument("--test-g-b")
    pf.add_argument("--test-consensus", help="people_consensus.csv с gender_final (eval.consensus на eval/gold_real_gender)")
    pf.add_argument("--exclude-file", nargs="*", default=[])
    pf.add_argument("--runs-jsonl")
    pf.add_argument("--keep-unknown", action="store_true")
    pf.add_argument("--out-dir", default="data/pseudo_labels/train_v2", help="локальная папка под .gitignore (data/*)")
    pf.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    return {"check": cmd_check, "merge": cmd_merge, "fields": cmd_fields}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
