"""T57 (этап 4). Обучающая выборка из MEVA: клипы камеры G421 ДРУГИХ дат, срезы, кропы, флаги, почти-дубли,
разбиение train / val / test по видео, проверка утечки.

    # 1) посмотреть, что подойдёт (ничего не качает)
    python -m cv.build_train_set --out data/train --n-clips 15 --list-only
    # 2) собрать (качает ~100-150 МБ на клип; на общем сервере сначала check_gpu.sh и --gpu N)
    python -m cv.build_train_set --out data/train --n-clips 15 --gpu 1
    # если сервер не достаёт до AWS: скачай клипы на ноутбук (python cv/meva_fetch.py get <ключ> папка/),
    # скопируй на сервер и укажи папку:
    python -m cv.build_train_set --out data/train --local-videos /путь/к/клипам --n-clips 15

Что делает:
  1. Кандидаты: клипы камеры --camera (G421) из открытого бакета MEVA. ИСКЛЮЧАЮТСЯ все ДАТЫ тестовых видео
     (по умолчанию 2018-03-15 и 2018-03-07: video1 и video2). Берутся клипы с разных дат и часов по очереди.
  2. Каждый клип -> cv.make_crops (срезы каждые 30 с, YOLO11s, кропы, флаги сложности).
     Клип без людей (в среднем меньше --min-mean-people на срез) отбрасывается, берётся следующий кандидат.
  3. Почти-дубли одного человека на соседних срезах удаляются (cv.dedup_crops).
  4. Разбиение по ВИДЕО (не по кропам): целые даты уходят в val, пока там не наберётся --val-frac клипов
     (если дата одна, режем по клипам). test = два размеченных видео, в обучение не попадают никогда.
  5. cv.check_split: пересечение train / val / test пусто. При нарушении скрипт завершается с кодом 1.

Выход в --out:
    <имя клипа>/...            папка клипа (cv.make_crops)
    train_crops_index.json     все кропы клипов: поле split = train | val, kept, reason, group_id, флаги
    split.json                 {"train": [...], "val": [...], "test": [...], "params": ...}
    clips.txt                  video_id обучающих и валидационных клипов (это список для models.train_clips)
    report.md                  таблица по клипам и итоги (число кропов, доля сложных)
Ориентир плана: 1500+ кропов после дедупликации. Если вышло меньше, report.md скажет об этом прямо.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.check_split import check_leakage, date_of, keys_of  # noqa: E402
from cv.dedup_crops import apply_dedup, find_near_duplicates  # noqa: E402

BUCKET = "mevadata-public-01"
PREFIX = "drops-123-r13/"
TEST_VIDEOS = ["2018-03-15.15-00-00.15-05-00.school.G421.r13", "2018-03-07.17-35-00.17-40-00.school.G421.r13"]
VIDEO_EXT = (".avi", ".mp4")


# ---------- кандидаты ----------

def _s3():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))


def hour_of(name):
    """'2018-03-13.15-50-00.15-55-00...' -> 15 (час начала клипа) или None."""
    try:
        return int(Path(name).name.split(".")[1].split("-")[0])
    except (IndexError, ValueError):
        return None


def in_hours(name, hours):
    h = hour_of(name)
    return hours is None or h is None or hours[0] <= h < hours[1]


def list_s3_candidates(prefix, camera, exclude_dates, want, per_date=4, hours=None):
    """Даты из бакета -> клипы камеры (только в часах hours) -> до per_date равномерно по часам с каждой даты."""
    s3 = _s3()
    dates = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix, Delimiter="/"):
        dates += [cp["Prefix"].rstrip("/").split("/")[-1] for cp in page.get("CommonPrefixes", [])]
    dates = sorted(d for d in dates if d not in exclude_dates)
    print(f"дат в бакете (без исключённых): {len(dates)}")
    per = {}
    for d in dates:
        keys = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{prefix}{d}/"):
            keys += [o["Key"] for o in page.get("Contents", [])
                     if f".{camera}." in o["Key"] and o["Key"].endswith(VIDEO_EXT) and in_hours(o["Key"], hours)]
        if keys:
            per[d] = _spread(sorted(keys), per_date)
        if sum(len(v) for v in per.values()) >= want * 6 and len(per) >= 6:
            break
    return _interleave(per)


def local_candidates(folder, camera, exclude_dates, hours=None):
    keys = [str(p) for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in VIDEO_EXT
            and f".{camera}." in p.name and date_of(p.stem) not in exclude_dates and in_hours(p.name, hours)]
    per = defaultdict(list)
    for k in keys:
        per[date_of(Path(k).stem)].append(k)
    return _interleave({d: _spread(v, 6) for d, v in per.items()})


def _spread(items, n):
    if len(items) <= n:
        return items
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def _interleave(per_date: dict):
    """По очереди с каждой даты: день1-клип1, день2-клип1, ..., день1-клип2, ..."""
    out, lists = [], [v for _, v in sorted(per_date.items())]
    for i in range(max((len(v) for v in lists), default=0)):
        out += [v[i] for v in lists if i < len(v)]
    return out


def fetch(key, dest_dir):
    dest = Path(dest_dir) / Path(key).name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    try:
        _s3().download_file(BUCKET, key, str(dest))
    except Exception as e:  # noqa: BLE001
        print(f"  ! не скачалось {key}: {e}\n    скачай вручную на ноутбуке и используй --local-videos")
        return None
    return dest


# ---------- сборка ----------

def make_split(video_ids, val_frac=0.2, seed=0, weights=None):
    """Разбиение по ВИДЕО так, чтобы в val оказалась доля val_frac именно КРОПОВ (weights: {video_id: число кропов}),
    а не клипов: иначе одна богатая дата уносит в val две трети данных. Единицы разбиения: целые даты (если дат >= 3),
    иначе клипы. Перебор подмножеств единиц (до 16) выбирает ближайшее к val_frac по кропам; больше единиц: жадно.
    -> (train, val, mode)."""
    import itertools
    import random
    vids = sorted(video_ids)
    w = {v: (weights or {}).get(v, 1) for v in vids}
    by_date = defaultdict(list)
    for v in vids:
        by_date[date_of(v)].append(v)
    units = sorted(by_date.values(), key=lambda g: g[0]) if len(by_date) >= 3 else [[v] for v in vids]
    mode = "by_date" if len(by_date) >= 3 else "by_clip"
    if len(units) < 2:
        return vids, [], mode
    rng = random.Random(seed)
    rng.shuffle(units)
    total = sum(w.values())
    uw = [sum(w[v] for v in u) for u in units]
    best, best_err = None, 9.0
    if len(units) <= 16:
        for k in range(1, len(units)):
            for comb in itertools.combinations(range(len(units)), k):
                err = abs(sum(uw[i] for i in comb) / total - val_frac)
                if err < best_err - 1e-12:
                    best, best_err = comb, err
    else:
        acc, best = 0, []
        for i in sorted(range(len(units)), key=lambda i: -uw[i]):
            if abs((acc + uw[i]) / total - val_frac) < abs(acc / total - val_frac) and len(best) < len(units) - 1:
                best.append(i)
                acc += uw[i]
    val = [v for i in best for v in units[i]]
    train = [v for v in vids if v not in set(val)]
    return sorted(train), sorted(val), mode


def extract_journal(text):
    """Раздел '## Журнал отбора кандидатов' из текста report.md (до строки 'Итого'), либо None."""
    i = text.find("## Журнал отбора кандидатов")
    if i < 0:
        return None
    j = text.find("**Итого кропов", i)
    return text[i:j if j > 0 else None].rstrip() + "\n"


def clip_interval(items):
    """Интервал срезов клипа в секундах: медиана разностей времён различных срезов (None, если срез один)."""
    ts = sorted({round(float(c["t"]), 3) for c in items})
    d = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return round(sorted(d)[len(d) // 2], 1) if d else None


def finalize(clip_dirs, out, test_videos, val_frac=0.2, seed=0, allow_same_date=False, dedup=True, tried=None,
             dedup_params=None, journal_md=None):
    """Склеить обработанные клипы: дедупликация, split, проверка утечки, файлы. -> (problems, stats)."""
    out = Path(out)
    crops, per_clip = [], []
    for d in clip_dirs:
        items = json.loads((Path(d) / "crops" / "crops_index.json").read_text(encoding="utf-8"))
        before = sum(1 for c in items if c["kept"])
        n_groups = 0
        if dedup:
            groups = find_near_duplicates(items, **(dedup_params or {}))
            apply_dedup(items, groups, remove=True)
            n_groups = len(groups)
        kept = [c for c in items if c["kept"]]
        vid = items[0]["video_id"] if items else Path(d).name
        per_clip.append({"video_id": vid, "interval": clip_interval(items), "boxes_kept_before_dedup": before, "kept": len(kept), "groups": n_groups,
                         "hard": (sum(1 for c in kept if c.get("hard")) / len(kept)) if kept else float("nan")})
        crops += items
    vids = [p["video_id"] for p in per_clip]
    weights = {p["video_id"]: p["kept"] for p in per_clip}
    train, val, mode = make_split(vids, val_frac, seed, weights)
    where = {**{v: "train" for v in train}, **{v: "val" for v in val}}
    for c in crops:
        c["split"] = where[c["video_id"]]
    tr_keys = keys_of([c for c in crops if c["split"] == "train"])
    va_keys = keys_of([c for c in crops if c["split"] == "val"])
    problems = check_leakage(train, val, test_videos, tr_keys | va_keys, set(), allow_same_date)
    (out / "train_crops_index.json").write_text(json.dumps(crops, ensure_ascii=False, indent=1), encoding="utf-8")
    intervals = sorted({p["interval"] for p in per_clip if p["interval"] is not None})
    (out / "split.json").write_text(json.dumps(
        {"train": train, "val": val, "test": list(test_videos),
         "params": {"val_frac": val_frac, "seed": seed, "val_mode": mode, "interval_sec": intervals}}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "clips.txt").write_text("\n".join(train + val) + "\n", encoding="utf-8")
    n_tr, n_va = len(tr_keys), len(va_keys)
    shared = sorted({date_of(v) for v in val} & {date_of(v) for v in train})
    dates = sorted({date_of(v) for v in vids})
    lines = ["# Обучающая выборка MEVA (T57)", "",
             f"Клипов: {len(vids)} (train {len(train)}, val {len(val)}, разбиение {mode}); дат: {len(dates)} ({', '.join(dates)}); "
             f"интервал срезов: {', '.join(str(i) for i in intervals) or '?'} с; "
             f"test: {len(test_videos)} видео из эталона, в обучение не идут.", "",
             "| клип | кропов до дедупа | после | групп дублей | доля сложных |", "|---|---|---|---|---|"]
    for p in per_clip:
        lines.append(f"| {p['video_id']} | {p['boxes_kept_before_dedup']} | {p['kept']} | {p['groups']} | {p['hard']:.0%} |")
    tot = n_tr + n_va
    if len(intervals) > 1:
        lines += [f"**ВНИМАНИЕ: в выборке клипы с РАЗНЫМ интервалом срезов ({intervals}).** Номера срезов sn_XXXX у них означают разное время: "
                  f"метки и индексы разных запусков не смешивать.", ""]
    frac = n_va / tot if tot else 0.0
    if abs(frac - val_frac) > 0.10:
        lines += [f"**ВНИМАНИЕ: в val {frac:.0%} кропов при цели {val_frac:.0%}.** Единицы разбиения (даты или клипы) слишком крупные, "
                  f"точнее не подобрать. Добавь клипов с других дат или смирись и запиши это в журнал.", ""]
    if shared:
        lines += [f"**ВНИМАНИЕ: val делит даты с train ({', '.join(shared)}).** Дат меньше трёх, поэтому делили по клипам. Test от этого "
                  f"не страдает (его проверка отдельная), но val оптимистичен: выбор эпохи и калибровка по нему могут быть завышены. "
                  f"Лечится только числом дат (больше клипов с других дней).", ""]
    if not tried and journal_md:  # --resplit: журнал отбора тот же, что был в прошлом запуске (отбор клипов не менялся)
        lines += [journal_md.rstrip(), ""]
    if tried:
        lines += ["## Журнал отбора кандидатов", "", "| клип | людей на срез (среднее) | результат |", "|---|---|---|"]
        lines += [f"| {t['clip']} | {t['people_mean']:.1f} | {t['status']} |" for t in tried]
        lines += [""]
    lines += ["", f"**Итого кропов после дедупликации: {tot}** (train {n_tr}, val {n_va}). Ориентир плана: 1500+. "
              + ("Ориентир достигнут." if tot >= 1500 else
                 f"ОРИЕНТИР НЕ ДОСТИГНУТ ({tot} < 1500): добавь клипов (--n-clips) или смягчи --min-mean-people."), "",
              "Проверка утечки: " + ("OK, пересечение train / val / test пусто." if not problems else "НАРУШЕНИЕ: " + "; ".join(problems))]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return problems, {"clips": len(vids), "train_crops": n_tr, "val_crops": n_va, "mode": mode, "per_clip": per_clip}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-clips", type=int, default=15)
    ap.add_argument("--camera", default="G421")
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--local-videos", help="папка с уже скачанными клипами (вместо AWS)")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--resplit", action="store_true", help="только заново разбить на train/val уже обработанные клипы из split.json (без скачивания и YOLO)")
    ap.add_argument("--test-videos", nargs="+", default=TEST_VIDEOS)
    ap.add_argument("--exclude-dates", nargs="*", default=[], help="доп. даты (даты test исключаются всегда)")
    ap.add_argument("--min-mean-people", type=float, default=3.0)
    ap.add_argument("--hours", default="8-19", help="часы начала клипа, например 8-19 (ночью в MEVA почти пусто); all = без фильтра")
    ap.add_argument("--max-try", type=int, default=0, help="сколько кандидатов пробовать (по умолчанию 3 x n-clips)")
    ap.add_argument("--dedup-iou", type=float, default=0.5, help="порог IoU рамок для дубля (выше = строже = дублей меньше)")
    ap.add_argument("--dedup-hist", type=float, default=0.8, help="порог корреляции гистограмм торса")
    ap.add_argument("--dedup-dt", type=float, default=95.0, help="максимальный разрыв по времени между дублями, с")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--gpu")
    ap.add_argument("--allow-same-date", action="store_true")
    ap.add_argument("--delete-videos", action="store_true", help="удалять скачанный клип после обработки (экономит диск)")
    a = ap.parse_args()

    from cv.make_crops import print_summary, process_video

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.resplit:
        old = json.loads((out / "split.json").read_text(encoding="utf-8"))
        dirs = [out / v for v in old["train"] + old["val"]]
        miss = [str(d) for d in dirs if not (d / "crops" / "crops_index.json").exists()]
        if miss:
            raise SystemExit(f"нет папок клипов: {miss[:3]}")
        rep, bak = out / "report.md", out / "report_before_resplit.md"
        journal = None
        for src in (rep, bak):  # журнал отбора берём из текущего отчёта, а если его там уже нет, из копии до первой пересборки
            if src.exists():
                journal = extract_journal(src.read_text(encoding="utf-8"))
                if journal:
                    break
        if rep.exists() and not bak.exists():  # копию делаем один раз: повторная пересборка не должна затирать журнал
            bak.write_text(rep.read_text(encoding="utf-8"), encoding="utf-8")
        problems, st = finalize(dirs, out, a.test_videos, a.val_frac, a.seed, a.allow_same_date,
                                dedup_params=dict(iou_thr=a.dedup_iou, hist_thr=a.dedup_hist, max_dt=a.dedup_dt), journal_md=journal)
        print(f"пересобрано: клипов {st['clips']}, кропов train {st['train_crops']}, val {st['val_crops']}, разбиение {st['mode']}")
        print("отчёт:", out / "report.md", "(журнал отбора старого запуска: report_before_resplit.md)")
        sys.exit(1 if problems else 0)
    exclude = {date_of(v) for v in a.test_videos} | set(a.exclude_dates)
    print("исключённые даты:", sorted(exclude))
    hours = None if a.hours == "all" else tuple(int(x) for x in a.hours.split("-"))
    cands = (local_candidates(a.local_videos, a.camera, exclude, hours) if a.local_videos
             else list_s3_candidates(a.prefix, a.camera, exclude, a.n_clips, hours=hours))
    cands = [k for k in cands if Path(k).stem not in set(a.test_videos)]
    print(f"кандидатов: {len(cands)}")
    for k in cands[:40]:
        print("  ", k)
    if a.list_only:
        return
    if not cands:
        raise SystemExit("кандидатов нет: проверь --camera / --prefix / --local-videos (или сеть до AWS)")

    accepted, rejected, tried = [], [], []
    max_try = a.max_try or a.n_clips * 3
    for k in cands[:max_try]:
        if len(accepted) >= a.n_clips:
            break
        src = Path(k) if a.local_videos else fetch(k, out / "_videos")
        if src is None:
            continue
        stem = src.stem
        print(f"\n=== {stem} ({len(accepted)}/{a.n_clips} принято) ===")
        _, s = process_video(src, out / stem, "meva", a.camera, interval=a.interval, gpu=a.gpu,
                             skip_sampling=(out / stem / "snapshots.json").exists())
        print_summary(s)
        if s["people_mean"] < a.min_mean_people:
            print(f"  отброшен: в среднем {s['people_mean']:.1f} людей на срез < {a.min_mean_people}")
            rejected.append(stem)
            tried.append({"clip": stem, "people_mean": s["people_mean"], "status": f"отброшен (< {a.min_mean_people})"})
        else:
            accepted.append(out / stem)
            tried.append({"clip": stem, "people_mean": s["people_mean"], "status": "принят"})
        if a.delete_videos and not a.local_videos:
            src.unlink(missing_ok=True)
    if rejected:
        (out / "rejected.json").write_text(json.dumps(rejected, indent=1), encoding="utf-8")
    if not accepted:
        raise SystemExit("ни один клип не принят: попробуй --min-mean-people 1")
    problems, st = finalize(accepted, out, a.test_videos, a.val_frac, a.seed, a.allow_same_date, tried=tried,
                              dedup_params=dict(iou_thr=a.dedup_iou, hist_thr=a.dedup_hist, max_dt=a.dedup_dt))
    if len(cands[:max_try]) < a.n_clips:
        print(f"! кандидатов в списке {len(cands[:max_try])} меньше, чем нужно клипов ({a.n_clips}): расширь --hours all / --max-try")
    print(f"\nклипов принято {st['clips']} (отброшено пустых {len(rejected)}); кропов train {st['train_crops']}, "
          f"val {st['val_crops']}; разбиение {st['mode']}")
    print("отчёт:", out / "report.md")
    if problems:
        print("УТЕЧКА / НАРУШЕНИЕ:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    if st["train_crops"] + st["val_crops"] < 1500:
        print("! меньше 1500 кропов: см. report.md")
    print("OK. Дальше: python -m cv.check_split --split", out / "split.json", "--train-index", out / "train_crops_index.json",
          "--test-index data/video1/crops/video1_crops_index.json data/video2/crops/video2_crops_index.json")


if __name__ == "__main__":
    main()
