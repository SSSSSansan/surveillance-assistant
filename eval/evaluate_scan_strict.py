"""Строгая оценка vlm/scan_zones_ollama.py: без зоны door, сопоставление один-к-одному
по времени И по зоне, плюс разбор длины интервалов. Не трогает eval/evaluate_stage5_events.py
(чужой файл, Арай).

Отличия от kbtu_local/events_eval/scan_zones_report.md (eval.evaluate_stage5_events.match,
только по времени, без door-фильтра):
  - окна зоны door исключаются из предсказаний (door никогда не является местом pick_up/put_down
    в эталоне -- см. распределение зон ниже);
  - пара (gold, pred) засчитывается только если ЗОНЫ СОВПАДАЮТ (а не только время) -- событие
    gold с zone_id=None (их 2 из 18) не может совпасть ни с одним предсказанием, т.к. у скана
    зона всегда известна; де-факто это гарантированный FN в этом варианте;
  - сопоставление венгерским алгоритмом (scipy.optimize.linear_sum_assignment) на паре
    (время-расстояние, зона-совпадение), не жадное, чтобы не было двойного использования одного
    предсказания на двух gold-событиях;
  - отдельно: распределение длины 21 интервала скана (сколько длиннее 12 с) и вариант, где каждый
    интервал длиннее 12 с разрезан на куски по 6 с перед оценкой (длинные интервалы охватывают
    много времени "на всякий случай" -- разбиение проверяет, не завышает ли это recall искусственно
    и не роняет ли точность).

    python -m eval.evaluate_scan_strict --out kbtu_local/events_eval/scan_zones_strict_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

BIG = 1e6


def load_gold_interactions(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for e in data["events"]:
        if e["event_type"] in ("pick_up", "put_down"):
            out.append({"event_id": e["event_id"], "t_start": float(e["t_start"]),
                        "t_end": float(e["t_end"]), "zone_id": e.get("zone_id")})
    return out


def load_scan_events(path, exclude_zones=("door",)):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for e in data["events"]:
        if e.get("zone_id") in exclude_zones:
            continue
        out.append({"event_id": e["event_id"], "t_start": float(e["t_start"]),
                    "t_end": float(e["t_end"]), "zone_id": e.get("zone_id")})
    return out


def split_long(preds, chunk=6.0, long_thresh=12.0):
    """Интервалы длиннее long_thresh режутся на куски по chunk секунд (последний кусок короче)."""
    out = []
    for p in preds:
        dur = p["t_end"] - p["t_start"]
        if dur <= long_thresh:
            out.append(dict(p))
            continue
        t = p["t_start"]
        i = 0
        while t < p["t_end"]:
            t2 = min(t + chunk, p["t_end"])
            out.append({"event_id": f"{p['event_id']}_part{i}", "t_start": t, "t_end": t2,
                        "zone_id": p["zone_id"]})
            t = t2
            i += 1
    return out


def _time_dist(gold, pred):
    t = gold["t_start"]
    return max(pred["t_start"] - t, t - pred["t_end"], 0.0)


def match_one_to_one(gold, preds, tolerance, require_zone=True):
    """Венгерское сопоставление один-к-одному. Пара допустима, если время в допуске И
    (require_zone=False, или зоны совпадают и обе не None). Возвращает TP/FP/FN + precision/recall."""
    n_g, n_p = len(gold), len(preds)
    if n_g == 0 or n_p == 0:
        tp = 0
    else:
        cost = np.full((n_g, n_p), BIG)
        for i, g in enumerate(gold):
            for j, p in enumerate(preds):
                if require_zone and (g["zone_id"] is None or g["zone_id"] != p["zone_id"]):
                    continue
                d = _time_dist(g, p)
                if d <= tolerance:
                    cost[i, j] = d
        row, col = linear_sum_assignment(cost)
        tp = sum(1 for r, c in zip(row, col) if cost[r, c] < BIG)
    fp = n_p - tp
    fn = n_g - tp
    precision = tp / n_p if n_p else 0.0
    recall = tp / n_g if n_g else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"gold": n_g, "predictions": n_p, "TP": tp, "FP": fp, "FN": fn,
            "precision": precision, "recall": recall, "f1": f1}


def duration_stats(preds, long_thresh=12.0):
    durs = sorted(p["t_end"] - p["t_start"] for p in preds)
    return {"n": len(durs), "durations": durs, "n_long": sum(1 for d in durs if d > long_thresh)}


def build_report(gold_path, scan_path, out_path, tolerances=(1, 3, 5)):
    gold = load_gold_interactions(gold_path)
    preds_all = json.loads(Path(scan_path).read_text(encoding="utf-8"))["events"]
    preds_no_door = load_scan_events(scan_path, exclude_zones=("door",))
    preds_split = split_long(preds_no_door, chunk=6.0, long_thresh=12.0)

    dstats_all = duration_stats([{"t_start": e["t_start"], "t_end": e["t_end"]} for e in preds_all])
    dstats_no_door = duration_stats(preds_no_door)

    rows = []
    for tol in tolerances:
        rows.append(("без door, время+зона", tol, match_one_to_one(gold, preds_no_door, tol, require_zone=True)))
        rows.append(("без door, разрезано по 6с, время+зона", tol, match_one_to_one(gold, preds_split, tol, require_zone=True)))

    lines = []
    lines.append("# Строгая оценка scan_zones_kbtu.json (без door, время+зона, венгерское сопоставление)\n")
    lines.append(f"Эталон: {len(gold)} событий pick_up/put_down (`gold_events_merged.json`), "
                 f"из них {sum(1 for g in gold if g['zone_id'] is None)} без zone_id "
                 f"(гарантированный FN в этом варианте, т.к. зона предсказания всегда известна).\n")
    lines.append(f"Предсказаний всего: {len(preds_all)}, после исключения door: {len(preds_no_door)}.\n")
    lines.append(f"Длина интервалов (все 21): длиннее 12с -- {dstats_all['n_long']} из {dstats_all['n']}; "
                 f"после исключения door: {dstats_no_door['n_long']} из {dstats_no_door['n']}.\n")
    lines.append(f"После разрезания длинных (>12с) на куски по 6с: {len(preds_split)} предсказаний "
                 f"(было {len(preds_no_door)}).\n")
    lines.append("\n| Вариант | Допуск | Gold | Pred | TP | FP | FN | Precision | Recall |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, tol, m in rows:
        lines.append(f"| {name} | {tol}с | {m['gold']} | {m['predictions']} | {m['TP']} | {m['FP']} | "
                     f"{m['FN']} | {m['precision']:.2f} | {m['recall']:.2f} |")

    lines.append("\n## Сравнение")
    lines.append("- `kbtu_local/events_eval/scan_zones_report.md` (только время, без зоны, без "
                 "исключения door, матчинг через `evaluate_stage5_events.match`, window=True): "
                 "на допуске 3с, вариант \"все окна\" -- TP 10/FP 11/FN 8 (precision 0.48, recall 0.56).")
    lines.append("- Здесь (без door, время+зона, допуск 3с, без разрезания) -- см. таблицу выше. "
                 "Добавление условия по зоне и исключение door обычно заметно снижает TP по сравнению "
                 "с оценкой только по времени, потому что часть временных совпадений приходится на "
                 "другую зону, чем в эталоне.")
    lines.append("- Проверка Айгерим (вручную, время+зона): около 5 из 21 совпадений. Сопоставимо по "
                 "порядку величины с TP на допуске 3-5с без разрезания в таблице выше, если оно тоже "
                 "около 5-6 -- иначе расхождение стоит разобрать отдельно (разные допуски по времени "
                 "или разное определение \"совпадения зоны\" у ручной проверки).")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--gold", default="kbtu_local/gold_events_merged.json")
    ap.add_argument("--scan", default="kbtu_local/events_vlm/scan_zones_kbtu.json")
    ap.add_argument("--out", default="kbtu_local/events_eval/scan_zones_strict_report.md")
    a = ap.parse_args(argv)
    rows = build_report(a.gold, a.scan, a.out)
    for name, tol, m in rows:
        print(f"{name} @ {tol}с: TP={m['TP']} FP={m['FP']} FN={m['FN']} "
              f"precision={m['precision']:.2f} recall={m['recall']:.2f}")
    print(f"\nотчёт: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
