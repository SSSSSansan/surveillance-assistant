"""Сравнение предсказанных событий с gold-логом (T33) по одному клипу.

    python -m eval.events_match --gold data/kbtu/gold_events.json --pred <файл> [<файл> ...] \
        --video-id scene_a --tolerance 5 --out-dir kbtu_local/events_eval

--gold: формат database.stage4_loader.load_gold_events (video_id в корне или в событии, events[].event_type,
t_start, t_end, actor_desc, object_desc).
--pred: один или несколько файлов, объединяются в один набор предсказаний:
  * CSV сканера (vlm/scan_video.py): колонки event_type, t_start, t_end, clip — берутся только строки с
    clip == --video-id (пустой clip допускается, если файл об одном клипе).
  * JSON событий CV/VLM (cv/events.py): video_id в корне должен совпадать с --video-id; события читаются из
    events[] (event_type, t_start, t_end, vlm_status, vlm_event_type, actor_desc/object_desc для описания).

ГРУППЫ (сравниваются раздельно): enter -> enter; exit -> exit; pick_up и took_foreign_item -> take;
put_down и left_object -> put. pickup_or_put_candidate (CV, ещё не подтверждён VLM) идёт в группу item: если
vlm_status == confirmed, перегоняется в take/put по vlm_event_type (vlm_event_type == none -> событие не было,
исключается); если vlm_status == rejected, тоже исключается (VLM отклонила кандидата); иначе (not_checked/error)
остаётся в item и в отчёте помечается «кандидат» — сопоставляется с тем,
что осталось от gold take и put вместе (может закрыть любое из двух). Остальные типы (walk, sit_down, stand_up,
hand_over, approach_zone, dwell_in_zone и подобные, и gold-тип other) в метрики не входят, только считаются как
пропущенные. Если рядом (в допуске --tolerance) с НЕ сопоставленным gold-событием other оказалось непарное
предсказанное enter/exit/take/put/item, это помечается «перепутано с other» (счётчики не меняются).

Сопоставление внутри группы: жадно по возрастанию |Δt| (расстояние между интервалами [t_start, t_end]: 0, если
они пересекаются, иначе зазор между ближайшими краями), в пределах --tolerance секунд, один-к-одному.

Отчёт: markdown (kbtu_local-стиль короткий) + CSV с метриками по группам, в out-dir."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLD_GROUP = {"enter": "enter", "exit": "exit", "pick_up": "take", "took_foreign_item": "take",
              "put_down": "put", "left_object": "put"}
GROUPS = ("enter", "exit", "take", "put")
CANDIDATE_TYPE = "pickup_or_put_candidate"


class MatchError(Exception):
    pass


def fmt_time(t) -> str:
    t = max(0.0, float(t))
    m, s = divmod(round(t), 60)
    return f"{m:02d}:{s:02d}"


def _text(*vals) -> str:
    return " / ".join(str(v).strip() for v in vals if v not in (None, ""))


# ---------- чтение gold ----------

def load_gold(path, video_id: str) -> list:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise MatchError(f"не удалось прочитать --gold {path}: {e}")
    root_video = data.get("video_id")
    events = data.get("events")
    if not isinstance(events, list):
        raise MatchError(f"{path}: нет списка events")
    out = []
    for e in events:
        if not isinstance(e, dict):
            continue
        if e.get("video_id", root_video) != video_id:
            continue
        t0 = e.get("t_start")
        if t0 is None:
            continue
        t1 = e.get("t_end")
        t1 = t0 if t1 is None else t1
        out.append({"event_id": e.get("event_id") or "", "event_type": e.get("event_type") or "",
                   "t_start": float(t0), "t_end": float(t1),
                   "description": _text(e.get("actor_desc"), e.get("object_desc"))})
    return out


# ---------- чтение pred ----------

def _read_csv_rows(path, video_id: str) -> list:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as e:
        raise MatchError(f"не удалось прочитать --pred {path}: {e}")
    first = text.split("\n", 1)[0]
    reader = csv.DictReader(text.splitlines(), delimiter=max(",;\t", key=first.count))
    need = {"event_type", "t_start", "t_end"}
    if not need.issubset(reader.fieldnames or []):
        raise MatchError(f"{path}: нет колонок {', '.join(sorted(need - set(reader.fieldnames or [])))}")
    out = []
    for r in reader:
        clip = (r.get("clip") or "").strip()
        if clip and clip != video_id:
            continue
        try:
            t0, t1 = float(r["t_start"]), float(r["t_end"] or r["t_start"])
        except (TypeError, ValueError):
            continue
        out.append({"event_type": (r.get("event_type") or "").strip(), "t_start": t0, "t_end": t1,
                   "description": _text(r.get("actor_desc"), r.get("object_desc"), r.get("vlm_note"))})
    return out


def _resolve_candidate(e: dict) -> tuple:
    """pickup_or_put_candidate -> (группа, кандидат?). confirmed + none, или rejected -> (None, _): отбрасывается."""
    status, vtype = e.get("vlm_status"), e.get("vlm_event_type")
    if status == "rejected":
        return None, False  # VLM отклонила кандидата: события не было
    if status == "confirmed":
        if vtype == "pick_up":
            return "take", False
        if vtype == "put_down":
            return "put", False
        return None, False  # confirmed + none (или другое): событие не подтвердилось
    return "item", True


def _read_json_rows(path, video_id: str) -> list:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        raise MatchError(f"не удалось прочитать --pred {path}: {e}")
    events = data.get("events")
    if not isinstance(events, list):
        raise MatchError(f"{path}: нет списка events")
    root_video = data.get("video_id")
    if root_video is not None and root_video != video_id:
        print(f"предупреждение: {path}: video_id файла ({root_video!r}) не совпадает с --video-id, пропущен",
              file=sys.stderr)
        return []
    out = []
    for e in events:
        if not isinstance(e, dict) or e.get("t_start") is None:
            continue
        t0, t1 = float(e["t_start"]), float(e.get("t_end") if e.get("t_end") is not None else e["t_start"])
        etype = e.get("event_type") or ""
        desc = _text(e.get("actor_desc"), e.get("object_desc"), e.get("vlm_description"))
        if etype == CANDIDATE_TYPE:
            group, is_candidate = _resolve_candidate(e)
            if group is None:
                continue
            out.append({"event_type": etype, "t_start": t0, "t_end": t1, "description": desc,
                       "_group": group, "_candidate": is_candidate})
        else:
            out.append({"event_type": etype, "t_start": t0, "t_end": t1, "description": desc})
    return out


def load_pred(paths: list, video_id: str) -> list:
    rows = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() == ".csv":
            rows += _read_csv_rows(p, video_id)
        elif p.suffix.lower() == ".json":
            rows += _read_json_rows(p, video_id)
        else:
            raise MatchError(f"--pred {p}: не .csv и не .json")
    return rows


def classify(rows: list, gold: bool) -> dict:
    """events -> {group: [событие с добавленными _group/_candidate]}, плюс список пропущенных (не входят в метрики)."""
    by_group, skipped = {g: [] for g in GROUPS}, []
    for e in rows:
        group = e.get("_group")
        if group is None:
            etype = e["event_type"]
            if gold and etype == "other":
                e["_other"] = True
                skipped.append(e)
                continue
            group = GOLD_GROUP.get(etype)
            if group is None:
                skipped.append(e)
                continue
        e.setdefault("_candidate", False)
        by_group.setdefault(group, []).append(e)
    return by_group, skipped


# ---------- сопоставление ----------

def interval_distance(a, b) -> float:
    """0, если интервалы [t_start, t_end] пересекаются или касаются, иначе зазор между ближайшими краями."""
    lo = max(a["t_start"], b["t_start"])
    hi = min(a["t_end"], b["t_end"])
    return 0.0 if lo <= hi else lo - hi


def greedy_match(gold: list, pred: list, tolerance: float) -> tuple:
    """-> (пары (gold, pred, Δt), непарные gold, непарные pred). Жадно по возрастанию Δt, один-к-одному."""
    cand = sorted(((interval_distance(g, p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(pred)
                  if interval_distance(g, p) <= tolerance))
    used_g, used_p, pairs = set(), set(), []
    for d, gi, pi in cand:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        pairs.append((gold[gi], pred[pi], d))
    return pairs, [g for i, g in enumerate(gold) if i not in used_g], [p for i, p in enumerate(pred) if i not in used_p]


def match_all(gold_by_group: dict, pred_by_group: dict, tolerance: float) -> dict:
    """Группы enter/exit/take/put по отдельности, затем кандидаты item — на оставшийся take+put. -> {group: {...}}."""
    result = {}
    left_gold = {}
    for g in ("enter", "exit", "take", "put"):
        gp, pp = gold_by_group.get(g, []), [p for p in pred_by_group.get(g, []) if not p.get("_candidate")]
        pairs, fn, fp = greedy_match(gp, pp, tolerance)
        result[g] = {"pairs": pairs, "fn": fn, "fp": fp}
        left_gold[g] = fn

    items = pred_by_group.get("item", [])
    pool = [(g, grp) for grp in ("take", "put") for g in left_gold[grp]]
    pairs, fn_pool, fp_items = greedy_match([g for g, _ in pool], items, tolerance)
    # fn_pool: не закрытые кандидатом gold-события остаются в fn своей группы (уже там); распределяем находки
    for g, p, d in pairs:
        grp = next(grp for gg, grp in pool if gg is g)
        result[grp]["pairs"].append((g, p, d))
        result[grp]["fn"].remove(g)
    result["item"] = {"pairs": [], "fn": [], "fp": fp_items}
    return result


# ---------- отчёт ----------

def group_stats(r: dict) -> dict:
    tp, fn, fp = len(r["pairs"]), len(r["fn"]), len(r["fp"])
    deltas = [d for _, _, d in r["pairs"]]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    return {"gold_n": tp + fn, "pred_n": tp + fp, "tp": tp, "fp": fp, "fn": fn, "precision": precision,
           "recall": recall, "f1": f1, "mean_dt": statistics.mean(deltas) if deltas else None,
           "median_dt": statistics.median(deltas) if deltas else None}


def mark_other(events: list, kind: str, others: list, tolerance: float) -> list:
    """Непарные FP/FN событий enter/exit/take/put/item рядом с непарным gold-other -> пометка (счётчики не меняются)."""
    out = []
    for e in events:
        note = ""
        if kind == "fp" and any(interval_distance(e, o) <= tolerance for o in others):
            note = "перепутано с other"
        out.append((e, note))
    return out


def fnum(x, pct=False) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.0f}%" if pct else f"{x:.1f}"


def write_report(out_dir: Path, video_id: str, matches: dict, others_unmatched: list, skipped_gold: int,
                 skipped_pred: int, tolerance: float, model_only_note: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_md, rows_csv = [], []
    totals = {"gold_n": 0, "pred_n": 0, "tp": 0, "fp": 0, "fn": 0}
    all_deltas = []
    for g in (*GROUPS, "item"):
        st = group_stats(matches[g])
        for k in totals:
            totals[k] += st[k]
        all_deltas += [d for _, _, d in matches[g]["pairs"]]
        rows_md.append(f"| {g}{' (кандидат)' if g == 'item' else ''} | {st['gold_n']} | {st['pred_n']} | "
                       f"{st['tp']} | {st['fp']} | {st['fn']} | {fnum(st['precision'], True)} | "
                       f"{fnum(st['recall'], True)} | {fnum(st['f1'], True)} | {fnum(st['mean_dt'])} | "
                       f"{fnum(st['median_dt'])} |")
        rows_csv.append({"group": g, **{k: st[k] for k in ("gold_n", "pred_n", "tp", "fp", "fn")},
                        "precision": st["precision"], "recall": st["recall"], "f1": st["f1"],
                        "mean_dt": st["mean_dt"], "median_dt": st["median_dt"]})
    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else None
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    rows_md.append(f"| **ИТОГО** | {totals['gold_n']} | {totals['pred_n']} | {totals['tp']} | {totals['fp']} | "
                   f"{totals['fn']} | {fnum(precision, True)} | {fnum(recall, True)} | {fnum(f1, True)} | "
                   f"{fnum(statistics.mean(all_deltas)) if all_deltas else '—'} | "
                   f"{fnum(statistics.median(all_deltas)) if all_deltas else '—'} |")
    rows_csv.append({"group": "ИТОГО", **{k: totals[k] for k in ("gold_n", "pred_n", "tp", "fp", "fn")},
                    "precision": precision, "recall": recall, "f1": f1,
                    "mean_dt": statistics.mean(all_deltas) if all_deltas else None,
                    "median_dt": statistics.median(all_deltas) if all_deltas else None})

    fp_lines, fn_lines = [], []
    for g in (*GROUPS, "item"):
        for e, note in mark_other(matches[g]["fp"], "fp", others_unmatched, tolerance):
            fp_lines.append(f"| {g} | {fmt_time(e['t_start'])} ({e['t_start']:g} с) | {e['event_type']} | "
                           f"{e.get('description') or ''} | {note} |")
        for e in matches[g]["fn"]:
            fn_lines.append(f"| {g} | {fmt_time(e['t_start'])} ({e['t_start']:g} с) | {e['event_type']} | "
                           f"{e.get('description') or ''} |")

    lines = [f"# Сравнение предсказанных событий с gold: {video_id}", "",
            "> Если gold получен правкой того же черновика, который здесь оценивается, recall завышен "
            "(события и так совпадут). Событий мало — ориентируйтесь на абсолютные числа, не только на проценты.",
            ""]
    if model_only_note:
        lines.append("> Сравнение с `events_draft.model_only.csv` (до правки человеком): это честная проверка.")
        lines.append("")
    lines += [f"допуск: {tolerance:g} с; пропущено (не входят в метрики): gold {skipped_gold}, pred {skipped_pred}",
             "", "| группа | gold n | pred n | TP | FP | FN | precision | recall | F1 | Δt средн. | Δt медиана |",
             "|---|---|---|---|---|---|---|---|---|---|---|", *rows_md, "",
             "## Все FP (ложные срабатывания)", "", "| группа | время | тип | описание | примечание |",
             "|---|---|---|---|---|", *(fp_lines or ["| — | — | — | — | — |"]), "",
             "## Все FN (пропущенные gold-события)", "", "| группа | время | тип | описание |",
             "|---|---|---|---|", *(fn_lines or ["| — | — | — | — |"]), ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    with open(out_dir / "report_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "gold_n", "pred_n", "tp", "fp", "fn", "precision", "recall",
                                         "f1", "mean_dt", "median_dt"])
        w.writeheader()
        w.writerows(rows_csv)
    return totals, precision, recall, f1


def run(a) -> int:
    gold_rows = load_gold(a.gold, a.video_id)
    pred_rows = load_pred(a.pred, a.video_id)
    gold_by_group, gold_skipped = classify(gold_rows, gold=True)
    pred_by_group, pred_skipped = classify(pred_rows, gold=False)
    others_unmatched = [e for e in gold_skipped if e.get("_other")]
    matches = match_all(gold_by_group, pred_by_group, a.tolerance)
    model_only = any(Path(p).name == "events_draft.model_only.csv" for p in a.pred)
    out_dir = Path(a.out_dir)
    totals, precision, recall, f1 = write_report(out_dir, a.video_id, matches, others_unmatched,
                                                  len(gold_skipped), len(pred_skipped), a.tolerance, model_only)
    print(f"{a.video_id}: gold {totals['gold_n']}, pred {totals['pred_n']}, TP {totals['tp']}, FP {totals['fp']}, "
          f"FN {totals['fn']}, precision {fnum(precision, True)}, recall {fnum(recall, True)}, "
          f"F1 {fnum(f1, True)}")
    print(f"пропущено (вне метрик): gold {len(gold_skipped)}, pred {len(pred_skipped)}")
    print(f"отчёт: {out_dir / 'report.md'}, {out_dir / 'report_summary.csv'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--tolerance", type=float, default=5.0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    try:
        return run(a)
    except MatchError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
