"""T55 без val-разметки: каскад "классификатор/VLM" с порогом, выбранным на ОДНОМ видео MEVA test и
проверенным на ДРУГОМ (и наоборот) -- суррогат отдельного val, раз для него нет эталона (см. предыдущий
отчёт: gold есть только на 2 тестовых видео MEVA).

    python -m eval.cascade_video_folds --siglip results/cls-siglip-separate.jsonl \
        --vlm kbtu_local/vlm_local/qwen3_E_meva_test.jsonl --gold eval/gold_real/gold_people_*.csv \
        --out kbtu_local/results/cascade_folds.md

eval/cascade.py не подошёл напрямую: ждёт CSV-контракт (color_pred/color_conf/...) и общий эталон на
всех кропах сразу, а не выбор порога по видео-сгибам -- здесь отдельный вход (плоский jsonl SigLIP и
VLM, как они реально лежат) и нужна процедура "порог с видео A -> проверка на видео B".

Маршрутизатор (как в eval/cascade.py): кроп идёт в VLM, если min(conf_color, conf_type) классификатора
ниже порога. Для каждого порога из --thresholds считаем на видео-источнике порога: долю в VLM,
accuracy каскада (цвет, тип). Порог для сгиба выбирается тот, что даёт максимум среднего (цвет+тип)/2
accuracy каскада на видео-источнике; затем с этим порогом считаем три числа на ДРУГОМ видео: accuracy
каскада, "всё в VLM" (чистый VLM), "только классификатор" (без маршрутизации) -- цвет и тип, плюс доля
кропов, ушедших в VLM при этом пороге на тестовом видео.

Эталон: eval/gold_real/gold_people_*.csv, большинство из 3 разметчиков (тай -> кроп пропускается).
"""
import argparse
import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def norm(v):
    if v is None:
        return None
    v = str(v).strip().lower()
    return v if v else None


def majority(values):
    values = [norm(v) for v in values if norm(v) is not None]
    if not values:
        return None
    c = Counter(values)
    top = c.most_common()
    best = top[0][1]
    winners = [v for v, n in top if n == best]
    return winners[0] if len(winners) == 1 else None


def crop_key(video_id, snapshot_id, person_idx) -> tuple:
    return (video_id, snapshot_id, str(int(person_idx)))


def load_siglip(path) -> dict:
    """crop_key -> {color, type, conf_color, conf_type}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            key = crop_key(d["video_id"], d["snapshot_id"], d["person_idx"])
            out[key] = {"color": norm(d.get("color")), "type": norm(d.get("type")),
                        "conf_color": d.get("conf_color"), "conf_type": d.get("conf_type")}
    return out


def load_vlm(path) -> dict:
    """crop_key -> {color, type} (record.{color,type} в плоском jsonl vlm/run_predictions.py)"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rec = d.get("record") or d
            key = crop_key(d["video_id"], d["snapshot_id"], d["person_idx"])
            out[key] = {"color": norm(rec.get("color")), "type": norm(rec.get("type"))}
    return out


def load_gold(patterns) -> dict:
    """crop_key -> {color, type}, большинство из всех найденных CSV-разметчиков"""
    paths = []
    for p in patterns:
        paths.extend(sorted(glob.glob(p)))
    rows_by_key = {}
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = crop_key(r["video_id"], r["snapshot_id"], r["person_idx"])
                rows_by_key.setdefault(key, []).append(r)
    out = {}
    for key, rows in rows_by_key.items():
        out[key] = {"color": majority([r["color"] for r in rows]), "type": majority([r["type"] for r in rows])}
    return out


def keys_for_video(d: dict, video_id: str) -> list:
    return [k for k in d if k[0] == video_id]


def route(sig_rec, threshold: float) -> bool:
    """-> True, если кроп уходит в VLM (как в eval/cascade.py: conf_mode=min)."""
    cc, ct = sig_rec.get("conf_color"), sig_rec.get("conf_type")
    if cc is None or ct is None:
        return True
    return min(cc, ct) < threshold


def field_accuracy(keys, gold, preds, field) -> tuple:
    """-> (accuracy или None, n). Эталон-тай (None) и отсутствие предсказания -- пропуск."""
    scored = [k for k in keys if gold.get(k, {}).get(field) is not None]
    if not scored:
        return None, 0
    correct = sum(1 for k in scored if k in preds and preds[k].get(field) == gold[k][field])
    return correct / len(scored), len(scored)


def cascade_preds_for(keys, sig, vlm, threshold) -> dict:
    out = {}
    for k in keys:
        s = sig.get(k)
        if s is not None and route(s, threshold):
            v = vlm.get(k)
            if v is not None:
                out[k] = v
                continue
        if s is not None:
            out[k] = s
    return out


def score_video(keys, gold, sig, vlm, threshold) -> dict:
    cascade = cascade_preds_for(keys, sig, vlm, threshold)
    frac_vlm = (sum(1 for k in keys if k in sig and route(sig[k], threshold)) / len(keys)) if keys else 0.0
    out = {"frac_vlm": frac_vlm, "n": len(keys)}
    for name, preds in (("cascade", cascade), ("vlm_only", vlm), ("cls_only", sig)):
        for field in ("color", "type"):
            acc, n = field_accuracy(keys, gold, preds, field)
            out[f"{name}_{field}_acc"], out[f"{name}_{field}_n"] = acc, n
    return out


def pick_threshold(keys, gold, sig, vlm, thresholds) -> tuple:
    """-> (лучший порог, его метрики на этом же видео)"""
    best_t, best_score, best_metrics = None, -1.0, None
    for t in thresholds:
        m = score_video(keys, gold, sig, vlm, t)
        ca, ta = m["cascade_color_acc"], m["cascade_type_acc"]
        if ca is None or ta is None:
            continue
        score = (ca + ta) / 2
        if score > best_score:
            best_t, best_score, best_metrics = t, score, m
    return best_t, best_metrics


def run_folds(siglip_path, vlm_path, gold_patterns, thresholds=DEFAULT_THRESHOLDS) -> list:
    sig = load_siglip(siglip_path)
    vlm = load_vlm(vlm_path)
    gold = load_gold(gold_patterns)
    video_ids = sorted({k[0] for k in sig} & {k[0] for k in vlm})
    if len(video_ids) != 2:
        raise ValueError(f"нужно ровно 2 видео в пересечении SigLIP/VLM, получено {len(video_ids)}: {video_ids}")
    folds = []
    for train_vid, test_vid in ((video_ids[0], video_ids[1]), (video_ids[1], video_ids[0])):
        train_keys = keys_for_video(sig, train_vid)
        test_keys = keys_for_video(sig, test_vid)
        t, train_metrics = pick_threshold(train_keys, gold, sig, vlm, thresholds)
        if t is None:
            folds.append({"train_vid": train_vid, "test_vid": test_vid, "threshold": None, "test_metrics": None})
            continue
        test_metrics = score_video(test_keys, gold, sig, vlm, t)
        folds.append({"train_vid": train_vid, "test_vid": test_vid, "threshold": t, "test_metrics": test_metrics})
    return folds


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def write_report(folds, out_path):
    lines = [
        "# T55: каскад, порог по видео-сгибам (без val-эталона)",
        "",
        "Оговорка: выборка очень маленькая (2 видео MEVA test, 147/156 кропов) -- порог выбран на ОДНОМ "
        "видео этой же тестовой пары и проверен на другом, это суррогат вместо отдельного val (для "
        "настоящего val эталона нет, см. предыдущий отчёт). Раньше порог для отчёта по каскаду выбирался "
        "прямо на тесте (results/stage4_models.md/cascade) -- здесь честнее, но на 2 видео оценка шумная, "
        "numbers не для финального вывода о пороге.",
        "",
        "| фолд (порог выбран на -> проверка на) | порог | доля в VLM (тест) | каскад цвет | каскад тип | "
        "всё-VLM цвет | всё-VLM тип | только-классификатор цвет | только-классификатор тип |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fold in folds:
        m = fold["test_metrics"]
        if m is None:
            lines.append(f"| {fold['train_vid']} -> {fold['test_vid']} | нет порога (0 валидных на train) | | | | | | | |")
            continue
        lines.append(
            f"| {fold['train_vid']} -> {fold['test_vid']} | {fold['threshold']:.2f} | {pct(m['frac_vlm'])} | "
            f"{pct(m['cascade_color_acc'])} (n={m['cascade_color_n']}) | {pct(m['cascade_type_acc'])} (n={m['cascade_type_n']}) | "
            f"{pct(m['vlm_only_color_acc'])} | {pct(m['vlm_only_type_acc'])} | "
            f"{pct(m['cls_only_color_acc'])} | {pct(m['cls_only_type_acc'])} |"
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--siglip", required=True)
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--gold", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default=",".join(str(x) for x in DEFAULT_THRESHOLDS))
    a = ap.parse_args(argv)
    thresholds = [float(x) for x in a.thresholds.split(",")]
    folds = run_folds(a.siglip, a.vlm, a.gold, thresholds)
    write_report(folds, a.out)
    for fold in folds:
        print(fold["train_vid"], "->", fold["test_vid"], "порог:", fold["threshold"])
    print(f"записано: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
