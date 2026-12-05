"""T52. Методы против эталона-большинства (таблица 6.1 этапа 3, пересчитанная), с доверительными интервалами.

    python -m eval.score_consensus --consensus eval/results/consensus/people_consensus.csv \
        --pred "server_runs2/flat/*.jsonl" --exclude-file eval/gold_real/fewshot_examples.json \
        --out-md eval/results/consensus/table61.md [--field color|type] [--dataset meva]

Вход:
  --consensus  people_consensus.csv из `python -m eval.consensus` (итог по большинству; спор = пустое значение).
  --pred       плоские предсказания: server_runs2/flat/*.jsonl (формат vlm/run_predictions.py). Файлы с "_repeat"
               в имени пропускаются (это второй проход для повторяемости).
Какие объекты оцениваются: visible_final != "не видно" и color_final непустой (так же, как в таблице 6.1 этапа 3);
тип считается на тех из них, у кого type_final непустой. --exclude-file убирает few-shot кропы у ВСЕХ методов.
Объект без ответа метода считается ошибкой (число таких объектов в колонке «нет ответа»).

Что в таблице: accuracy и 95 % интервал Уилсона, macro-F1 по классам эталона, accuracy типа с интервалом,
macro-F1 типа, доля black у метода и в эталоне, сек/кроп. Рядом: победитель или «ничья».
Правило победителя: лучший метод называется победителем, только если у всех остальных accuracy ниже его
accuracy больше, чем на полуширину его интервала. Иначе пишется «ничья в пределах интервала» и список группы.
p (McNemar) — справочная колонка: парный точный тест против лучшего на тех же кропах; правило выше строже.
Матрица ошибок по типу и слияние jacket+coat показываются только как справка: решение об объединении не принимается.

Счёт людей по кадрам на трёх разметчиках считают уже готовые `eval.score_methods count` и `eval.summarize_counts`
(эталон кадра = нижняя медиана: для трёх разметчиков это обычная медиана); здесь их не дублируем.
"""
import argparse
import glob
from collections import Counter
from pathlib import Path

from eval import metrics as M
from eval.bench_common import md_table, read_csv
from eval.score_methods import load_exclude, load_preds

MERGE = {"coat": "jacket"}  # только для справочной строки «если слить jacket и coat»


def load_gold(consensus_csv, dataset="meva", exclude=frozenset(), skip_visible=("не видно", "not_visible")) -> dict:
    """-> {(video_id, snapshot_id, person_idx): {"color", "type", "box_h"}}; type может быть "" (спор по типу)."""
    gold = {}
    for r in read_csv(consensus_csv):
        if r.get("dataset", "meva") != dataset:
            continue
        key = (r["video_id"], r["snapshot_id"], int(r["person_idx"]))
        if key in exclude or r.get("visible_final") in skip_visible or not r.get("color_final"):
            continue
        gold[key] = {"color": r["color_final"], "type": r.get("type_final") or "",
                     "box_h": float(r["box_h"]) if r.get("box_h") not in (None, "") else None}
    return gold


def method_name(path) -> str:
    s = Path(path).stem
    return s[len("pred_clothing_"):] if s.startswith("pred_clothing_") else s


def score_method(gold: dict, preds: dict) -> dict:
    keys = sorted(gold)
    miss = [k for k in keys if k not in preds]
    ans = lambda k, f: (preds[k].get(f) if k in preds else None)  # noqa: E731
    gc = [gold[k]["color"] for k in keys]
    pc = [ans(k, "color") for k in keys]
    tk = [k for k in keys if gold[k]["type"]]
    gt = [gold[k]["type"] for k in tk]
    pt = [ans(k, "type") for k in tk]
    kc = sum(1 for g, p in zip(gc, pc) if g == p)
    kt = sum(1 for g, p in zip(gt, pt) if g == p)
    lo, hi = M.wilson_interval(kc, len(gc))
    tlo, thi = M.wilson_interval(kt, len(gt))
    secs = [preds[k]["sec"] for k in keys if k in preds and preds[k].get("sec") is not None]
    pcs = [p for p in pc if p is not None]
    gtm, ptm = [MERGE.get(x, x) for x in gt], [MERGE.get(x, x) if x else x for x in pt]
    return {"n": len(gc), "n_missing": len(miss), "color_acc": kc / len(gc) if gc else float("nan"),
            "color_lo": lo, "color_hi": hi, "color_f1": M.macro_f1_gold(gc, pc),
            "n_type": len(gt), "type_acc": kt / len(gt) if gt else float("nan"), "type_lo": tlo, "type_hi": thi,
            "type_f1": M.macro_f1_gold(gt, pt),
            "type_acc_merged": M.accuracy(gtm, ptm) if gt else float("nan"),
            "black_pred": M.share(pcs, "black"), "black_gold": M.share(gc, "black"),
            "sec": sum(secs) / len(secs) if secs else float("nan"),
            "correct_color": [g == p for g, p in zip(gc, pc)], "correct_type": [g == p for g, p in zip(gt, pt)],
            "gold_type": gt, "pred_type": pt}


def leader_group(rows: list, field: str) -> tuple:
    """rows = [(name, metrics)]. -> (best_name, [names in the group], halfwidth, winner_or_None)."""
    acc, lo, hi = f"{field}_acc", f"{field}_lo", f"{field}_hi"
    best = max(rows, key=lambda r: r[1][acc])
    half = (best[1][hi] - best[1][lo]) / 2
    group = [n for n, m in rows if best[1][acc] - m[acc] <= half]
    return best[0], group, half, (best[0] if len(group) == 1 else None)


def verdict_line(rows: list, field: str, label: str) -> str:
    if not rows:
        return f"{label}: нет методов."
    best, group, half, winner = leader_group(rows, field)
    if winner:
        return f"**{label}: победитель {winner}**: остальные ниже его accuracy больше, чем на ±{half * 100:.1f} п.п."
    return (f"**{label}: ничья в пределах интервала (±{half * 100:.1f} п.п. у лучшего, {best})**. "
            f"Лидирующая группа ({len(group)}): {', '.join(group)}.")


def pct(v) -> str:
    return "n/a" if v != v else f"{v * 100:.1f}"


def build_report(gold: dict, results: list, extra_note: str = "") -> str:
    n = len(gold)
    n_type = sum(1 for g in gold.values() if g["type"])
    gc, gt = [g["color"] for g in gold.values()], [g["type"] for g in gold.values() if g["type"]]
    parts = ["# Методы против эталона-большинства", "",
             f"Объектов в оценке: цвет n = {n}, тип n = {n_type}. Интервалы 95 %, Уилсон. "
             f"Macro-F1 по классам эталона. {extra_note}".strip(), "",
             f"Перекос эталона: black {pct(M.share(gc, 'black'))} %, "
             f"jacket {pct(M.share(gt, 'jacket'))} % (среди оценённых по типу). "
             f"Метод «всегда black» даёт accuracy цвета {pct(M.share(gc, 'black'))} %, «всегда jacket» даёт "
             f"{pct(M.share(gt, 'jacket'))} % по типу.", ""]
    if not results:
        return "\n".join(parts + ["Нет предсказаний для оценки."]) + "\n"
    best_c = max(results, key=lambda r: r[1]["color_acc"])
    rows = []
    for name, m in sorted(results, key=lambda r: -r[1]["color_acc"]):
        p_c = M.mcnemar_exact_p(m["correct_color"], best_c[1]["correct_color"])
        rows.append([name, f"{pct(m['color_acc'])} [{pct(m['color_lo'])}; {pct(m['color_hi'])}]", f"{m['color_f1']:.3f}",
                     f"{p_c:.3f}", f"{pct(m['type_acc'])} [{pct(m['type_lo'])}; {pct(m['type_hi'])}]",
                     f"{m['type_f1']:.3f}", f"{m['black_pred']:.2f}", f"{m['sec']:.2f}", m["n_missing"]])
    parts += ["## Цвет и тип", md_table(
        ["метод", "accuracy цвета, % [интервал]", "macro-F1 цвета", "p (McNemar) vs лучший", "accuracy типа, % [интервал]",
         "macro-F1 типа", "доля black у метода", "сек/кроп", "нет ответа"], rows), "",
        f"Лучший по цвету для колонки p: {best_c[0]}.", ""]
    parts += [verdict_line(results, "color", "Цвет"), "", verdict_line(
        [r for r in results if r[1]["n_type"]], "type", "Тип"), ""]
    # справка по типу: матрица лучшего метода и пара jacket/coat
    best_t = max(results, key=lambda r: r[1]["type_acc"])
    gtt, ptt = best_t[1]["gold_type"], best_t[1]["pred_type"]
    labels, cm = M.confusion(gtt, ptt)
    parts += [f"## Тип: матрица ошибок лучшего по типу метода ({best_t[0]}), строки = эталон", md_table(
        ["эталон \\ метод"] + labels, [[g] + [cm[g][p] for p in labels] for g in labels]), ""]
    gj = sum(1 for g in gtt if g == "jacket")
    gcoat = sum(1 for g in gtt if g == "coat")
    j2c = sum(1 for g, p in zip(gtt, ptt) if g == "jacket" and p == "coat")
    c2j = sum(1 for g, p in zip(gtt, ptt) if g == "coat" and p == "jacket")
    parts += ["## Справка для решения «объединять ли jacket и coat» (решение не принято)", md_table(
        ["показатель", "значение"],
        [["в эталоне jacket / coat", f"{gj} / {gcoat}"],
         [f"{best_t[0]}: jacket принят за coat / coat за jacket", f"{j2c} / {c2j}"],
         [f"{best_t[0]}: accuracy типа как есть → при слиянии", f"{pct(best_t[1]['type_acc'])} → {pct(best_t[1]['type_acc_merged'])}"]]), "",
        "Таблица ниже: accuracy типа у всех методов без слияния и со слиянием.", "",
        md_table(["метод", "accuracy типа", "со слиянием jacket+coat"],
                 [[nm, pct(m["type_acc"]), pct(m["type_acc_merged"])] for nm, m in results]), ""]
    return "\n".join(parts) + "\n"


def run(consensus, pred_globs, dataset="meva", exclude_file=None, out_md=None) -> tuple:
    exclude = load_exclude(exclude_file) if exclude_file else frozenset()
    gold = load_gold(consensus, dataset, exclude)
    if not gold:
        raise SystemExit("в эталоне нет объектов для оценки (проверь --consensus и --dataset)")
    results = []
    for pat in pred_globs:
        for pth in sorted(glob.glob(pat)):
            if "_repeat" in Path(pth).name:
                continue
            preds = load_preds(pth)
            if not any(k in preds for k in gold):
                print(f"{method_name(pth)}: нет пересечения с эталоном, пропущен")
                continue
            results.append((method_name(pth), score_method(gold, preds)))
    note = f"Исключено few-shot кропов: {len(exclude)}." if exclude else ""
    md = build_report(gold, results, note)
    if out_md:
        Path(out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(out_md).write_text(md, encoding="utf-8")
    return gold, results, md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("people", help="цвет и тип против эталона-большинства")
    p.add_argument("--consensus", default="eval/results/consensus/people_consensus.csv")
    p.add_argument("--pred", nargs="+", required=True)
    p.add_argument("--dataset", default="meva")
    p.add_argument("--exclude-file", nargs="*", default=[])
    p.add_argument("--out-md")
    a = ap.parse_args()
    print(run(a.consensus, a.pred, a.dataset, a.exclude_file or None, a.out_md)[2])


if __name__ == "__main__":
    main()
