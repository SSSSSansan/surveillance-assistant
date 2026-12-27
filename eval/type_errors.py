"""Описание ошибок по типу одежды на MEVA test (только описание, ничего не подбирается).

    python -m eval.type_errors --out results/type_errors.md

Предсказания: results/cls-siglip-separate.jsonl и kbtu_local/vlm_local/qwen3_E_meva_test.jsonl.
Эталон: большинство 2 из 3 (ничья пропускается), как в eval/final_table.py.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.final_table import gold_meva, read_jsonl  # noqa: E402

TEXT = """## Почему так может быть (описание, не вывод и не основание что-то менять)

Это предположения по таблицам выше, причины отдельно не проверялись.

Куртка в эталоне встречается чаще всего (около 58 % кропов), поэтому «куртка» для классификатора самый безопасный ответ,
и SigLIP чаще всего выбирает именно её, даже когда человек видит пальто, свитер, рубашку или футболку. Кропы небольшие
(у 86 из 295 людей высота рамки меньше 150 пикселей, по `metrics.json` SigLIP), а пальто и куртку, свитер и худи и на хорошем снимке легко спутать:
граница между этими словами у людей тоже нечёткая (разметчики расходились по типу в 17 из 303 случаев). Qwen устроен
иначе: он не знает, что куртки в этой сцене самые частые, и по виду ткани и покрою часто говорит «свитер» там, где
человек поставил «куртка». Поэтому ошибки у моделей разные: SigLIP «сваливает всё в куртку», Qwen «тянет всё в свитер».
Редкие классы (худи, футболка, рубашка) в эталоне встречаются по 8–20 раз, поэтому по ним интервалы очень широкие
и выводить из них что-то нельзя.
"""


def matrix(gold, pred, labels):
    cm = {g: Counter() for g in labels}
    for k, g in gold.items():
        t = g.get("type")
        if t:
            cm[t][pred[k]["type"]] += 1
    return cm


def md_matrix(cm, labels):
    cols = labels
    lines = ["| эталон \\ предсказание | " + " | ".join(cols) + " | всего |", "|---|" + "---|" * (len(cols) + 1)]
    for g in labels:
        tot = sum(cm[g].values())
        if tot == 0:
            continue
        lines.append(f"| **{g}** | " + " | ".join(str(cm[g][p]) if cm[g][p] else "·" for p in cols) + f" | {tot} |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/type_errors.md")
    a = ap.parse_args()
    R = lambda p: str(ROOT / p)
    gold = gold_meva(R("eval/gold_real/gold_people_*.csv"))
    gold = {k: v for k, v in gold.items() if v.get("type")}
    models = [("SigLIP separate", read_jsonl(R("results/cls-siglip-separate.jsonl"))),
              ("Qwen3.5-9B (вариант E)", read_jsonl(R("kbtu_local/vlm_local/qwen3_E_meva_test.jsonl")))]
    labels = sorted({g["type"] for g in gold.values()} | {m[k]["type"] for _, m in models for k in gold},
                    key=lambda t: -Counter(g["type"] for g in gold.values())[t])
    n = len(gold)
    L = ["# Ошибки по типу одежды, MEVA test", "",
         f"Эталон: большинство 2 из 3 разметчиков, n = {n} кропов (ничья пропущена). Строки: что в эталоне, столбцы: что ответила модель. "
         "Только описание, по результатам ничего не подбиралось и не менялось.", "",
         "Доли классов в эталоне: " + ", ".join(f"{t} {c}" for t, c in Counter(g["type"] for g in gold.values()).most_common()) + ".", ""]
    for name, pred in models:
        cm = matrix(gold, pred, labels)
        ok = sum(cm[t][t] for t in labels)
        conf = Counter({(g, p): c for g in labels for p, c in cm[g].items() if p != g})
        L += [f"## {name}", "", f"Верно {ok} из {n} ({100 * ok / n:.1f} %).", ""]
        L += md_matrix(cm, labels)
        L += ["", "Самые частые путаницы (эталон → ответ модели, число кропов):", ""]
        for (g, p), c in conf.most_common(5):
            L.append(f"- {g} → {p}: {c}")
        share = Counter(pred[k]["type"] for k in gold)
        L += ["", "Как часто модель отвечает каждым классом (на тех же кропах): " + ", ".join(f"{t} {c}" for t, c in share.most_common()) + ".", ""]
    L.append(TEXT)
    Path(R(a.out)).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
