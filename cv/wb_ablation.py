"""T58. Влияет ли нормализация баланса белого на M1 (цвет по пикселям)? Меряем на эталоне (большинство троих).

    python -m cv.wb_ablation --index data/video1/crops/video1_crops_index.json data/video2/crops/video2_crops_index.json
Прогоняет cv.color_hist.HistColorDescriber для: без коррекции, gray_world 0.5 и 1.0 (встроенная в M1),
а также внешней нормализации cv.crop_flags.normalize_wb (gray_world / shades_of_gray) ПЕРЕД M1 с wb_alpha=0.
Печатает accuracy цвета с 95% интервалом Уилсона: всего, на "лёгких" и на "сложных" (hard) кропах, плюс долю black.
Пишет results/wb_ablation.md. Разницу меньше интервала победой не называем (раздел 12 плана).
Нужен индекс с флагами (запусти cv.crop_flags или cv.make_crops), иначе столбец "сложные" пустой.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.color_hist import HistColorDescriber  # noqa: E402
from cv.crop_flags import normalize_wb  # noqa: E402
from cv.imgio import imread  # noqa: E402
from eval.metrics import macro_f1  # noqa: E402
from ml.gold import get_gold  # noqa: E402
from ml.metrics import wilson  # noqa: E402

VARIANTS = [("без коррекции", dict(wb_alpha=0.0), ("none", 0.0)),
            ("M1 gray_world 0.5 (как сейчас)", dict(wb_alpha=0.5), ("none", 0.0)),
            ("M1 gray_world 1.0", dict(wb_alpha=1.0), ("none", 0.0)),
            ("внешний gray_world 0.5", dict(wb_alpha=0.0), ("gray_world", 0.5)),
            ("внешний shades_of_gray 0.5", dict(wb_alpha=0.0), ("shades_of_gray", 0.5)),
            ("внешний shades_of_gray 1.0", dict(wb_alpha=0.0), ("shades_of_gray", 1.0))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--out", default="results/wb_ablation.md")
    a = ap.parse_args()
    gold = get_gold(verbose=True)  # тот же эталон и те же few-shot исключения, что в таблицах Сании
    items = []
    for pat in a.index:
        for p in sorted(glob.glob(pat)):
            for c in json.loads(Path(p).read_text(encoding="utf-8")):
                k = (c["video_id"], c["snapshot_id"], c["person_idx"])
                if c.get("kept") and k in gold and gold[k]["color"]:
                    items.append((c, gold[k]["color"]))
    if not items:
        raise SystemExit("нет пересечения индекса с эталоном: проверь --index и запуск из корня репозитория")
    imgs = [imread(c["path"]) for c, _ in items]
    print(f"кропов с эталоном цвета: {len(items)}")
    rows, oks = [], []
    for name, kw, (wm, wa) in VARIANTS:
        d = HistColorDescriber(**kw)
        pred = [d.describe(normalize_wb(im, wm, wa) if wm != "none" else im)["color"] for im in imgs]
        ok = [p == g for p, (_, g) in zip(pred, items)]
        oks.append(ok)
        easy = [o for o, (c, _) in zip(ok, items) if c.get("hard") is False]
        hard = [o for o, (c, _) in zip(ok, items) if c.get("hard") is True]

        def fmt(x):
            if not x:
                return "-"
            lo, hi = wilson(sum(x), len(x))
            return f"{sum(x) / len(x):.3f} [{lo:.2f}-{hi:.2f}] n={len(x)}"
        b = sum(1 for o, o0 in zip(ok, oks[0]) if o and not o0)  # стало верно
        c = sum(1 for o, o0 in zip(ok, oks[0]) if o0 and not o)  # стало неверно
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        vs = "база" if len(oks) == 1 else f"+{b} / -{c}, p={p:.3f}"
        f1 = macro_f1([g for _, g in items], pred)
        rows.append((name, fmt(ok), f"{f1:.3f}", fmt(easy), fmt(hard), f"{pred.count('black') / len(pred):.2f}", vs))
    head = "| вариант | accuracy цвета (все) | macro-F1 | лёгкие | сложные | доля black в ответах | против \"без коррекции\" (парно: стало верно / неверно, критерий знаков) |\n|---|---|---|---|---|---|---|\n"
    md = head + "\n".join("| " + " | ".join(r) + " |" for r in rows)
    gb = sum(g == "black" for _, g in items) / len(items)
    md += (f"\n\nТривиальная база «всегда black»: accuracy {gb:.3f} (доля black в эталоне). Любой вариант ниже этого числа хуже, чем не отвечать вовсе: "
           f"смотри на macro-F1. Интервал: 95% Уилсон. Парное сравнение: критерий знаков по тем же кропам; вариантов сравнивается {len(VARIANTS) - 1}, "
           f"при поправке Бонферрони порог p = {0.05 / (len(VARIANTS) - 1):.3f}. Эталон: консенсус Сании, n = {len(items)}.\n")
    print(md)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
