"""T64. Сводная таблица обученных моделей: точность по атрибутам, скорость, размер, память.
Группы "separate" (три отдельные модели одного запуска) сворачиваются в одну строку: размер и время складываются
(три прохода), память берётся максимальная.

    python -m ml.summarize_models                      # все models/*/
    python -m ml.summarize_models --models-dir models --out results/stage4_models.md

Читать так: интервалы Уилсона 95% в metrics.json; если два варианта различаются меньше интервала, "лучше" не писать.
В строки M1 / M2 / VLM / люди эту таблицу не добавляет: их цифры даёт eval.score_methods (Сания).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def fmt(m, k="accuracy"):
    return f"{m[k]:.3f}" if m else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--out", default="results/stage4_models.md")
    a = ap.parse_args()
    groups = defaultdict(list)
    for d in sorted(Path(a.models_dir).glob("*/metrics.json")):
        cfg = json.loads((d.parent / "config.json").read_text(encoding="utf-8"))
        met = json.loads(d.read_text(encoding="utf-8"))
        groups[cfg.get("group") or cfg["model_id"]].append((cfg, met))
    if not groups:
        raise SystemExit(f"в {a.models_dir} нет обученных моделей")
    head = ("| запуск | рецепт | моделей | цвет acc [95%] | цвет F1 | тип acc [95%] | тип F1 | гендер acc [95%] | "
            "мс/кроп (b=1) | размер, МБ | память инфер., МБ | wb | n тест |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    for g, lst in groups.items():
        t = {}
        for cfg, met in lst:
            t.update(met["test"])
        ms = sum(m["latency"]["ms_per_crop_b1"] for _, m in lst)
        mb = sum(m["size_mb"] for _, m in lst)
        vr = [m["latency"].get("vram_inference_mb") for _, m in lst if m["latency"].get("vram_inference_mb")]

        def ci(a_):
            m = t.get(a_)
            return f"{m['accuracy']:.3f} [{m['acc_ci95'][0]:.2f}-{m['acc_ci95'][1]:.2f}]" if m else "-"
        c0 = lst[0][0]
        rows.append(f"| {g} | {c0['recipe']}/{c0['mode']} ({c0['arch']}) | {len(lst)} | {ci('color')} | {fmt(t.get('color'), 'macro_f1')} | "
                    f"{ci('type')} | {fmt(t.get('type'), 'macro_f1')} | {ci('gender')} | {ms:.1f} | {mb:.0f} | "
                    f"{(max(vr) if vr else 0):.0f} | {c0.get('wb')} | {max(m['n'] for m in t.values()) if t else '-'} |")
    md = head + "\n".join(rows) + "\n\nИнтервалы: Уилсон 95%. Эталон: большинство троих разметчиков. Память: пик на инференсе (batch 32) только на GPU, на CPU пусто (0).\n"
    print(md)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
