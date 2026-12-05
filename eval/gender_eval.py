"""T54. Гендер: согласие разметчиков и точность VLM. «Воспринимаемый внешний признак», не личность (раздел 16 плана).

    python -m eval.gender_eval --gold "eval/gold_real/gold_people_*.csv" \
        --pred "server_runs2/flat/*_E*.jsonl" --exclude-file eval/gold_real/fewshot_examples.json \
        [--out-md eval/results/consensus/gender.md]

Вход:
  --gold  CSV разметчиков с колонкой `gender` (male / female / unknown; unknown = по кропу не определить:
          спиной, мелкий, перекрыт). Колонку добавляет страница разметки (T46). Нет колонки -> скрипт пишет
          «ждём разметку гендера» и выходит без ошибки.
  --pred  плоские предсказания VLM промпта E (`run_predictions.py crops --variant E`): строки с ключом "gender".
          Строка без gender (ответ не ok или другой промпт) считается «нет ответа» = ошибка.
Что считается:
  1. Согласие разметчиков по гендеру: пары (% совпадений, каппа Коэна), все трое согласны, распределение меток.
  2. Эталон по большинству (eval.consensus), число споров.
  3. Точность VLM против эталона: accuracy с интервалом Уилсона, macro-F1 по классам эталона, матрица ошибок,
     доля unknown у VLM и у людей, и отдельно accuracy на кропах, где эталон не unknown.
Выводы о гендере людей не делаются: числа описывают, насколько разметка и модель совпадают в оценке внешнего вида.
"""
import argparse
import glob
from collections import Counter
from pathlib import Path

from eval import metrics as M
from eval.agreement import all_raters, pairwise
from eval.bench_common import md_table
from eval.consensus import build, load_rows
from eval.score_methods import load_exclude, load_preds

LABELS = ("male", "female", "unknown")
WAIT = "Ждём разметку гендера (T54): в файлах разметки нет колонки `gender` или она пустая. Считать пока нечего."


def agreement_part(rows: list) -> list:
    g = [r for r in rows if r["gender"]]
    pw = pairwise(g, ("gender",))
    al = all_raters(g, ("gender",))
    dist = {}
    for r in g:
        dist.setdefault(r["labeler"], Counter())[r["gender"]] += 1
    parts = ["## Согласие разметчиков по гендеру",
             md_table(["пара", "общих кропов", "% совпадений", "каппа Коэна"],
                      [[x["pair"], x["n"], x["agree"], x["kappa"]] for x in pw]), "",
             md_table(["кропов с 3+ разметчиками", "доля полного согласия"], [[al[0]["n"], al[0]["all_agree"]]]), "",
             "Распределение меток по разметчикам:", "",
             md_table(["разметчик"] + list(LABELS), [[lab] + [dist[lab].get(x, 0) for x in LABELS] for lab in sorted(dist)]), ""]
    return parts


def vlm_part(cons: list, preds_by_name: dict, exclude=frozenset()) -> list:
    gold = {(c["video_id"], c["snapshot_id"], int(c["person_idx"])): c["gender_final"]
            for c in cons if c.get("gender_final") and (c["video_id"], c["snapshot_id"], int(c["person_idx"])) not in exclude}
    n_dis = sum(1 for c in cons if c.get("gender_status") == "спор")
    parts = ["## Эталон по большинству и точность VLM",
             f"Объектов с итогом по гендеру: {len(gold)}, споров (все разные): {n_dis}. Распределение эталона: "
             + ", ".join(f"{k}: {v}" for k, v in sorted(Counter(gold.values()).items())) + ".", ""]
    if not preds_by_name:
        return parts + ["Предсказаний VLM с гендером нет (нужен прогон промпта E)."]
    rows, cms = [], []
    for name, preds in sorted(preds_by_name.items()):
        keys = sorted(gold)
        gt = [gold[k] for k in keys]
        pr = [(preds[k].get("gender") if k in preds else None) for k in keys]
        k_ok = sum(1 for a, b in zip(gt, pr) if a == b)
        lo, hi = M.wilson_interval(k_ok, len(gt))
        known = [(a, b) for a, b in zip(gt, pr) if a != "unknown"]
        k_known = sum(1 for a, b in known if a == b)
        klo, khi = M.wilson_interval(k_known, len(known))
        answered = [b for b in pr if b is not None]
        rows.append([name, len(gt), f"{k_ok / len(gt) * 100:.1f} [{lo * 100:.1f}; {hi * 100:.1f}]" if gt else "n/a",
                     f"{M.macro_f1_gold(gt, pr):.3f}" if gt else "n/a",
                     f"{k_known / len(known) * 100:.1f} [{klo * 100:.1f}; {khi * 100:.1f}] (n={len(known)})" if known else "n/a",
                     f"{M.share(answered, 'unknown'):.2f}", f"{M.share(gt, 'unknown'):.2f}", sum(1 for b in pr if b is None)])
        cms.append((name, M.confusion(gt, pr)))
    parts += [md_table(["метод", "n", "accuracy, % [интервал]", "macro-F1", "accuracy, где эталон не unknown", "доля unknown у VLM",
                        "доля unknown в эталоне", "нет ответа"], rows), ""]
    for name, (labels, cm) in cms:
        parts += [f"Матрица ошибок {name} (строки = эталон):", "",
                  md_table(["эталон \\ VLM"] + labels, [[g] + [cm[g][p] for p in labels] for g in labels]), ""]
    return parts


ANCHOR_NOTE = ("**Эффект якоря.** Если разметчики проверяли ответы VLM (в копии разметки колонка `gender_hint` = vlm), "
               "значение по умолчанию в графе gender было предположением VLM, и человек менял только то, что счёл ошибкой. "
               "Тогда согласие между людьми и accuracy VLM против такого эталона завышены; цифры показывают, как часто люди "
               "не стали править ответ, а не независимую оценку. Честная проверка: слепая разметка (`gender_hint` = blind) "
               "хотя бы на части кропов.")


def hint_modes(gold_paths) -> dict:
    """Сколько файлов разметки сделано с подсказкой VLM / вслепую (по колонке gender_hint); нет колонки -> 'нет данных'."""
    import csv
    from eval.consensus import expand
    out = Counter()
    for pth in expand(gold_paths):
        with open(pth, encoding="utf-8-sig", newline="") as f:
            vals = {(r.get("gender_hint") or "").strip() for r in csv.DictReader(f)} - {""}
        out[", ".join(sorted(vals)) or "нет данных"] += 1
    return dict(out)


def run(gold_paths, pred_globs=(), exclude_file=None, out_md=None) -> str:
    rows = load_rows(gold_paths)
    if not any(r["gender"] for r in rows):
        return WAIT
    cons, _ = build(rows, genders=True)
    preds = {}
    for pat in pred_globs:
        for pth in sorted(glob.glob(pat)):
            if "_repeat" in Path(pth).name:
                continue
            p = load_preds(pth)
            if any("gender" in v for v in p.values()):
                preds[Path(pth).stem] = p
    exclude = load_exclude(exclude_file) if exclude_file else frozenset()
    modes = "; ".join(f"{k}: файлов {v}" for k, v in sorted(hint_modes(gold_paths).items()))
    md = "\n".join(["# Гендер (воспринимаемый внешний признак)", "", f"Режим разметки (gender_hint): {modes}.", "", ANCHOR_NOTE, ""]
                    + agreement_part(rows) + vlm_part(cons, preds, exclude)) + "\n"
    if out_md:
        Path(out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(out_md).write_text(md, encoding="utf-8")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", nargs="+", default=["eval/gold_real/gold_people_*.csv"])
    ap.add_argument("--pred", nargs="*", default=[])
    ap.add_argument("--exclude-file", nargs="*", default=[])
    ap.add_argument("--out-md")
    a = ap.parse_args()
    print(run(a.gold, a.pred, a.exclude_file or None, a.out_md))


if __name__ == "__main__":
    main()
