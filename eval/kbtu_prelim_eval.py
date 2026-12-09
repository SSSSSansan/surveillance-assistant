"""T36. Предварительная оценка классификатора на КБТУ против меток каждого разметчика ОТДЕЛЬНО (эталон не согласован).

    python -m eval.kbtu_prelim_eval \
        --preds separate=kbtu_local/preds_siglip_separate_kbtu.csv multi=kbtu_local/preds_siglip_multi_kbtu.csv \
        --gold saniya=kbtu_local/gold_people_kbtu_saniya.csv aigerim=kbtu_local/gold_people_kbtu_aigerim.csv \
        --out kbtu_local/kbtu_prelim_eval.md

Предсказания: CSV-контракт eval/cascade.py (color_pred, type_pred, gender_pred). Кроп = video_id + snapshot_id + person_idx.
По каждой паре «модель × разметчик × голова»: n, accuracy с интервалом Уилсона 95 %, macro-F1 по классам эталона
(как eval.metrics.macro_f1_gold) и доля самого частого класса эталона (ориентир для малой выборки). Кропы, где разметчик
поставил visible = «не видно», не оцениваются (как в оценке на MEVA). Пустая метка эталона по голове пропускается.
Единого эталона здесь нет: это две независимые разметки, поэтому числа предварительные.
Выход (--out) с таблицей лежит в kbtu_local/ (закрыто .gitignore); в репозиторий такой файл не кладём.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.bench_common import md_table  # noqa: E402
from eval.kbtu_label import InputError, check_out_path  # noqa: E402
from eval.metrics import macro_f1_gold, wilson_interval  # noqa: E402

HEADS = ("color", "type", "gender")
SKIP_VISIBLE = ("не видно",)
NOTE = "предварительно: эталон ещё не согласован (две независимые разметки разошлись по цвету, типу и visible), n = {n}"


def _key(r):
    return (r["video_id"].strip(), str(r["snapshot_id"]).strip(), int(r["person_idx"]))


def read_csv(path):
    p = Path(path)
    if not p.is_file():
        raise InputError(f"нет файла: {p}")
    with open(p, newline="", encoding="utf-8-sig") as f:
        return [{k: (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k is not None} for r in csv.DictReader(f)]


def load_preds(path):
    return {_key(r): r for r in read_csv(path)}


def load_gold(path):
    return {_key(r): r for r in read_csv(path) if r.get("color") or r.get("type")}


def score(preds, gold, head):
    """-> dict n, acc, lo, hi, f1, top_share, skipped_visible, no_pred, no_gold или None, если нет ни одной пары."""
    g, p, skipped, no_pred, no_gold = [], [], 0, 0, 0
    for k, gr in gold.items():
        if gr.get("visible") in SKIP_VISIBLE:
            skipped += 1
            continue
        if not gr.get(head):
            no_gold += 1
            continue
        pr = preds.get(k)
        if pr is None or not pr.get(f"{head}_pred"):
            no_pred += 1
            continue
        g.append(gr[head])
        p.append(pr[f"{head}_pred"])
    n = len(g)
    if not n:
        return None
    k_ok = sum(1 for a, b in zip(g, p) if a == b)
    lo, hi = wilson_interval(k_ok, n)
    return {"n": n, "acc": k_ok / n, "lo": lo, "hi": hi, "f1": macro_f1_gold(g, p),
            "top_share": Counter(g).most_common(1)[0][1] / n, "skipped_visible": skipped, "no_pred": no_pred,
            "no_gold": no_gold}


def evaluate(preds_named, gold_named):
    """{(модель, разметчик, голова): результат или None}."""
    return {(m, who, h): score(pr, gd, h) for m, pr in preds_named.items() for who, gd in gold_named.items() for h in HEADS}


def table_md(res):
    rows = []
    for (m, who, h), s in res.items():
        if s is None:
            rows.append([m, who, h, "нет", "нет", "нет", "нет"])
        else:
            rows.append([m, who, h, s["n"], f"{100 * s['acc']:.1f} [{100 * s['lo']:.1f}; {100 * s['hi']:.1f}]",
                         f"{s['f1']:.3f}", f"{100 * s['top_share']:.1f}"])
    return md_table(["модель", "разметчик", "голова", "n", "accuracy, % [Уилсон 95 %]", "macro-F1", "самый частый класс эталона, %"], rows)


def parse_pairs(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise InputError(f"ожидалось имя=путь, получено {it!r}")
        name, path = it.split("=", 1)
        out[name] = path
    return out


def run(preds, gold, out=None, say=print):
    pn = {m: load_preds(p) for m, p in preds.items()}
    gn = {w: load_gold(p) for w, p in gold.items()}
    res = evaluate(pn, gn)
    for m, pr in pn.items():
        for w, gd in gn.items():
            say(f"{m} × {w}: кропов в разметке {len(gd)}, предсказаний {len(pr)}, нет предсказания для {len(set(gd) - set(pr))} кропов")
    n_all = max((len(g) for g in gn.values()), default=0)
    text = "\n".join([f"# SigLIP на КБТУ против меток каждого разметчика ({NOTE.format(n=n_all)})", "", table_md(res), "",
                      "Кропы с visible = «не видно» не оцениваются. "
                      "Интервалы широкие из-за малого n; сравнивать модели по этим числам нельзя без согласованного эталона.", ""])
    if out:
        check_out_path(Path(out).resolve())
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
    say(text)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Предварительная оценка на КБТУ против каждой разметчицы отдельно")
    ap.add_argument("--preds", nargs="+", required=True, help="имя=путь к CSV предсказаний")
    ap.add_argument("--gold", nargs="+", required=True, help="имя=путь к CSV разметки")
    ap.add_argument("--out", default="kbtu_local/kbtu_prelim_eval.md")
    a = ap.parse_args(argv)
    try:
        run(parse_pairs(a.preds), parse_pairs(a.gold), a.out)
    except InputError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
