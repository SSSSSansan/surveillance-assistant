"""Agreement between labelers: % of equal labels and Cohen's kappa, for pairs of labelers.

    python -m eval.agreement --people "eval/gold_real/gold_people_*.csv" --frames "eval/gold/gold_frames_*.csv" [--out report.md]

--people / --frames take several files or globs (one file per labeler is fine). The field `gender` is added to the
comparison automatically when at least one file has it (stage 4, T54).
Only objects labelled by BOTH raters of a pair are used (stage 4: all three label the same 303 crops).
Low agreement is not a failure: it is the ceiling of accuracy for any model, and it goes to the report.
"""
import argparse
import glob
import itertools
from collections import defaultdict

from eval import metrics
from eval.bench_common import SYNTH_BANNER, is_synthetic, md_table, people_key, read_csv

FIELDS = ("color", "type", "visible")


def pairwise(rows: list, fields=FIELDS) -> list:
    """rows = gold_people rows (all labelers). -> list of dicts, one per (pair, field)."""
    by_labeler = defaultdict(dict)
    for r in rows:
        by_labeler[r["labeler"]][people_key(r)] = r
    out = []
    for a, b in itertools.combinations(sorted(by_labeler), 2):
        common = sorted(set(by_labeler[a]) & set(by_labeler[b]))
        for f in fields:
            xs = [by_labeler[a][k][f] for k in common]
            ys = [by_labeler[b][k][f] for k in common]
            n = len(common)
            out.append({"pair": f"{a} vs {b}", "field": f, "n": n,
                        "agree": (sum(1 for x, y in zip(xs, ys) if x == y) / n) if n else float("nan"),
                        "kappa": metrics.cohen_kappa(xs, ys)})
    return out


def all_raters(rows: list, fields=FIELDS) -> list:
    """Share of objects where ALL raters who labelled the object agree (objects with >= 3 raters only)."""
    by_key = defaultdict(list)
    for r in rows:
        by_key[people_key(r)].append(r)
    out = []
    for f in fields:
        objs = [rs for rs in by_key.values() if len(rs) >= 3]
        full = sum(1 for rs in objs if len({r[f] for r in rs}) == 1)
        out.append({"field": f, "n": len(objs), "all_agree": full / len(objs) if objs else float("nan")})
    return out


def frames_pairwise(rows: list) -> list:
    by_labeler = defaultdict(dict)
    for r in rows:
        by_labeler[r["labeler"]][(r["video_id"], r["snapshot_id"])] = int(float(r["true_people_count"]))
    out = []
    for a, b in itertools.combinations(sorted(by_labeler), 2):
        common = sorted(set(by_labeler[a]) & set(by_labeler[b]))
        d = [abs(by_labeler[a][k] - by_labeler[b][k]) for k in common]
        n = len(common)
        out.append({"pair": f"{a} vs {b}", "n": n,
                    "exact": sum(1 for x in d if x == 0) / n if n else float("nan"),
                    "mean_abs_diff": sum(d) / n if n else float("nan")})
    return out


def frames_all_three(rows: list) -> dict:
    """Frames labelled by 3+ raters: share where all agree, mean spread (max - min) of the counts."""
    by_key = defaultdict(dict)
    for r in rows:
        by_key[(r["video_id"], r["snapshot_id"])][r["labeler"]] = int(float(r["true_people_count"]))
    full = [v for v in by_key.values() if len(v) >= 3]
    n = len(full)
    return {"n": n, "all_equal": sum(1 for v in full if len(set(v.values())) == 1) / n if n else float("nan"),
            "mean_spread": sum(max(v.values()) - min(v.values()) for v in full) / n if n else float("nan")}


def expand(paths) -> list:
    if isinstance(paths, (str, bytes)) or not hasattr(paths, "__iter__"):
        paths = [paths]
    out = []
    for p in paths:
        hit = sorted(glob.glob(str(p)))
        out += hit if hit else [str(p)]
    return out


def read_many(paths) -> list:
    """Several CSVs -> one list of rows; a file without a `labeler` column gets its file name as the labeler."""
    from pathlib import Path
    rows = []
    for one in expand(paths):
        for r in read_csv(one):
            r.setdefault("labeler", Path(one).stem)
            if not r.get("labeler"):
                r["labeler"] = Path(one).stem
            rows.append(r)
    return rows


def build_report(people_rows: list, frame_rows: list) -> str:
    vids = {r["video_id"] for r in people_rows} | {r["video_id"] for r in frame_rows}
    parts = ["# Согласие разметчиков\n"]
    if is_synthetic(*vids):
        parts.append(SYNTH_BANNER)
    if not people_rows and not frame_rows:
        parts.append("Разметки пока нет (в файлах только заголовки).")
        return "\n".join(parts)
    fields = FIELDS + (("gender",) if any(r.get("gender") for r in people_rows) else ())
    people_rows = [r for r in people_rows if r.get("color") or r.get("gender")]  # drop rows nobody filled in
    pw = pairwise(people_rows, fields)
    if pw:
        parts += ["## Кропы: пары разметчиков", md_table(
            ["пара", "поле", "общих кропов", "% совпадений", "каппа Коэна"],
            [[r["pair"], r["field"], r["n"], r["agree"], r["kappa"]] for r in pw]), ""]
    al = all_raters(people_rows, fields)
    if any(r["n"] for r in al):
        parts += ["## Кропы: все трое согласны", md_table(
            ["поле", "кропов с 3+ разметчиками", "доля полного согласия"],
            [[r["field"], r["n"], r["all_agree"]] for r in al]), ""]
    fp = frames_pairwise(frame_rows)
    f3 = frames_all_three(frame_rows)
    if f3["n"]:
        parts += ["## Кадры: все трое", md_table(
            ["кадров с 3 разметчиками", "доля кадров, где все трое дали одно число", "средний разброс (max - min)"],
            [[f3["n"], f3["all_equal"], f3["mean_spread"]]]), ""]
    if fp:
        parts += ["## Кадры: число людей", md_table(
            ["пара", "общих кадров", "точное совпадение", "средняя разница по модулю"],
            [[r["pair"], r["n"], r["exact"], r["mean_abs_diff"]] for r in fp]), ""]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--people", nargs="+", default=["eval/gold/gold_people.csv"])
    ap.add_argument("--frames", nargs="+", default=["eval/gold/gold_frames.csv"])
    ap.add_argument("--out", default=None, help="write the markdown report here too")
    a = ap.parse_args()
    report = build_report(read_many(a.people), read_many(a.frames))
    print(report)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(report)


if __name__ == "__main__":
    main()
