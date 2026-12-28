"""T80b. Голосование по треку по плотным кропам (правила: docs/final_protocol.md, «Дополнение T80b»).

    python -m eval.track_vote_dense --out results/track_vote.md

Берёт готовые предсказания по кропам трека (если файла нет, строка честно помечается «нет предсказаний»), голосует по правилу
протокола и считает accuracy на тех же строках gold, что и базовая линия без голосования (только строки со статусом matched).

Правило: по каждому полю (цвет, тип) самый частый ответ среди кропов трека. Ничья: SigLIP - ответ с наибольшей суммой
уверенностей (далее по алфавиту); Qwen - ответ на кропе, ближайшем по времени к кропу из gold. Ничего не подбирается.
Только агрегаты: кропы и треки в отчёт не попадают.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.final_table import FIELDS, fmt, gold_meva, norm, read_csv, read_jsonl  # noqa: E402

N_BOOT = 2000
BOOT_SEED = 0


def bootstrap_by_track(track_ids, correct):
    """Доля правильных ответов, bootstrap по трекам (кластерами): ресэмплинг уникальных треков с возвращением,
    все строки взятого трека идут вместе. track_ids, correct: параллельные списки по строкам gold.
    -> (точечная оценка, lo, hi) интервала 2,5–97,5 процентили по N_BOOT повторам, seed фиксирован."""
    by_track = defaultdict(list)
    for tid, c in zip(track_ids, correct):
        by_track[tid].append(c)
    tracks = sorted(by_track)
    if not tracks:
        return float("nan"), float("nan"), float("nan")
    point = sum(correct) / len(correct)
    rng = np.random.RandomState(BOOT_SEED)
    n = len(tracks)
    accs = []
    for _ in range(N_BOOT):
        sample = rng.randint(0, n, size=n)
        vals = [v for i in sample for v in by_track[tracks[i]]]
        accs.append(sum(vals) / len(vals))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return point, lo, hi

DATA = "data/T80_MEVA_tracks"
METHODS = [
    # имя, базовые предсказания (по кропам gold), предсказания по кропам трека, есть ли уверенности
    ("SigLIP separate", "results/cls-siglip-separate.jsonl", "results/cls-siglip-separate_dense.jsonl", True),
    ("SigLIP multi", "results/cls-siglip-multi.jsonl", "results/cls-siglip-multi_dense.jsonl", True),
    ("Qwen3.5-9B (вариант E, K=3)", "kbtu_local/vlm_local/qwen3_E_meva_test.jsonl", "kbtu_local/vlm_local/qwen3_E_meva_t80_k3.jsonl", False),
]


def vote(items, field, use_conf, gold_t):
    """items: [(t, {color, type, conf_color, conf_type})] -> победитель или None.
    SigLIP: частота, затем сумма уверенностей, затем алфавит. Qwen: частота, затем ближайший по времени к кропу gold."""
    answers = [(t, r[field], r.get("conf_" + field)) for t, r in items if r.get(field)]
    if not answers:
        return None
    cnt = Counter(a for _, a, _ in answers)
    top = max(cnt.values())
    tied = sorted(a for a, n in cnt.items() if n == top)
    if len(tied) == 1:
        return tied[0]
    if use_conf:
        s = {a: sum((c or 0.0) for _, x, c in answers if x == a) for a in tied}
        best = max(s.values())
        return sorted(a for a in tied if s[a] == best)[0]
    cand = [(abs(t - gold_t), a) for t, a, _ in answers if a in tied]
    return min(cand)[1]


def load_rows(map_path, index_path):
    rows = [r for r in read_csv(map_path) if r["status"] == "matched"]
    idx = json.load(open(index_path, encoding="utf-8"))
    by_track = defaultdict(list)
    for c in idx:
        by_track[(c["video_id"], int(c["track_id"]))].append(c)
    return rows, by_track


def run(args):
    root = ROOT
    R = lambda p: root / p
    gold = gold_meva(str(R("eval/gold_real/gold_people_*.csv")))
    rows, by_track = load_rows(R(f"{DATA}/track_to_gold.csv"), R(f"{DATA}/crops_index.json"))
    gkeys = [(r["video_id"], r["snapshot_id"], int(r["person_idx"])) for r in rows]
    track_of = {(r["video_id"], r["snapshot_id"], int(r["person_idx"])): (r["video_id"], int(r["track_id"])) for r in rows}
    n_tracks = len({(r["video_id"], int(r["track_id"])) for r in rows})
    L = ["# Голосование по треку (T80b)", "",
         "Правила: `docs/final_protocol.md`, «Дополнение T80b». Оцениваются только строки gold со статусом `matched` "
         f"({len(rows)} строк, {n_tracks} разных треков). Базовая линия: те же строки без голосования. Эталон: большинство 2 из 3, ничья пропущена.", "",
         "Строки одного трека получают один и тот же голос и не независимы, поэтому интервалы Уилсона по строкам занижают неопределённость. "
         f"Кроме Уилсона по строкам показан bootstrap по трекам (кластерами, {N_BOOT} повторов, seed {BOOT_SEED}); выводы о голосовании опираются на него.", "",
         "| метод | цвет accuracy [Уилсон 95 %] | bootstrap по трекам [95 %] | n цвет | тип accuracy [Уилсон 95 %] | bootstrap по трекам [95 %] | n тип | кропов на трек (медиана / максимум) | исправлено / испорчено голосованием (цвет; тип) |",
         "|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for name, base_p, dense_p, use_conf in METHODS:
        if not R(base_p).exists():
            L.append(f"| {name} | нет базовых предсказаний `{base_p}` | | | | | | | |")
            continue
        base = read_jsonl(str(R(base_p)))
        res = {}
        boot = {}
        for fld in FIELDS:
            ks = [k for k in gkeys if gold.get(k, {}).get(fld)]
            correct_v = [int((base.get(k) or {}).get(fld) == gold[k][fld]) for k in ks]
            correct_k = [track_of[k] for k in ks]
            res[fld] = (sum(correct_v), len(ks))
            boot[fld] = bootstrap_by_track(correct_k, correct_v)
        c, nc = fmt(res["color"])
        t, nt = fmt(res["type"])
        bc = f"{100 * boot['color'][0]:.1f} % [{100 * boot['color'][1]:.1f}; {100 * boot['color'][2]:.1f}]"
        bt = f"{100 * boot['type'][0]:.1f} % [{100 * boot['type'][1]:.1f}; {100 * boot['type'][2]:.1f}]"
        L.append(f"| {name} без голосования | {c} | {bc} | {nc} | {t} | {bt} | {nt} | 1 | - |")
        if not R(dense_p).exists():
            L.append(f"| {name} + vote | **нет предсказаний** `{dense_p}` (прогон ещё не сделан) | | | | | | | |")
            notes.append(f"{name}: файла `{dense_p}` нет, строка с голосованием не посчитана.")
            continue
        dense = {}
        for line in open(R(dense_p), encoding="utf-8"):
            d = json.loads(line)
            rec = d.get("record") or d
            if d.get("status", "ok") != "ok":
                continue
            dense[d["crop_id"]] = {"color": norm(rec.get("color")), "type": norm(rec.get("type")),
                                   "conf_color": rec.get("conf_color"), "conf_type": rec.get("conf_type")}
        vres = {f: [0, 0] for f in FIELDS}
        vcorrect = {f: [] for f in FIELDS}
        vtracks = {f: [] for f in FIELDS}
        fixed = {f: 0 for f in FIELDS}
        broke = {f: 0 for f in FIELDS}
        used, no_pred = [], 0
        for r in rows:
            k = (r["video_id"], r["snapshot_id"], int(r["person_idx"]))
            tid = (r["video_id"], int(r["track_id"]))
            items = [(c["t"], dense[c["crop_id"]]) for c in by_track[tid] if c["crop_id"] in dense]
            used.append(len(items))
            if not items:
                no_pred += 1
            gt = float(r["t"])
            for fld in FIELDS:
                g = gold.get(k, {}).get(fld)
                if not g:
                    continue
                v = vote(items, fld, use_conf, gt)
                vres[fld][1] += 1
                right = v == g
                vres[fld][0] += right
                vcorrect[fld].append(int(right))
                vtracks[fld].append(tid)
                b = (base.get(k) or {}).get(fld) == g
                fixed[fld] += (right and not b)
                broke[fld] += (b and not right)
        used_nz = sorted(u for u in used if u)
        med = used_nz[len(used_nz) // 2] if used_nz else 0
        c, nc = fmt(tuple(vres["color"]))
        t, nt = fmt(tuple(vres["type"]))
        vboot = {fld: bootstrap_by_track(vtracks[fld], vcorrect[fld]) for fld in FIELDS}
        vbc = f"{100 * vboot['color'][0]:.1f} % [{100 * vboot['color'][1]:.1f}; {100 * vboot['color'][2]:.1f}]"
        vbt = f"{100 * vboot['type'][0]:.1f} % [{100 * vboot['type'][1]:.1f}; {100 * vboot['type'][2]:.1f}]"
        L.append(f"| {name} + vote | {c} | {vbc} | {nc} | {t} | {vbt} | {nt} | {med} / {max(used_nz) if used_nz else 0} | "
                 f"цвет +{fixed['color']} / −{broke['color']}; тип +{fixed['type']} / −{broke['type']} |")
        if no_pred:
            notes.append(f"{name}: у {no_pred} из {len(rows)} строк у трека нет ни одного предсказания; в голосовании они считаются ошибкой.")
    if notes:
        L += ["", "Замечания:"] + [f"- {x}" for x in notes]
    L += ["", "Ограничения: 2 видео, треки не равны людям (фрагментация, смешение), кропы из других моментов времени могут показывать другую одежду или ракурс. "
          "Разница в несколько пунктов не доказана."]
    out = R(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/track_vote.md")
    run(ap.parse_args())
