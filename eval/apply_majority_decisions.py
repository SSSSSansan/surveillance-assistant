"""Разрешение спорных полей разметки кропов КБТУ большинством (2 из 3): Сания + Айгерим + третий
разметчик (Арай, заполняет kbtu_disputes_for_third.csv).

    python -m eval.apply_majority_decisions --saniya kbtu_local/gold_people_kbtu_saniya.csv \
        --aigerim kbtu_local/gold_people_kbtu_aigerim.csv --disputes kbtu_local/kbtu_disputes.csv \
        --third kbtu_local/kbtu_disputes_for_third.csv --out kbtu_local/kbtu_disputes_resolved.csv

Для каждой спорной строки kbtu_disputes.csv (video_id, snapshot_id, person_idx, поле) берёт значения
Сании и Айгерим из их полных CSV (по (video_id, snapshot_id, person_idx)) и значение третьего -- из
--third по (crop_id, поле) (crop_id = snapshot_id_pNN). Сравнение без регистра и крайних пробелов;
пустое значение третьего (ещё не заполнено) в голосовании не участвует.

Правило: если совпадают хотя бы 2 из 3 непустых значений -- решение = это значение (как записано у
первого из совпавших источников, в порядке третий/Айгерим/Сания). Иначе (меньше 2 непустых значений,
или все разные) -- решение пусто, строка попадает в список нерешённых (печатается в конце и в колонку
"причина" выходного файла).

Оригиналы (kbtu_disputes.csv, kbtu_disputes_for_third.csv, обе CSV разметчиков) не изменяются.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def crop_id_of(snapshot_id, person_idx) -> str:
    return f"{snapshot_id}_p{int(person_idx):02d}"


def norm(v):
    if v is None:
        return None
    v = str(v).strip()
    return v.lower() if v else None


def load_full(path) -> dict:
    """video_id,snapshot_id,person_idx,color,color_2,type,visible,... -> {(video_id,snapshot_id,person_idx): row}"""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["video_id"], r["snapshot_id"], str(int(r["person_idx"])))
            out[key] = r
    return out


def load_third(path) -> dict:
    """crop_id,video_id,поле,значение_третьего -> {(crop_id, поле): значение_третьего}"""
    out = {}
    if not Path(path).is_file():
        return out
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[(r["crop_id"], r["поле"])] = r.get("значение_третьего", "")
    return out


def load_disputes(path) -> list:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def resolve_row(val_s, val_a, val_t):
    """-> (решение или '', причина если не решено)"""
    raw = {"saniya": val_s, "aigerim": val_a, "third": val_t}
    votes = [(k, v) for k, v in raw.items() if norm(v) is not None]
    if len(votes) < 2:
        return "", "недостаточно непустых ответов (<2)"
    counts = Counter(norm(v) for _, v in votes)
    top_norm, top_n = counts.most_common(1)[0]
    if top_n < 2:
        reason = "все ответы разные" if len(votes) == 3 else "2 непустых ответа, и они разные"
        return "", reason
    for _, v in votes:
        if norm(v) == top_norm:
            return v, ""
    return "", "все ответы разные"  # не должно случиться


def apply_majority(saniya_path, aigerim_path, disputes_path, third_path, out_path) -> dict:
    saniya = load_full(saniya_path)
    aigerim = load_full(aigerim_path)
    third = load_third(third_path)
    disputes = load_disputes(disputes_path)

    out_rows, unresolved = [], []
    for r in disputes:
        key = (r["video_id"], r["snapshot_id"], str(int(r["person_idx"])))
        field = r["поле"]
        crop_id = crop_id_of(r["snapshot_id"], r["person_idx"])
        val_s = (saniya.get(key) or {}).get(field)
        val_a = (aigerim.get(key) or {}).get(field)
        val_t = third.get((crop_id, field))
        decision, reason = resolve_row(val_s, val_a, val_t)
        out_rows.append({
            "crop_id": crop_id, "video_id": r["video_id"], "поле": field,
            "значение_Сании": val_s or "", "значение_Айгерим": val_a or "",
            "значение_третьего": val_t or "", "решение": decision, "причина_нерешённости": reason,
        })
        if not decision:
            unresolved.append((crop_id, field, reason))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop_id", "video_id", "поле", "значение_Сании", "значение_Айгерим",
                                            "значение_третьего", "решение", "причина_нерешённости"])
        w.writeheader()
        w.writerows(out_rows)
    return {"n_total": len(out_rows), "n_resolved": len(out_rows) - len(unresolved), "unresolved": unresolved}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saniya", required=True)
    ap.add_argument("--aigerim", required=True)
    ap.add_argument("--disputes", required=True)
    ap.add_argument("--third", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = apply_majority(a.saniya, a.aigerim, a.disputes, a.third, a.out)
    print(f"спорных строк: {res['n_total']}, решено большинством: {res['n_resolved']}, "
          f"не решено: {len(res['unresolved'])}")
    if res["unresolved"]:
        print("нерешённые (crop_id, поле, причина):")
        for crop_id, field, reason in res["unresolved"]:
            print(f"  {crop_id} {field}: {reason}")
    print(f"записано: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
