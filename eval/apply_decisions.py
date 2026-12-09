"""T52: применить ручные решения (колонка decision в people_disputes.csv) к файлу консенсуса.

    python -m eval.apply_decisions --consensus eval/results/consensus_gender/people_consensus.csv \
        --disputes eval/results/consensus/people_disputes.csv

Для каждой строки disputes с непустым decision: <field>_final = decision, <field>_status = "решено вручную".
Исходные голоса (<field>_votes) не трогаются. Если голоса в disputes и в файле консенсуса не совпадают, строка
пропускается и попадает в отчёт (решение принято по другим голосам). Печатает, сколько применено и что осталось спорным.
"""
import argparse
import csv
from pathlib import Path

MANUAL = "решено вручную"
DISPUTE = "спор"
FIELDS = ("color", "type", "gender")


def apply(consensus_path, disputes_path, out_path=None):
    with open(consensus_path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        header = rd.fieldnames
        rows = list(rd)
    with open(disputes_path, newline="", encoding="utf-8-sig") as f:
        disputes = list(csv.DictReader(f))
    index = {(r["dataset"], r["video_id"], r["snapshot_id"], r["person_idx"]): r for r in rows}
    applied, skipped = 0, []
    for d in disputes:
        dec = (d.get("decision") or "").strip()
        if not dec:
            skipped.append((d, "decision пустой"))
            continue
        row = index.get((d["dataset"], d["video_id"], d["snapshot_id"], str(d["person_idx"])))
        fld = d["field"]
        if row is None or fld not in FIELDS or f"{fld}_votes" not in row:
            skipped.append((d, "нет такой строки или поля в консенсусе"))
            continue
        if row[f"{fld}_votes"] != d["votes"]:
            skipped.append((d, "голоса не совпадают"))
            continue
        row[f"{fld}_final"] = dec
        row[f"{fld}_status"] = MANUAL
        applied += 1
    out = Path(out_path or consensus_path)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    left = {fld: sum(1 for r in rows if r.get(f"{fld}_status") == DISPUTE and not r.get(f"{fld}_final"))
            for fld in FIELDS if f"{fld}_status" in header}
    return {"applied": applied, "skipped": skipped, "unresolved": left, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--consensus", default="eval/results/consensus_gender/people_consensus.csv")
    ap.add_argument("--disputes", default="eval/results/consensus/people_disputes.csv")
    ap.add_argument("--out", default=None, help="по умолчанию перезаписывает --consensus")
    a = ap.parse_args()
    res = apply(a.consensus, a.disputes, a.out)
    print(f"применено решений: {res['applied']}; пропущено: {len(res['skipped'])}")
    for d, why in res["skipped"]:
        print("  пропуск:", d["video_id"], d["snapshot_id"], d["person_idx"], d["field"], "-", why)
    print("спор без решения (поле: строк):", res["unresolved"])


if __name__ == "__main__":
    main()
