"""T52. Эталон по нескольким разметчикам: большинство по цвету, типу, гендеру (и visible).

    python -m eval.consensus --gold "eval/gold_real/gold_people_*.csv" --out-dir eval/results/consensus

Вход: CSV разметчиков (по файлу на человека или общий), колонки как в eval/gold_real:
  video_id, snapshot_id, person_idx, color, color_2, type, visible, box_h, labeler [, gender] [, dataset]
  (clothing_color / clothing_type принимаются вместо color / type; dataset нет -> "meva";
   labeler нет -> имя файла; gender нет ни в одном файле -> поле пропускается).
Значение берётся по большинству: у значения строго больше голосов, чем у остальных, и голосов не меньше двух.
Статусы поля: "единогласно" (все, кто ответил, дали одно), "большинство" (2 из 3), "спор" (все разные,
или двое ответили по-разному), "один разметчик" (ответил один), "нет" (никто не ответил).
При "спор" итоговое значение ПУСТОЕ: ничего не выбираем и исходные метки не затираем.
Выход (исходные CSV не меняются; писать в папку с маской gold_people_*.csv скрипт отказывается):
  <out-dir>/people_consensus.csv  по строке на человека: итог и голоса по каждому полю
  <out-dir>/people_disputes.csv   по строке на спорное поле: голоса каждого разметчика, пустая колонка decision
                                  (вход для экрана разрешения расхождений T59)
  <out-dir>/consensus_summary.md  сколько единогласных / большинство / споров по полям
Гендер везде = «воспринимаемый внешний признак» (male / female / unknown), не личность (раздел 16 плана).
"""
import argparse
import csv
import fnmatch
import glob
from collections import Counter, OrderedDict
from pathlib import Path

from eval.bench_common import md_table

FIELDS = ("color", "type", "gender", "visible")
DISPUTE = "спор"
UNANIMOUS, MAJORITY, SINGLE, NONE_ = "единогласно", "большинство", "один разметчик", "нет"
DISPUTE_FIELDS = ("color", "type", "gender")  # визуальные поля, споры по которым идут в очередь T59


def expand(paths) -> list:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out = []
    for p in paths:
        hit = sorted(glob.glob(str(p)))
        out += hit if hit else [str(p)]
    return out


def load_rows(paths) -> list:
    """Все файлы -> список dict с ключами color/type/gender/visible/labeler/dataset/key. Пустые строки пропускаются."""
    rows = []
    for one in expand(paths):
        with open(one, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                r = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k is not None}
                r["color"] = r.get("color") or r.get("clothing_color") or ""
                r["type"] = r.get("type") or r.get("clothing_type") or ""
                r["gender"] = r.get("gender") or ""
                r["visible"] = r.get("visible") or ""
                r["labeler"] = r.get("labeler") or Path(one).stem
                r["dataset"] = r.get("dataset") or "meva"
                if not (r["color"] or r["type"] or r["gender"]):
                    continue  # строка ещё не размечена
                r["key"] = (r["dataset"], r["video_id"], str(r["snapshot_id"]).strip(), int(r["person_idx"]))
                rows.append(r)
    return rows


def vote(pairs: list) -> tuple:
    """pairs = [(labeler, value)]; пустые значения не голосуют. -> (итог или "", статус, "Имя=значение|...")."""
    given = [(lab, v) for lab, v in pairs if v not in (None, "")]
    votes = "|".join(f"{lab}={v}" for lab, v in sorted(given))
    if not given:
        return "", NONE_, votes
    if len(given) == 1:
        return given[0][1], SINGLE, votes
    cnt = Counter(v for _, v in given).most_common()
    top, n_top = cnt[0]
    if len(cnt) == 1:
        return top, UNANIMOUS, votes
    if n_top >= 2 and n_top > cnt[1][1]:
        return top, MAJORITY, votes
    return "", DISPUTE, votes


def build(rows: list, genders: bool = None) -> tuple:
    """-> (consensus rows, dispute rows). genders=None: считать гендер, если он есть хотя бы в одной строке."""
    if genders is None:
        genders = any(r["gender"] for r in rows)
    fields = [f for f in FIELDS if f != "gender" or genders]
    by_key = OrderedDict()
    for r in sorted(rows, key=lambda r: (r["key"][0], r["key"][1], r["key"][2], r["key"][3], r["labeler"])):
        by_key.setdefault(r["key"], []).append(r)
    cons, disputes = [], []
    for key, rs in by_key.items():
        ds, vid, sid, idx = key
        hs = [float(r["box_h"]) for r in rs if r.get("box_h") not in (None, "")]
        out = {"dataset": ds, "video_id": vid, "snapshot_id": sid, "person_idx": idx,
               "box_h": hs[0] if hs else "", "n_raters": len({r["labeler"] for r in rs})}
        for f in fields:
            final, status, votes = vote([(r["labeler"], r[f]) for r in rs])
            out[f"{f}_final"], out[f"{f}_status"], out[f"{f}_votes"] = final, status, votes
            if f in DISPUTE_FIELDS and status == DISPUTE:
                disputes.append({"dataset": ds, "video_id": vid, "snapshot_id": sid, "person_idx": idx,
                                 "field": f, "votes": votes, "decision": ""})
        cons.append(out)
    return cons, disputes


def summary_md(cons: list, disputes: list, n_files: int) -> str:
    if not cons:
        return "# Эталон по большинству\n\nРазметки нет.\n"
    fields = [f for f in FIELDS if f"{f}_status" in cons[0]]
    statuses = (UNANIMOUS, MAJORITY, DISPUTE, SINGLE, NONE_)
    rows = [[f] + [sum(1 for c in cons if c[f"{f}_status"] == s) for s in statuses] for f in fields]
    raters = Counter(c["n_raters"] for c in cons)
    ds = Counter(c["dataset"] for c in cons)
    parts = ["# Эталон по большинству", "",
             f"Файлов разметки: {n_files}. Объектов: {len(cons)} ({', '.join(f'{k}: {v}' for k, v in sorted(ds.items()))}). "
             f"Разметчиков на объект: {', '.join(f'{k}: {v} объектов' for k, v in sorted(raters.items()))}.", "",
             md_table(["поле"] + list(statuses), rows), "",
             f"Спорных полей в очереди разрешения расхождений: {len(disputes)} "
             f"(`people_disputes.csv`, колонка decision пустая: итог туда вносят вручную).", "",
             "Большинство = у значения голосов строго больше, чем у остальных, и не меньше двух. "
             "При споре итог пустой, исходные метки не меняются."]
    return "\n".join(parts) + "\n"


def write_csv_dicts(path, rows: list, header: list) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def refuse_if_gold_mask(out_dir: Path) -> None:
    """Выход не должен попадать под маску gold_people_*.csv и не должен лежать в папке gold_real."""
    if out_dir.name == "gold_real" or fnmatch.fnmatch("people_consensus.csv", "gold_people_*.csv"):
        raise SystemExit(f"не пишу в {out_dir}: туда складывают исходную разметку, итог пиши в другую папку")


def run(gold, out_dir, genders=None) -> dict:
    out_dir = Path(out_dir)
    refuse_if_gold_mask(out_dir)
    files = expand(gold)
    rows = load_rows(files)
    if not rows:
        raise SystemExit("в разметке нет ни одной размеченной строки")
    cons, disputes = build(rows, genders)
    header = list(cons[0].keys())
    write_csv_dicts(out_dir / "people_consensus.csv", cons, header)
    write_csv_dicts(out_dir / "people_disputes.csv", disputes,
                    ["dataset", "video_id", "snapshot_id", "person_idx", "field", "votes", "decision"])
    md = summary_md(cons, disputes, len(files))
    (out_dir / "consensus_summary.md").write_text(md, encoding="utf-8")
    return {"consensus": cons, "disputes": disputes, "summary": md, "dir": out_dir}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", nargs="+", default=["eval/gold_real/gold_people_*.csv"])
    ap.add_argument("--out-dir", default="eval/results/consensus")
    ap.add_argument("--no-gender", action="store_true", help="не считать гендер, даже если колонка есть")
    a = ap.parse_args()
    res = run(a.gold, a.out_dir, False if a.no_gender else None)
    print(res["summary"])
    print("файлы:", ", ".join(str(res["dir"] / n) for n in ("people_consensus.csv", "people_disputes.csv", "consensus_summary.md")))


if __name__ == "__main__":
    main()
