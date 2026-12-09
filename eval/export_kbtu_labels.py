"""Выгрузка своих меток КБТУ из локальной SQLite-базы в CSV (как gold_people_kbtu_aigerim.csv).

    python -m eval.export_kbtu_labels                   # kbtu_local/kbtu_labeling.db -> kbtu_local/gold_people_kbtu_saniya.csv

Колонки: video_id, snapshot_id, person_idx, color, color_2, type, visible, box_h, labeler, gender, dataset.
Пустые значения остаются пустыми. Выгружаются только метки одного разметчика (--labeler, по умолчанию saniya, регистр не важен)
и только по кропам kept = true датасета kbtu. Чужие метки и подсказки моделей в файл не попадают.
В конце печатается, сколько кропов размечено из всех в базе (ожидается 129). Файл должен лежать вне репозитория
или в папке, закрытой .gitignore (kbtu_*/).
"""
import argparse
import csv
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.kbtu_label import InputError, check_out_path  # noqa: E402

DEFAULT_DB = "kbtu_local/kbtu_labeling.db"
DEFAULT_OUT = "kbtu_local/gold_people_kbtu_saniya.csv"
COLS = ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler", "gender", "dataset"]


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def export(db, out, labeler="saniya", expect=129, say=print):
    """Возвращает отчёт {labeled, total, missing, rows}. InputError при понятной ошибке."""
    dbp = _abs(db)
    if not dbp.is_file():
        raise InputError(f"нет базы {dbp}: сначала python -m eval.load_kbtu_to_db")
    outp = _abs(out)
    check_out_path(outp)
    con = sqlite3.connect(str(dbp))
    try:
        total = con.execute("SELECT COUNT(*) FROM gold_crops WHERE dataset = 'kbtu' AND kept = 1").fetchone()[0]
        rows = con.execute(
            "SELECT l.video_id, l.snapshot_id, l.person_idx, l.color, l.color_2, l.type, l.visible, l.box_h, l.labeler, "
            "l.gender, l.dataset, l.labeled_at FROM labels_gold_people l JOIN gold_crops c "
            "ON c.video_id = l.video_id AND c.snapshot_id = l.snapshot_id AND c.person_idx = l.person_idx "
            "WHERE c.dataset = 'kbtu' AND c.kept = 1 AND lower(l.labeler) = lower(?) "
            "ORDER BY l.video_id, l.snapshot_id, l.person_idx, l.labeled_at", [labeler.strip()]).fetchall()
    finally:
        con.close()
    latest, dup = {}, 0
    for r in rows:                      # запись под другим регистром имени: берём самую позднюю, при равенстве точное имя
        k = r[:3]
        dup += k in latest
        if k not in latest or (r[11] or "", r[8] == labeler.strip()) >= (latest[k][11] or "", latest[k][8] == labeler.strip()):
            latest[k] = r
    if dup:
        say(f"ВНИМАНИЕ: у {dup} кропов было несколько меток с разным регистром имени, взята самая поздняя")
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for k in sorted(latest):
            r = latest[k]
            vals = list(r[:11])
            vals[8] = labeler.strip()   # единое написание имени в колонке labeler
            w.writerow(["" if v is None else v for v in vals])
    rep = {"labeled": len(latest), "total": total, "missing": total - len(latest), "rows": len(latest), "out": str(outp)}
    say(f"размечено {rep['labeled']} из {total} кропов в базе (ожидалось {expect}); файл: {outp}")
    if total != expect:
        say(f"ВНИМАНИЕ: в базе {total} кропов kept, а ожидалось {expect}")
    if rep["missing"]:
        say(f"НЕ размечено: {rep['missing']}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description="Метки КБТУ из SQLite -> CSV")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--labeler", default="saniya")
    ap.add_argument("--expect", type=int, default=129)
    ap.add_argument("--strict", action="store_true", help="код выхода 2, если размечены не все кропы")
    a = ap.parse_args(argv)
    try:
        rep = export(a.db, a.out, a.labeler, a.expect)
    except InputError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 2 if a.strict and (rep["missing"] or rep["total"] != a.expect) else 0


if __name__ == "__main__":
    sys.exit(main())
