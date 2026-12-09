"""Загрузка кропов КБТУ в локальную SQLite-базу для страницы Labeling (agent/pages/3_Labeling.py).

    python -m eval.load_kbtu_to_db                      # data/kbtu/kbtu_crops_index.json -> kbtu_local/kbtu_labeling.db
    python -m eval.load_kbtu_to_db --check              # только проверка индекса и картинок, база не создаётся

Что делает:
  * берёт из индекса только кропы с kept = true (ожидается 129);
  * находит каждую картинку (как записано в индексе или по имени файла внутри --root) и кладёт в базу ПУТЬ от
    корня проекта (или --clips-root), не саму картинку; страница ищет файл относительно CLIPS_ROOT, по умолчанию это корень проекта;
  * создаёт таблицы эталона (database/schema_gold.sql) и грузит кропы через database.gold_loader.load_crops_index
    с dataset = kbtu. Повторный запуск обновляет те же строки (ключ video_id + snapshot_id + person_idx), дублей нет;
    метки, уже поставленные на странице, не трогаются;
  * в базу попадают только метаданные кропа (video_id, snapshot_id, person_idx, crop_id, box_h, пути). Предсказаний моделей,
    VLM и чужих меток в базе нет, страница в режиме Clothing показывает только картинку и высоту рамки.
Файл базы должен лежать вне репозитория или в папке, закрытой .gitignore (kbtu_*/): иначе скрипт отказывается.
"""
import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.kbtu_label import CropFinder, InputError, check_out_path, load_index  # noqa: E402

DEFAULT_INDEX = "data/kbtu/kbtu_crops_index.json"
DEFAULT_DB = "kbtu_local/kbtu_labeling.db"
DATASET = "kbtu"


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def build_entries(items, finder, base):
    """Записи для load_crops_index: пути переписаны относительно base. Возвращает (записи, не найдено, вне base)."""
    entries, missing, outside = [], [], []
    for e in items:
        found = finder.find(e)
        pi = int(e["person_idx"])
        rec = {
            "video_id": str(e["video_id"]), "snapshot_id": str(e["snapshot_id"]), "person_idx": pi,
            "crop_id": str(e.get("crop_id") or f"{e['snapshot_id']}_p{pi:02d}"),
            "t": e.get("t"), "box_h": e.get("box_h"), "box_w": e.get("box_w"), "h_bucket": e.get("h_bucket"),
            "kept": True, "reason": None, "frame_path": None, "path": None, "full_path": None,
        }
        if found is None:
            missing.append((rec["video_id"], rec["snapshot_id"], pi))
        else:
            try:
                rec["full_path"] = found.resolve().relative_to(base.resolve()).as_posix()
            except ValueError:
                outside.append((rec["video_id"], rec["snapshot_id"], pi))
        entries.append(rec)
    return entries, missing, outside


def load(index, root, db, clips_root=None, expect=129, check_only=False, allow_missing=False, out=print):
    """Возвращает словарь-отчёт. Исключения: InputError (понятное сообщение для человека)."""
    base = _abs(clips_root) if clips_root else ROOT
    items = load_index(_abs(index))
    finder = CropFinder(_abs(root), repo_root=ROOT)
    entries, missing, outside = build_entries(items, finder, base)
    rep = {"kept": len(items), "found": len(entries) - len(missing) - len(outside), "missing": len(missing),
           "outside": len(outside), "by_name": finder.by_name_hits, "loaded": 0, "db": str(_abs(db))}
    out(f"индекс: kept = true: {rep['kept']} (ожидалось {expect}); картинки найдены: {rep['found']}, "
        f"не найдены: {rep['missing']}, вне {base}: {rep['outside']}; найдено по имени файла: {rep['by_name']}")
    if rep["kept"] != expect:
        out(f"ВНИМАНИЕ: в индексе {rep['kept']} кропов kept, а ожидалось {expect}")
    if outside:
        raise InputError(f"{len(outside)} картинок лежат вне {base}: страница их не откроет. Укажи --clips-root, "
                         "общий для всех картинок, и запускай streamlit с CLIPS_ROOT=<тот же путь>")
    if missing and not allow_missing:
        raise InputError(f"не найдено картинок: {len(missing)} из {rep['kept']}. Проверь --root (сейчас {root}) "
                         "или запусти с --allow-missing, чтобы загрузить всё равно")
    if check_only:
        out("--check: база не создавалась")
        return rep
    check_out_path(_abs(db))
    from agent.demo_db import Shim
    from database import gold_loader as gl
    dbp = _abs(db)
    dbp.parent.mkdir(parents=True, exist_ok=True)
    conn = Shim(sqlite3.connect(str(dbp), check_same_thread=False))
    try:
        gl.apply_schema(conn)
        with tempfile.TemporaryDirectory() as td:       # временный JSON вне репозитория, удаляется сразу
            tmp = Path(td) / "kbtu_index_for_db.json"
            tmp.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
            res = gl.load_crops_index(tmp, conn=conn, dataset=DATASET)
        if not res["ok"]:
            raise InputError("загрузка в базу не удалась: " + "; ".join(res["errors"]))
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM gold_crops WHERE dataset = %s AND kept = %s", [DATASET, True])
        rep["loaded"] = cur.fetchall()[0][0]
        cur.execute("SELECT labeler, COUNT(*) FROM labels_gold_people WHERE dataset = %s GROUP BY labeler", [DATASET])
        rep["labelers"] = {r[0]: r[1] for r in cur.fetchall()}
        cur.close()
    finally:
        conn.raw.close()
    out(f"в базе кропов {DATASET} (kept): {rep['loaded']}; метки в базе по разметчикам: {rep['labelers'] or 'пока нет'}")
    others = [k for k in rep["labelers"] if k.lower() != "saniya"]
    if others:
        out(f"ВНИМАНИЕ: в этой базе есть метки других разметчиков: {others}. Для слепой разметки держи в ней только свои")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description="Кропы КБТУ -> локальная SQLite-база для страницы Labeling")
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--root", default=".", help="где искать картинки, если пути в индексе не подходят (по умолчанию корень проекта)")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--clips-root", default=None, help="от какой папки хранить пути в базе (по умолчанию корень проекта)")
    ap.add_argument("--expect", type=int, default=129)
    ap.add_argument("--check", action="store_true", help="только проверить индекс и картинки")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    try:
        load(a.index, a.root, a.db, a.clips_root, a.expect, a.check, a.allow_missing)
    except InputError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
