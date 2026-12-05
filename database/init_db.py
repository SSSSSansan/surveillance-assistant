"""Вся схема базы одной командой, по порядку: schema.sql -> schema_snapshots.sql -> schema_gold.sql -> этап 4.
Безопасно запускать повторно (IF NOT EXISTS, колонки добавляются только если их нет).

    py -m database.init_db             # применить всё к базе из DATABASE_URL
    py -m database.init_db --check     # ничего не менять, только проверить, что таблицы, колонки и вью на месте

Проверено: весь скрипт на SQLite и на PostgreSQL 16 через psycopg2 (05.12.2026, Айгерим, чистая база
surveillance_stage4: init_db, --check, --smoke, import-people для трёх разметчиков, по 303 строки).
"""
import argparse
import sys
from pathlib import Path

from agent import tools
from database import gold_loader, snapshots_loader, stage4_loader

DB_DIR = Path(__file__).resolve().parent
TABLES = ["sources", "videos", "zones", "events", "vlm_results", "description_embeddings",
          "snapshots", "snapshot_people",
          "runs", "gold_crops", "gold_frames_index", "labels_gold_people", "labels_gold_frames",
          "models", "person_predictions", "gold_people_resolved", "labels_gold_events", "tracklets", "occupancy"]
VIEWS = ["gold_people_consensus"]


def _run_sql_file(conn, name):
    sql = (DB_DIR / name).read_text(encoding="utf-8")
    if hasattr(conn, "raw"):
        conn.raw.executescript(sql)
    else:
        cur = conn.cursor()
        cur.execute(sql)
        cur.close()
    conn.commit()


def apply_all(conn=None):
    """Применяет все схемы. Возвращает список шагов для печати."""
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    steps = []
    try:
        _run_sql_file(conn, "schema.sql")
        steps.append("schema.sql (события, видео, VLM)")
        snapshots_loader.apply_schema(conn)
        steps.append("schema_snapshots.sql (срезы)")
        gold_loader.apply_schema(conn)          # schema_gold.sql (+ этап 4, если gold_loader свежий)
        stage4_loader.apply_stage4(conn)        # явно: колонки, таблицы и вью этапа 4 (безопасно повторять)
        steps.append("schema_gold.sql + этап 4 (эталон, models, person_predictions, вью)")
    finally:
        if own:
            conn.close()
    return steps


def check_all(conn=None):
    """Возвращает список того, чего не хватает (пустой список = всё на месте)."""
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    missing = []
    try:
        for t in TABLES:
            if not stage4_loader._columns(conn, t):
                missing.append(f"таблица {t}")
        for table, column, _ in stage4_loader.NEW_COLUMNS:
            cols = stage4_loader._columns(conn, table)
            if cols and column not in cols:
                missing.append(f"колонка {table}.{column}")
        for v in VIEWS:
            try:
                stage4_loader._fetch(conn, f"SELECT * FROM {v} WHERE 1 = 0")
            except Exception:  # noqa: BLE001
                conn.rollback()
                missing.append(f"вью {v}")
    finally:
        if own:
            conn.close()
    return missing


def smoke(conn=None):
    """Проверка T45 «два домена, VLM и классификатор рядом, без конфликта ключей». Пишет пробные строки и ВСЁ ОТКАТЫВАЕТ
    (в базе ничего не остаётся). Возвращает список проблем (пустой = ок)."""
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    bad = []
    pp = ("INSERT INTO person_predictions (video_id, snapshot_id, person_idx, method, mode, prompt_variant, dataset, "
          "color, gender, route, cls_confidence) VALUES (%s, %s, 0, %s, 'crop', %s, %s, 'red', 'male', %s, %s)")
    lg = ("INSERT INTO labels_gold_people (video_id, snapshot_id, person_idx, labeler, color, type, visible, gender, dataset) "
          "VALUES (%s, 'sn_0000', 0, %s, %s, 'coat', 'да', 'male', %s)")
    try:
        cur = conn.cursor()
        for vid, ds in (("__smoke_meva", "meva"), ("__smoke_kbtu", "kbtu")):
            cur.execute(pp, [vid, "sn_0000", "vlm:test", "A", ds, None, None])
            cur.execute(pp, [vid, "sn_0000", "classifier:test", "", ds, "classifier", 0.9])
            for who, col in (("a", "red"), ("b", "red"), ("c", "blue")):
                cur.execute(lg, [vid, who, col, ds])
        cur.execute("SELECT COUNT(*) FROM person_predictions WHERE video_id LIKE '__smoke%'")
        n = cur.fetchall()[0][0]
        if n != 4:
            bad.append(f"ответов методов должно быть 4 (2 домена x 2 метода), в базе {n}")
        cur.execute("SELECT video_id, color, n_labelers, source FROM gold_people_consensus "
                    "WHERE video_id LIKE '__smoke%' ORDER BY video_id")
        rows = cur.fetchall()
        if [(r[1], r[2]) for r in rows] != [("red", 3), ("red", 3)]:
            bad.append(f"вью эталона вернуло не то, что ожидалось: {rows}")
        cur.close()
    except Exception as e:  # noqa: BLE001
        bad.append(f"ошибка записи/чтения: {type(e).__name__}")
    finally:
        conn.rollback()
        if own:
            conn.close()
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(description="Схема базы одной командой")
    p.add_argument("--check", action="store_true", help="только проверить, ничего не менять")
    p.add_argument("--smoke", action="store_true", help="пробные строки (два домена, VLM и классификатор), потом откат")
    a = p.parse_args(argv)
    try:
        if a.smoke:
            bad = smoke()
            print("Проверка T45:", "всё работает, пробные строки откатены" if not bad else "")
            print(*bad, sep="\n")
            return 1 if bad else 0
        if not a.check:
            for s in apply_all():
                print("OK  ", s)
        missing = check_all()
    except RuntimeError as e:       # нет DATABASE_URL, нет psycopg2
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"Ошибка базы: {type(e).__name__}", file=sys.stderr)   # текст не печатаем: в нём может быть адрес и пароль
        return 1
    if missing:
        print("Не хватает:", *missing, sep="\n  ")
        return 1
    print("Проверка: все таблицы, колонки и вью на месте")
    return 0


if __name__ == "__main__":
    sys.exit(main())