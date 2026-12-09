"""Этап 4 (T45, T46, T60): схема этапа 4, таблица обученных моделей, ответы методов, gold-лог, разрешение расхождений.
Проверен на SQLite (прослойка agent.demo_db.Shim). SQL схемы дополнительно прогнан на PostgreSQL 16 через psql;
сам этот Python-код через psycopg2 на PostgreSQL НЕ запускался.

Команды из корня проекта (нужны DATABASE_URL и psycopg2):
    py -m database.stage4_loader --init-schema                    # колонки и таблицы этапа 4 (безопасно повторять)
    py -m database.stage4_loader models list                      # обученные модели
    py -m database.stage4_loader models add models.json           # записать модель(и) и метрики, см. register_model
    py -m database.stage4_loader models add models                # все models/*/record.json (их пишет ml/train.py)
    py -m database.stage4_loader predictions add results/cls-vanilla__crop__A.jsonl      # ответы классификатора (T61)
    py -m database.stage4_loader predictions add results/cls-improved__crop__A.jsonl --method cls:vanilla_improved
    py -m database.stage4_loader predictions add results/cls-vanilla_kbtu.jsonl --dataset kbtu
    py -m database.stage4_loader events gold_events.json          # gold-лог разыгранного отрезка (T33)
Всё сразу на чистой базе: py -m database.init_db

Формат models.json (объект или список объектов):
    {"model_id": "siglip_ft_v1", "kind": "siglip_ft", "heads": ["color", "type", "gender"],
     "train_clips": ["2018-03-11.11-25-00.11-30-00.school.G421.r13"], "n_train": 1540,
     "weights_path": "weights/siglip_ft_v1.pt", "trained_at": "2026-12-05T18:00:00",
     "metrics": {"color": {"accuracy": 0.82, "macro_f1": 0.61}, "type": {"accuracy": 0.60, "macro_f1": 0.45},
                 "ms_per_crop": 12.0, "size_mb": 350}, "split_note": "split по видео, без дублей"}

Формат gold_events.json (ВРЕМЕННЫЙ, уточнить с Санией до заполнения; без имён людей):
    {"video_id": "...", "dataset": "kbtu", "source_of_truth": "memory", "clock_offset_sec": 12.5,
     "events": [{"event_id": "g001", "event_type": "enter", "t_start": 12.0, "t_end": 14.0,
                 "actor_desc": "student in a red hoodie", "clothing_color": "red", "clothing_type": "hoodie",
                 "object_desc": null, "zone_id": "door", "note": null, "track_id": null}]}
    video_id можно задать и внутри события (если в логе несколько клипов): он главнее верхнего.
    track_id необязательный (пока null, заполним на неделе 2).
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

from agent import tools

try:
    from vlm.describers.base import COLORS, TYPES
except ImportError:        # та же копия словаря, что в database/gold_loader.py
    COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
              "black", "white", "gray", "beige", "multicolor", "unknown")
    TYPES = ("sweater", "hoodie", "t-shirt", "shirt", "jacket", "coat", "dress",
             "pants_only", "vest", "uniform", "other", "unknown")

SCHEMA_FILE = Path(__file__).resolve().parent / "schema_stage4.sql"
DATASETS = ("meva", "kbtu")
GENDERS = ("male", "female", "unknown")
ROUTES = ("classifier", "vlm")
MODEL_KINDS = ("vanilla", "siglip_ft", "multihead")
HEADS = ("color", "type", "gender")
VISIBLE = ("да", "спиной", "частично", "не видно")
SOURCES = ("memory", "video", "both")

_DS = "TEXT NOT NULL DEFAULT 'meva' CHECK (dataset IN ('meva', 'kbtu'))"
_GENDER = "TEXT CHECK (gender IN ('male', 'female', 'unknown'))"
# (таблица, колонка, определение). Колонка добавляется, только если таблица есть, а колонки нет.
NEW_COLUMNS = [
    ("runs", "dataset", _DS),
    ("gold_crops", "dataset", _DS),
    ("gold_frames_index", "dataset", _DS),
    ("labels_gold_people", "dataset", _DS),
    ("labels_gold_people", "gender", _GENDER),
    ("labels_gold_frames", "dataset", _DS),
    ("snapshot_people", "gender", _GENDER),
    ("snapshot_people", "route", "TEXT CHECK (route IN ('classifier', 'vlm'))"),
    ("snapshot_people", "cls_confidence", "DOUBLE PRECISION CHECK (cls_confidence BETWEEN 0 AND 1)"),
    ("snapshot_people", "track_id", "INTEGER"),
    ("labels_gold_events", "track_id", "INTEGER CHECK (track_id >= 0)"),
    ("person_predictions", "conf_color", "DOUBLE PRECISION CHECK (conf_color BETWEEN 0 AND 1)"),
    ("person_predictions", "conf_type", "DOUBLE PRECISION CHECK (conf_type BETWEEN 0 AND 1)"),
    ("person_predictions", "conf_gender", "DOUBLE PRECISION CHECK (conf_gender BETWEEN 0 AND 1)"),
]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _str(x):
    return isinstance(x, str) and bool(x.strip())


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _fetch(conn, sql, params=()):
    cur = conn.cursor()
    try:
        cur.execute(sql, list(params))
        return cur.fetchall()
    finally:
        cur.close()


def _columns(conn, table):
    """Множество колонок таблицы; пустое, если таблицы нет."""
    if hasattr(conn, "raw"):                              # SQLite
        return {r[1] for r in conn.raw.execute(f"PRAGMA table_info({table})").fetchall()}
    rows = _fetch(conn, "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = current_schema() AND table_name = %s", [table])
    return {r[0] for r in rows}


def alter_statement(table, column, ddl, postgres):
    """ALTER для одной колонки. В PostgreSQL IF NOT EXISTS, в SQLite его нет (наличие проверяем сами)."""
    return f"ALTER TABLE {table} ADD COLUMN{' IF NOT EXISTS' if postgres else ''} {column} {ddl}"


def apply_stage4(conn=None):
    """Добавляет колонки этапа 4 в старые таблицы и создаёт новые таблицы и вью. Возвращает список добавленных колонок."""
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    added = []
    try:
        postgres = not hasattr(conn, "raw")
        cur = conn.cursor()
        for table, column, ddl in NEW_COLUMNS:
            have = _columns(conn, table)
            if have and column not in have:
                cur.execute(alter_statement(table, column, ddl, postgres))
                added.append(f"{table}.{column}")
        sql = SCHEMA_FILE.read_text(encoding="utf-8")
        if postgres:
            cur.execute(sql)
        else:
            conn.raw.executescript(sql)
        cur.close()
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        if own:
            conn.close()
    return added


def _write(conn, own, rep, statements):
    cur = conn.cursor()
    try:
        for sql, params in statements:
            cur.execute(sql, params)
        conn.commit()
        rep["ok"] = True
    except Exception as ex:  # noqa: BLE001
        conn.rollback()
        rep["errors"].append(f"ошибка записи в базу, изменения отменены: {ex}")
    finally:
        cur.close()
        if own:
            conn.close()
    return rep


# ---------- T60: обученные модели ----------

def _heads(heads):
    if isinstance(heads, str):
        heads = [h.strip() for h in heads.split(",") if h.strip()]
    return list(heads) if isinstance(heads, (list, tuple)) else None


def gold_video_ids(conn):
    """video_id, которые есть в эталоне: это ТЕСТ, в обучение они не идут никогда."""
    rows = _fetch(conn, "SELECT video_id FROM gold_crops UNION SELECT video_id FROM gold_frames_index")
    return {r[0] for r in rows}


def register_model(conn, model_id, kind, heads, train_clips=None, n_train=None, weights_path=None, metrics=None,
                   split_note=None, trained_at=None):
    """Записать обученную модель и её метрики. Возвращает (ok, сообщение). Повтор того же model_id заменяет запись.
    Защита от утечки: если среди train_clips есть видео из эталона (gold_crops / gold_frames_index), запись отклоняется."""
    if not _str(model_id):
        return False, "model_id: нужна непустая строка"
    if kind not in MODEL_KINDS:
        return False, f"kind {kind!r}: допустимо {', '.join(MODEL_KINDS)}"
    hs = _heads(heads)
    if not hs or any(h not in HEADS for h in hs):
        return False, f"heads {heads!r}: допустимо любое непустое подмножество {', '.join(HEADS)}"
    clips = train_clips if train_clips is not None else []
    if not isinstance(clips, (list, tuple)) or not all(_str(c) for c in clips):
        return False, "train_clips: список непустых строк (video_id)"
    if isinstance(n_train, dict):  # ml/train.py пишет {"color": 1141}: по числу на голову
        vals = list(n_train.values())
        if not vals or not all(_num(v) for v in vals):
            return False, f"n_train: словарь из чисел, получено {n_train!r}"
        metrics = dict(metrics or {})
        metrics.setdefault("n_train_by_head", n_train)
        n_train = max(vals)  # в колонку кладём наибольшее; полный словарь лежит в metrics
    if n_train is not None and not (_num(n_train) and n_train == int(n_train) and n_train >= 0):
        return False, f"n_train: целое >= 0, получено {n_train!r}"
    if metrics is not None and not isinstance(metrics, dict):
        return False, "metrics: нужен объект JSON"
    try:
        metrics_json = None if metrics is None else json.dumps(metrics, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as e:
        return False, f"metrics не превращается в JSON: {e}"
    try:
        gold_ids = gold_video_ids(conn)
        leak = sorted(set(clips) & gold_ids)
    except Exception as e:  # noqa: BLE001  (таблиц эталона нет: проверить нечего)
        conn.rollback()
        gold_ids, leak = set(), []
    if leak:
        return False, f"утечка: видео {', '.join(leak)} есть в эталоне (тест), на них учить нельзя"
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO models (model_id, kind, heads, train_clips, n_train, weights_path, trained_at, metrics, split_note) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (model_id) DO UPDATE SET kind = excluded.kind, "
            "heads = excluded.heads, train_clips = excluded.train_clips, n_train = excluded.n_train, "
            "weights_path = excluded.weights_path, trained_at = excluded.trained_at, metrics = excluded.metrics, "
            "split_note = excluded.split_note",
            [model_id.strip(), kind, ",".join(hs), json.dumps(list(clips), ensure_ascii=False),
             None if n_train is None else int(n_train), weights_path, trained_at or _now(), metrics_json, split_note])
        conn.commit()
        if clips and not gold_ids:
            return True, ("сохранено, НО проверка утечки не выполнена: в базе нет эталонных видео "
                          "(загрузите индексы кропов: py -m database.gold_loader crops <файл>)")
        return True, "сохранено"
    except Exception as ex:  # noqa: BLE001
        conn.rollback()
        return False, f"ошибка записи: {ex}"
    finally:
        cur.close()


def list_models(conn):
    """Модели, новые сверху. metrics и train_clips возвращаются уже как объекты Python."""
    rows = _fetch(conn, "SELECT model_id, kind, heads, train_clips, n_train, weights_path, trained_at, metrics, split_note "
                        "FROM models ORDER BY trained_at DESC, model_id")
    out = []
    for r in rows:
        d = dict(zip(["model_id", "kind", "heads", "train_clips", "n_train", "weights_path", "trained_at", "metrics",
                      "split_note"], r))
        for k in ("train_clips", "metrics"):
            try:
                d[k] = json.loads(d[k]) if d[k] else ([] if k == "train_clips" else {})
            except ValueError:
                d[k] = [] if k == "train_clips" else {}
        out.append(d)
    return out


def load_models_file(path, conn=None):
    rep = {"ok": False, "kind": "models", "file": str(path), "errors": [], "warnings": []}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        rep["errors"].append(f"не удалось прочитать {path}: {e}")
        return rep
    items = [data] if isinstance(data, dict) else data
    if not isinstance(items, list) or not items or not all(isinstance(x, dict) for x in items):
        rep["errors"].append("нужен объект или непустой список объектов")
        return rep
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    try:
        done = 0
        for i, m in enumerate(items):
            ok, msg = register_model(conn, m.get("model_id"), m.get("kind"), m.get("heads"), m.get("train_clips"),
                                     m.get("n_train"), m.get("weights_path"), m.get("metrics"), m.get("split_note"),
                                     m.get("trained_at"))
            if ok:
                done += 1
                if msg != "сохранено":
                    rep["warnings"].append(f"[{i}] {m.get('model_id')!r}: {msg}")
            else:
                rep["errors"].append(f"[{i}] {m.get('model_id')!r}: {msg}")
        rep["rows"] = done
        rep["ok"] = not rep["errors"]
    finally:
        if own:
            conn.close()
    return rep


# ---------- ответы методов рядом ----------

def save_prediction(conn, video_id, snapshot_id, person_idx, method, mode="crop", prompt_variant="", dataset="meva",
                    color=None, color_2=None, type_=None, gender=None, confidence=None, route=None,
                    cls_confidence=None, crop_path=None, box=None, run_id=None, model_id=None,
                    conf_color=None, conf_type=None, conf_gender=None):
    """Один ответ одного метода по одному человеку. Разные method/mode/prompt_variant не конфликтуют."""
    if not (_str(video_id) and _str(snapshot_id) and _str(method)):
        return False, "нужны video_id, snapshot_id, method"
    if not (_num(person_idx) and person_idx == int(person_idx) and person_idx >= 0):
        return False, f"person_idx: целое >= 0, получено {person_idx!r}"
    if dataset not in DATASETS:
        return False, f"dataset {dataset!r}: допустимо {', '.join(DATASETS)}"
    for name, val, allowed in (("color", color, COLORS), ("color_2", color_2, COLORS), ("type", type_, TYPES),
                               ("gender", gender, GENDERS), ("route", route, ROUTES)):
        if val is not None and val not in allowed:
            return False, f"{name} {val!r} не из словаря"
    for name, val in (("confidence", confidence), ("cls_confidence", cls_confidence), ("conf_color", conf_color),
                      ("conf_type", conf_type), ("conf_gender", conf_gender)):
        if val is not None and not (_num(val) and 0 <= val <= 1):
            return False, f"{name}: число от 0 до 1, получено {val!r}"
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO person_predictions (video_id, snapshot_id, person_idx, method, mode, prompt_variant, dataset, "
            "color, color_2, type, gender, confidence, route, cls_confidence, crop_path, box, run_id, model_id, created_at, "
            "conf_color, conf_type, conf_gender) VALUES (" + ", ".join(["%s"] * 22) + ") ON CONFLICT (video_id, snapshot_id, person_idx, method, mode, "
            "prompt_variant) DO UPDATE SET dataset = excluded.dataset, color = excluded.color, "
            "color_2 = excluded.color_2, type = excluded.type, gender = excluded.gender, "
            "confidence = excluded.confidence, route = excluded.route, cls_confidence = excluded.cls_confidence, "
            "crop_path = excluded.crop_path, box = excluded.box, run_id = excluded.run_id, "
            "model_id = excluded.model_id, created_at = excluded.created_at, conf_color = excluded.conf_color, "
            "conf_type = excluded.conf_type, conf_gender = excluded.conf_gender",
            [video_id, snapshot_id, int(person_idx), method, mode or "crop", prompt_variant or "", dataset, color,
             color_2, type_, gender, confidence, route, cls_confidence, crop_path,
             None if box is None else json.dumps(box), run_id, model_id, _now(), conf_color, conf_type,
             conf_gender])
        conn.commit()
        return True, "сохранено"
    except Exception as ex:  # noqa: BLE001
        conn.rollback()
        return False, f"ошибка записи: {ex}"
    finally:
        cur.close()


# ---------- эталон большинством и разрешение расхождений (T59) ----------

def consensus_rows(conn, dataset=None, video_id=None):
    """Строки вью gold_people_consensus. Поле None = нет большинства и нет решения."""
    q = ("SELECT video_id, snapshot_id, person_idx, dataset, n_labelers, color, type, visible, gender, source "
         "FROM gold_people_consensus WHERE 1 = 1 ")
    params = []
    if dataset:
        q += "AND dataset = %s "
        params.append(dataset)
    if video_id:
        q += "AND video_id = %s "
        params.append(video_id)
    q += "ORDER BY video_id, snapshot_id, person_idx"
    keys = ["video_id", "snapshot_id", "person_idx", "dataset", "n_labelers", "color", "type", "visible", "gender", "source"]
    return [dict(zip(keys, r)) for r in _fetch(conn, q, params)]


def disagreements(conn, dataset=None, video_id=None, min_labelers=2, limit=None):
    """Кропы, где у >= min_labelers разметчиков нет большинства по цвету, типу или видимости, и решения ещё нет.
    Возвращает кропы вместе с ответами каждого разметчика (на экране разрешения их показывать можно)."""
    out = []
    for c in consensus_rows(conn, dataset, video_id):
        if c["source"] == "resolved" or c["n_labelers"] < min_labelers:
            continue
        if c["color"] is not None and c["type"] is not None and c["visible"] is not None:
            continue
        labels = _fetch(conn, "SELECT labeler, color, color_2, type, visible, gender FROM labels_gold_people "
                              "WHERE video_id = %s AND snapshot_id = %s AND person_idx = %s ORDER BY labeler",
                        [c["video_id"], c["snapshot_id"], c["person_idx"]])
        crop = _fetch(conn, "SELECT crop_id, box_h, full_path FROM gold_crops WHERE video_id = %s AND snapshot_id = %s "
                            "AND person_idx = %s", [c["video_id"], c["snapshot_id"], c["person_idx"]])
        c["labels"] = [dict(zip(["labeler", "color", "color_2", "type", "visible", "gender"], r)) for r in labels]
        c["crop_id"], c["box_h"], c["full_path"] = crop[0] if crop else (None, None, None)
        out.append(c)
        if limit and len(out) >= limit:
            break
    return out


def save_resolution(conn, video_id, snapshot_id, person_idx, resolved_by, color, type_, visible, gender=None,
                    color_2=None, note=None):
    """Итоговое решение по кропу (экран разрешения расхождений). Исходные метки разметчиков не меняются."""
    if not _str(resolved_by):
        return False, "укажите, кто принял решение"
    if color not in COLORS:
        return False, f"цвет {color!r} не из словаря"
    if color_2 in ("", "—"):
        color_2 = None
    if color_2 is not None and color_2 not in COLORS:
        return False, f"color_2 {color_2!r} не из словаря"
    if type_ not in TYPES:
        return False, f"тип {type_!r} не из словаря"
    if visible not in VISIBLE:
        return False, f"visible {visible!r}: допустимо {', '.join(VISIBLE)}"
    if gender is not None and gender not in GENDERS:
        return False, f"gender {gender!r}: допустимо {', '.join(GENDERS)}"
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO gold_people_resolved (video_id, snapshot_id, person_idx, color, color_2, type, gender, visible, "
            "resolved_by, resolved_at, note) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (video_id, snapshot_id, person_idx) DO UPDATE SET color = excluded.color, "
            "color_2 = excluded.color_2, type = excluded.type, gender = excluded.gender, visible = excluded.visible, "
            "resolved_by = excluded.resolved_by, resolved_at = excluded.resolved_at, note = excluded.note",
            [video_id, snapshot_id, int(person_idx), color, color_2, type_, gender, visible, resolved_by.strip(),
             _now(), note])
        conn.commit()
        return True, "сохранено"
    except Exception as ex:  # noqa: BLE001
        conn.rollback()
        return False, f"ошибка записи: {ex}"
    finally:
        cur.close()


def delete_resolution(conn, video_id, snapshot_id, person_idx):
    cur = conn.cursor()
    try:
        cur.execute("DELETE FROM gold_people_resolved WHERE video_id = %s AND snapshot_id = %s AND person_idx = %s",
                    [video_id, snapshot_id, int(person_idx)])
        conn.commit()
    except Exception:  # noqa: BLE001
        conn.rollback()
        raise
    finally:
        cur.close()


# ---------- gold-лог разыгранного отрезка (T33) ----------

def load_gold_events(path, conn=None, dataset=None):
    rep = {"ok": False, "kind": "gold_events", "file": str(path), "errors": [], "warnings": []}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        rep["errors"].append(f"не удалось прочитать {path}: {e}")
        return rep
    if not isinstance(data, dict) or not isinstance(data.get("events"), list) or not data["events"]:
        rep["errors"].append("корень файла: объект с непустым списком events")
        return rep
    video = data.get("video_id")
    ds = dataset or data.get("dataset") or "kbtu"
    src = data.get("source_of_truth") or "memory"
    off = data.get("clock_offset_sec")
    if video is not None and not _str(video):
        rep["errors"].append(f"video_id: нужна непустая строка, получено {video!r}")
    if ds not in DATASETS:
        rep["errors"].append(f"dataset {ds!r}: допустимо {', '.join(DATASETS)}")
    if src not in SOURCES:
        rep["errors"].append(f"source_of_truth {src!r}: допустимо {', '.join(SOURCES)}")
    if off is not None and not _num(off):
        rep["errors"].append(f"clock_offset_sec: число или null, получено {off!r}")
    rows, seen = [], set()
    for i, e in enumerate(data["events"]):
        w = f"events[{i}]"
        if not isinstance(e, dict):
            rep["errors"].append(f"{w}: нужен объект")
            continue
        ev_video = e.get("video_id", video)
        if not _str(ev_video):
            rep["errors"].append(f"{w}: video_id: нужна непустая строка (в событии или в корне файла), получено {ev_video!r}")
        tid = e.get("track_id")
        if tid is not None and not (_num(tid) and tid == int(tid) and tid >= 0):
            rep["errors"].append(f"{w}: track_id: целое >= 0 или null, получено {tid!r}")
        for k in ("event_id", "event_type"):
            if not _str(e.get(k)):
                rep["errors"].append(f"{w}: {k}: нужна непустая строка, получено {e.get(k)!r}")
        t0, t1 = e.get("t_start"), e.get("t_end")
        if not (_num(t0) and t0 >= 0):
            rep["errors"].append(f"{w}: t_start: число >= 0, получено {t0!r}")
        if t1 is not None and not (_num(t1) and _num(t0) and t1 >= t0):
            rep["errors"].append(f"{w}: t_end: число >= t_start или null, получено {t1!r}")
        for k, allowed in (("clothing_color", COLORS), ("clothing_type", TYPES)):
            if e.get(k) is not None and e[k] not in allowed:
                rep["errors"].append(f"{w}: {k} {e[k]!r} не из словаря")
        if _str(e.get("event_id")):
            if (ev_video, e["event_id"]) in seen:
                rep["errors"].append(f"{w}: повтор event_id {e['event_id']}")
            seen.add((ev_video, e["event_id"]))
        rows.append(e)
    if rep["errors"]:
        return rep
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    st = [("INSERT INTO labels_gold_events (video_id, event_id, dataset, event_type, t_start, t_end, actor_desc, "
           "clothing_color, clothing_type, object_desc, zone_id, note, source_of_truth, clock_offset_sec, track_id) VALUES ("
           + ", ".join(["%s"] * 15) + ") ON CONFLICT (video_id, event_id) DO UPDATE SET dataset = excluded.dataset, "
           "event_type = excluded.event_type, t_start = excluded.t_start, t_end = excluded.t_end, "
           "actor_desc = excluded.actor_desc, clothing_color = excluded.clothing_color, "
           "clothing_type = excluded.clothing_type, object_desc = excluded.object_desc, zone_id = excluded.zone_id, "
           "note = excluded.note, source_of_truth = excluded.source_of_truth, "
           "clock_offset_sec = excluded.clock_offset_sec, track_id = excluded.track_id",
           [e.get("video_id", video), e["event_id"], ds, e["event_type"], e["t_start"], e.get("t_end"), e.get("actor_desc"),
            e.get("clothing_color"), e.get("clothing_type"), e.get("object_desc"), e.get("zone_id"), e.get("note"),
            src, off, e.get("track_id")]) for e in rows]
    rep["rows"] = len(rows)
    return _write(conn, own, rep, st)


# ---------- предсказания классификаторов (results/cls-*.jsonl от Арай и SigLIP) ----------

def load_predictions_file(path, conn=None, dataset=None, method=None, model_id=None):
    """JSONL с ответами классификатора (по строке на человека) -> person_predictions. Всё или ничего; повтор не дублирует.
    method из файла можно заменить аргументом: у baseline и improved от Арай он одинаковый (cls:vanilla), и без замены
    они затрут друг друга. dataset в JSONL нет, по умолчанию meva (для КБТУ указать dataset=kbtu).
    Строки не со status=ok пропускаются."""
    rep = {"ok": False, "kind": "predictions", "file": str(path), "errors": [], "warnings": []}
    try:
        lines = [ln for ln in Path(path).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    except OSError as e:
        rep["errors"].append(f"не удалось прочитать {path}: {e}")
        return rep
    ds = dataset or "meva"
    if ds not in DATASETS:
        rep["errors"].append(f"dataset {ds!r}: допустимо {', '.join(DATASETS)}")
        return rep
    if method is not None and not _str(method):
        rep["errors"].append("method: непустая строка")
        return rep
    rows, seen, skipped = [], set(), 0
    for i, ln in enumerate(lines, 1):
        w = f"строка {i}"
        try:
            r = json.loads(ln)
        except ValueError:
            rep["errors"].append(f"{w}: не JSON")
            continue
        if not isinstance(r, dict):
            rep["errors"].append(f"{w}: нужен объект")
            continue
        if r.get("status", "ok") != "ok":
            skipped += 1
            continue
        m = method or r.get("method")
        pi = r.get("person_idx")
        if not (_str(r.get("video_id")) and _str(r.get("snapshot_id")) and _str(m)):
            rep["errors"].append(f"{w}: нужны video_id, snapshot_id, method")
            continue
        if not (_num(pi) and pi == int(pi) and pi >= 0):
            rep["errors"].append(f"{w}: person_idx: целое >= 0, получено {pi!r}")
            continue
        bad = False
        for name, allowed in (("color", COLORS), ("color_2", COLORS), ("type", TYPES), ("gender", GENDERS)):
            if r.get(name) is not None and r[name] not in allowed:
                rep["errors"].append(f"{w}: {name} {r[name]!r} не из словаря")
                bad = True
        for name in ("confidence", "conf_color", "conf_type", "conf_gender"):
            v = r.get(name)
            if v is not None and not (_num(v) and 0 <= v <= 1):
                rep["errors"].append(f"{w}: {name}: число от 0 до 1, получено {v!r}")
                bad = True
        if bad:
            continue
        key = (r["video_id"], r["snapshot_id"], int(pi), m, r.get("mode") or "crop", r.get("prompt_variant") or "")
        if key in seen:
            rep["errors"].append(f"{w}: повтор ключа {key[:3]}")
            continue
        seen.add(key)
        rows.append((key, r))
    if not rows and not rep["errors"]:
        rep["errors"].append("в файле нет подходящих строк")
    if rep["errors"]:
        return rep
    if skipped:
        rep["warnings"].append(f"пропущено строк со status != ok: {skipped}")
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    try:
        m0, mode0, pv0 = rows[0][0][3:]
        before = _fetch(conn, "SELECT COUNT(*) FROM person_predictions WHERE method = %s AND mode = %s AND prompt_variant = %s "
                        "AND dataset = %s", [m0, mode0, pv0, ds])[0][0]
        if before:
            rep["warnings"].append(f"в базе уже {before} строк метода {m0!r} ({ds}): строки с тем же ключом будут заменены "
                                   f"(для другого рецепта задайте --method)")
    except Exception:  # noqa: BLE001
        conn.rollback()
    now = _now()
    st = []
    for key, r in rows:
        st.append(("INSERT INTO person_predictions (video_id, snapshot_id, person_idx, method, mode, prompt_variant, dataset, "
                   "color, color_2, type, gender, confidence, box, model_id, created_at, conf_color, conf_type, conf_gender) "
                   "VALUES (" + ", ".join(["%s"] * 18) + ") ON CONFLICT (video_id, snapshot_id, person_idx, method, mode, "
                   "prompt_variant) DO UPDATE SET dataset = excluded.dataset, color = excluded.color, "
                   "color_2 = excluded.color_2, type = excluded.type, gender = excluded.gender, "
                   "confidence = excluded.confidence, box = excluded.box, model_id = excluded.model_id, "
                   "created_at = excluded.created_at, conf_color = excluded.conf_color, conf_type = excluded.conf_type, "
                   "conf_gender = excluded.conf_gender",
                   [*key, ds, r.get("color"), r.get("color_2"), r.get("type"), r.get("gender"), r.get("confidence"),
                    None if r.get("box") is None else json.dumps(r["box"]), model_id, now,
                    r.get("conf_color"), r.get("conf_type"), r.get("conf_gender")]))
    rep["rows"] = len(rows)
    rep["method"] = rows[0][0][3]
    return _write(conn, own, rep, st)


def expand_files(items, record="record.json"):
    """PowerShell не раскрывает маски: раскрываем сами. Папка models/ -> models/*/record.json (формат ml/train.py)."""
    import glob
    out = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += sorted(str(x) for x in p.glob(f"*/{record}")) or sorted(str(x) for x in p.glob(record))
        elif any(ch in it for ch in "*?["):
            out += sorted(glob.glob(it))
        else:
            out.append(it)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Схема этапа 4, модели, gold-лог")
    p.add_argument("--init-schema", action="store_true", help="колонки и таблицы этапа 4 (безопасно повторять)")
    sub = p.add_subparsers(dest="cmd")
    m = sub.add_parser("models", help="модели: list или add <файл.json>")
    m.add_argument("action", choices=["list", "add"])
    m.add_argument("file", nargs="*")
    pr = sub.add_parser("predictions", help="предсказания классификаторов: add <cls-*.jsonl>")
    pr.add_argument("action", choices=["add"])
    pr.add_argument("file", nargs="+")
    pr.add_argument("--dataset", choices=DATASETS, default=None, help="по умолчанию meva; для КБТУ kbtu")
    pr.add_argument("--method", default=None, help="заменить method из файла (например cls:vanilla_improved)")
    pr.add_argument("--model-id", default=None)
    e = sub.add_parser("events", help="gold-лог: gold_events.json")
    e.add_argument("file", nargs="+")
    e.add_argument("--dataset", choices=DATASETS, default=None)
    a = p.parse_args(argv)
    if not a.cmd and not a.init_schema:
        p.error("укажите команду или --init-schema")
    bad = False
    try:
        if a.init_schema:
            added = apply_stage4()
            print("схема этапа 4 готова" + (f"; добавлены колонки: {', '.join(added)}" if added else "; колонки уже были"))
        if a.cmd == "models":
            if a.action == "list":
                conn = tools._connect()
                try:
                    for d in list_models(conn):
                        print(json.dumps(d, ensure_ascii=False))
                finally:
                    conn.close()
            else:
                files = expand_files(a.file)
                if not files:
                    p.error("models add: файлы не найдены (можно папку models/ или models/*/record.json)")
                for f in files:
                    res = load_models_file(f)
                    print(json.dumps(res, ensure_ascii=False, indent=2))
                    bad = bad or not res["ok"]
        elif a.cmd == "predictions":
            for f in expand_files(a.file):
                res = load_predictions_file(f, dataset=a.dataset, method=a.method, model_id=a.model_id)
                print(json.dumps(res, ensure_ascii=False, indent=2))
                bad = bad or not res["ok"]
        elif a.cmd == "events":
            for f in a.file:
                res = load_gold_events(f, dataset=a.dataset)
                print(json.dumps(res, ensure_ascii=False, indent=2))
                bad = bad or not res["ok"]
    except RuntimeError as ex:  # нет DATABASE_URL, нет psycopg2
        print(f"Ошибка: {ex}", file=sys.stderr)
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())