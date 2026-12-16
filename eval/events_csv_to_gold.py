"""Проверенная человеком таблица событий (vlm/scan_video.py) -> gold_events.json.

    python -m eval.events_csv_to_gold --csv kbtu_local/scan/events_draft.csv --video-id <имя клипа> \
        --clock-offset-sec -30 --out data/kbtu/gold_events.json

Берутся строки с verdict = ok | fix | add; del и пустые пропускаются. Для fix значения берутся из самих колонок
(человек правит их прямо в таблице), fix_note уходит в note. --clock-offset-sec только записывается в файл,
t_start и t_end остаются секундами видео.

Перед записью: проверки здесь и та же проверка, что в database.stage4_loader.load_gold_events (на временной
SQLite в памяти, настоящая база не трогается). При любой ошибке файл не пишется.
"""
import argparse
import csv
import json
import math
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agent.demo_db import Shim  # noqa: E402
from database import init_db, stage4_loader  # noqa: E402
from vlm.describers.base import COLORS, TYPES  # noqa: E402

KEEP = ("ok", "fix", "add")
REQUIRED = ("event_id", "clip", "t_start", "t_end", "event_type", "actor_desc", "clothing_color", "clothing_type",
            "object_desc", "zone_id", "verdict", "fix_note")
NOTE_CHECKED = "черновик VLM, проверено человеком"
NOTE_ADDED = "добавлено вручную"


class CsvError(Exception):
    pass


def read_rows(path) -> list:
    """CSV -> [(номер строки, dict)]. Разделитель , ; или табуляция (Excel и Numbers сохраняют по-разному)."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as e:
        raise CsvError(f"не удалось прочитать {path}: {e}")
    except UnicodeDecodeError:
        raise CsvError(f"{path}: не UTF-8. Сохраните как «CSV UTF-8»")
    first = text.split("\n", 1)[0]
    reader = csv.DictReader(text.splitlines(keepends=True), delimiter=max(",;\t", key=first.count))
    missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
    if missing:
        raise CsvError(f"{path}: нет колонок: {', '.join(missing)}")
    rows = []
    for n, r in enumerate(reader, 2):
        clean = {k: (v or "").strip() for k, v in r.items() if k is not None}
        if any(clean.values()):
            rows.append((n, clean))
    return rows


def _number(s):
    """Секунды (как число) или mm:ss / m:ss / h:mm:ss (десятичная запятая тоже допустима)."""
    if ":" in s:
        try:
            parts = [float(p.replace(",", ".")) for p in s.split(":")]
        except ValueError:
            return None
        if len(parts) == 2:
            v = parts[0] * 60 + parts[1]
        elif len(parts) == 3:
            v = parts[0] * 3600 + parts[1] * 60 + parts[2]
        else:
            return None
        return v if math.isfinite(v) else None
    try:
        v = float(s.replace(",", "."))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def name_warnings(text: str) -> list:
    """Слова с заглавной буквы не в начале строки: возможно, имя."""
    words = [w.strip(".,;:!?()[]«»\"'") for w in text.split()[1:]]
    return [w for w in words if w[:1].isupper() and w.lower() != "t-shirt"]


def build_gold(rows: list, video_id: str, clock_offset_sec: float):
    """-> (документ, ошибки, предупреждения, счётчик пропущенных)."""
    errors, warnings, skipped, events = [], [], Counter(), []
    clip_name = Path(video_id).stem if Path(video_id).suffix.lower() in (".mp4", ".mov", ".avi", ".mkv") else video_id
    clips = sorted({r["clip"] for _, r in rows if r["clip"]})
    seen, n_added = set(), 0
    used_ids = {r["event_id"] for _, r in rows if r["event_id"]}
    for n, r in rows:
        w = f"строка {n}"
        if r["clip"] and r["clip"] != clip_name:
            skipped["другой клип"] += 1
            continue
        verdict = r["verdict"].lower()
        if verdict in ("", "del"):
            skipped[verdict or "пустой verdict"] += 1
            continue
        if verdict not in KEEP:
            errors.append(f"{w}: verdict {r['verdict']!r}: допустимо ok, fix, add, del или пусто (латиницей)")
            continue
        if not r["clip"] and len(clips) > 1:
            errors.append(f"{w}: пустой clip, а в таблице несколько клипов ({', '.join(clips)})")
            continue
        eid = r["event_id"]
        if not eid and verdict == "add":
            while True:
                n_added += 1
                eid = f"add_{n_added:03d}"
                if eid not in used_ids:
                    break
            warnings.append(f"{w}: пустой event_id у добавленной строки, присвоен {eid}")
        if not eid:
            errors.append(f"{w}: пустой event_id")
        elif eid in seen:
            errors.append(f"{w}: повтор event_id {eid}")
        seen.add(eid)
        if not r["event_type"]:
            errors.append(f"{w}: пустой event_type")
        t0 = _number(r["t_start"])
        t1 = _number(r["t_end"]) if r["t_end"] else t0
        if t0 is None or t0 < 0:
            errors.append(f"{w}: t_start: число >= 0, получено {r['t_start']!r}")
        elif t1 is None or t1 < t0:
            errors.append(f"{w}: t_end: число >= t_start, получено {r['t_end']!r}")
        color, ctype = r["clothing_color"].lower() or None, r["clothing_type"].lower() or None
        if color is not None and color not in COLORS:
            errors.append(f"{w}: clothing_color {r['clothing_color']!r} не из словаря ({', '.join(COLORS)})")
        if ctype is not None and ctype not in TYPES:
            errors.append(f"{w}: clothing_type {r['clothing_type']!r} не из словаря ({', '.join(TYPES)})")
        for field in ("actor_desc", "object_desc", "fix_note"):
            names = name_warnings(r[field])
            if names:
                warnings.append(f"{w}: в {field} слова с заглавной буквы ({', '.join(names)}): проверьте, что это не имя")
        note = "; ".join(x for x in (r["fix_note"], NOTE_ADDED if verdict == "add" else NOTE_CHECKED) if x)
        events.append({"event_id": eid, "event_type": r["event_type"], "t_start": t0, "t_end": t1,
                       "actor_desc": r["actor_desc"] or None, "clothing_color": color, "clothing_type": ctype,
                       "object_desc": r["object_desc"] or None, "zone_id": r["zone_id"] or None, "note": note})
    if not events and not errors:
        errors.append(f"нет ни одной строки ok / fix / add для клипа {clip_name!r}; "
                      f"клипы в таблице: {', '.join(clips) or 'нет'}")
    if not errors:
        events.sort(key=lambda e: (e["t_start"], e["event_id"]))
    doc = {"video_id": clip_name, "dataset": "kbtu", "source_of_truth": "both",
           "clock_offset_sec": clock_offset_sec, "events": events}
    return doc, errors, warnings, skipped


def check_with_loader(doc: dict) -> list:
    """Ошибки load_gold_events для документа. У загрузчика нет сухого режима, поэтому он пишет в пустую SQLite в памяти."""
    raw = sqlite3.connect(":memory:")
    conn = Shim(raw)
    try:
        init_db.apply_all(conn)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "gold_events.json"
            f.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            return stage4_loader.load_gold_events(f, conn)["errors"]
    finally:
        raw.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--video-id", required=True, help="имя клипа, как в колонке clip")
    ap.add_argument("--clock-offset-sec", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        doc, errors, warnings, skipped = build_gold(read_rows(a.csv), a.video_id, a.clock_offset_sec)
    except CsvError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    for msg in warnings:
        print(f"предупреждение: {msg}")
    print("пропущено: " + (", ".join(f"{k}: {v}" for k, v in sorted(skipped.items())) or "ничего"))
    errors = errors or check_with_loader(doc)
    if errors:
        print(f"Ошибки ({len(errors)}), файл НЕ записан:", file=sys.stderr)
        for msg in errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"записано событий: {len(doc['events'])} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
