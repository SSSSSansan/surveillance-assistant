"""Тесты загрузки кропов КБТУ в SQLite и выгрузки меток (eval/load_kbtu_to_db.py, eval/export_kbtu_labels.py).
Только фиктивные картинки во временной папке pytest (вне репозитория); реальные данные КБТУ не нужны.

    python -m pytest eval/test_kbtu_db.py -q
"""
import csv
import json
import os
import struct
import sys
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import export_kbtu_labels as ex  # noqa: E402
from eval import load_kbtu_to_db as ld  # noqa: E402
from eval.kbtu_label import InputError  # noqa: E402


def _png(path, rgb):
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(rgb) * 4 for _ in range(4))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.fixture()
def fake(tmp_path):
    """10 записей индекса (8 kept). Пути: часть абсолютные (чужая машина), часть относительные, у части неверная папка."""
    root = tmp_path / "work"
    items = []
    for i in range(10):
        f = root / "full" / f"vid{i % 2}_sn{i:04d}_p00.png"
        _png(f, (20 * i, 100, 50))
        e = {"crop_id": f"c{i}", "video_id": f"D0{i % 2}", "snapshot_id": f"sn_{i:04d}", "person_idx": 0,
             "box_h": 100.0 + i, "kept": i < 8, "t": float(i)}
        if i % 3 == 0:
            e["full_path"] = f"/Users/someone/else/{f.name}"          # абсолютный путь чужой машины: ищем по имени
        elif i % 3 == 1:
            e["full_path"] = f"wrong_dir/{f.name}"                    # неверная папка
        else:
            e["full_path"] = f"full/{f.name}"
        items.append(e)
    idx = tmp_path / "index.json"
    idx.write_text(json.dumps(items), encoding="utf-8")
    return {"root": root, "index": idx, "db": tmp_path / "kbtu.db", "out": tmp_path / "out.csv", "tmp": tmp_path}


def _load(fake, **kw):
    msgs = []
    rep = ld.load(fake["index"], fake["root"], fake["db"], clips_root=fake["root"], expect=8, out=msgs.append, **kw)
    return rep, msgs


def test_load_only_kept_paths_relative_and_by_name(fake):
    rep, _ = _load(fake)
    assert rep["kept"] == 8 and rep["found"] == 8 and rep["missing"] == 0 and rep["loaded"] == 8
    assert rep["by_name"] >= 3
    import sqlite3
    rows = sqlite3.connect(str(fake["db"])).execute(
        "SELECT full_path, dataset, kept, box_h FROM gold_crops ORDER BY snapshot_id").fetchall()
    assert len(rows) == 8
    assert all(r[1] == "kbtu" and r[2] == 1 for r in rows)
    assert rows[0][0] == "full/vid0_sn0000_p00.png" and not rows[0][0].startswith("/")   # путь от корня, не копия картинки
    assert rows[0][3] == 100.0


def test_load_is_idempotent_and_keeps_labels(fake):
    _load(fake)
    from database import gold_loader as gl
    import sqlite3
    from agent.demo_db import Shim
    conn = Shim(sqlite3.connect(str(fake["db"])))
    assert gl.save_people_label(conn, "D00", "sn_0000", 0, "saniya", "red", "t-shirt", "да", None, 100.0, "male")[0]
    rep, _ = _load(fake)
    _load(fake)
    assert rep["loaded"] == 8
    n = sqlite3.connect(str(fake["db"])).execute("SELECT COUNT(*) FROM gold_crops").fetchone()[0]
    assert n == 8
    assert rep["labelers"] == {"saniya": 1}                      # метка пережила повторную загрузку


def test_missing_image_stops_unless_allowed(fake):
    (fake["root"] / "full" / "vid1_sn0003_p00.png").unlink()
    with pytest.raises(InputError):
        _load(fake)
    assert not fake["db"].exists()                               # ничего не создано
    rep, _ = _load(fake, allow_missing=True)
    assert rep["missing"] == 1 and rep["loaded"] == 8


def test_check_only_writes_nothing(fake):
    rep, _ = _load(fake, check_only=True)
    assert rep["found"] == 8 and not fake["db"].exists()


def test_db_inside_repo_must_be_ignored(fake):
    with pytest.raises(InputError):
        ld.load(fake["index"], fake["root"], ROOT / "zz_not_ignored.sqlx", clips_root=fake["root"], expect=8, out=lambda m: None)


def test_blind_and_export(fake):
    _load(fake)
    import sqlite3
    from agent.demo_db import Shim
    from database import gold_loader as gl
    conn = Shim(sqlite3.connect(str(fake["db"])))
    # чужая метка в той же базе (проверяем, что страница её не покажет, а выгрузка не возьмёт)
    assert gl.save_people_label(conn, "D00", "sn_0000", 0, "aigerim", "blue", "jacket", "да", None, 100.0, "female")[0]
    for i in (0, 1, 2, 3, 4):
        assert gl.save_people_label(conn, f"D0{i % 2}", f"sn_{i:04d}", 0, "saniya", "red", "t-shirt", "да",
                                    "black" if i == 1 else None, 100.0 + i, "unknown" if i == 2 else "male")[0]
    # метка под другим регистром имени: в выгрузке не должна дать дубль
    assert gl.save_people_label(conn, "D00", "sn_0000", 0, "Saniya", "green", "shirt", "да", None, 100.0, "female")[0]

    conn.raw.execute("UPDATE labels_gold_people SET labeled_at = '2999-01-01T00:00:00' WHERE labeler = 'Saniya'")
    conn.commit()
    todo = gl.next_crops(conn, "saniya", dataset="kbtu", limit=50)
    assert {k for c in todo for k in c} == {"video_id", "snapshot_id", "person_idx", "crop_id", "box_h", "full_path", "n_labels"}
    assert not any(k in c for c in todo for k in ("color", "type", "gender", "labeler"))   # чужих значений нет

    msgs = []
    rep = ex.export(fake["db"], fake["out"], "saniya", expect=8, say=msgs.append)
    assert rep["labeled"] == 5 and rep["total"] == 8 and rep["missing"] == 3
    assert any("размечено 5 из 8" in m for m in msgs)
    rows = list(csv.reader(open(fake["out"], encoding="utf-8")))
    assert rows[0] == ex.COLS == ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible",
                                  "box_h", "labeler", "gender", "dataset"]
    body = rows[1:]
    assert len(body) == 5 and {r[8] for r in body} == {"saniya"} and {r[10] for r in body} == {"kbtu"}
    by = {r[1]: r for r in body}
    assert by["sn_0001"][4] == "black" and by["sn_0000"][4] == ""   # пустые значения остаются пустыми
    assert by["sn_0000"][3] == "green" and by["sn_0000"][9] == "female"   # взята самая поздняя из двух регистров
    assert by["sn_0002"][9] == "unknown"


def test_export_without_db_and_tools_connect_sqlite(fake, monkeypatch):
    with pytest.raises(InputError):
        ex.export(fake["tmp"] / "none.db", fake["out"], say=lambda m: None)
    _load(fake)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///" + str(fake["db"]))
    from agent import tools
    from database import gold_loader as gl
    conn = tools._connect()                                       # то, что делает страница Labeling
    gl.apply_schema(conn)                                         # страница вызывает это при каждом запуске
    assert gl.gold_videos(conn, "kbtu") == ["D00", "D01"]
    assert gl.progress(conn, "saniya", "kbtu")["people_total"] == 8
