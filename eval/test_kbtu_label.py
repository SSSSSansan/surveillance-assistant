"""Tests of eval/kbtu_label.py (T65). Synthetic data only: 10 solid-colour fake crops in a pytest tmp dir, no real KBTU data.
    py -m pytest eval/test_kbtu_label.py"""
import csv
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from eval import kbtu_label as kl

PIL = pytest.importorskip("PIL.Image")
VID = "kbtu_synthetic_clip"


def make_fake(base: Path, n=10, absolute=False) -> Path:
    """n одноцветных кропов + индекс в формате MEVA-индекса (crop_id, video_id, snapshot_id, person_idx, box_h, kept, path, full_path)."""
    full = base / "crops" / "full"
    full.mkdir(parents=True)
    items = []
    for i in range(n):
        name = f"sn_{i // 2:04d}_p{i % 2:02d}.jpg"
        PIL.new("RGB", (40, 90), (25 * i, 200 - 15 * i, 60)).save(full / name)
        rel = f"crops/full/{name}"
        items.append({"crop_id": name[:-4], "video_id": VID, "snapshot_id": f"sn_{i // 2:04d}", "person_idx": i % 2,
                      "box_h": 100.0 + i * 3.14, "kept": i not in (3, 7), "reason": "", "path": rel, "full_path": str(full / name) if absolute else rel,
                      "flag_edge": True, "hard": True, "dataset": "kbtu"})
    idx = base / "kbtu_crops_index.json"
    idx.write_text(json.dumps(items), encoding="utf-8")
    return idx


LAB = {"color": "red", "color_2": "", "type": "hoodie", "visible": "да", "gender": "female"}


@pytest.fixture
def env(tmp_path):
    idx = make_fake(tmp_path / "kbtu_local")
    out = tmp_path / "out" / "gold_people_kbtu_saniya.csv"
    return idx, tmp_path / "kbtu_local", out, tmp_path


def session(env, **kw):
    idx, root, out, repo = env
    return kl.Session(idx, root, out, kw.get("labeler", "Saniya"), repo_root=repo)


def test_only_kept_in_index_order_and_box_h_from_index(env):
    s = session(env)
    assert len(s.items) == 8
    assert [e["crop_id"] for e in s.items] == [f"sn_{i // 2:04d}_p{i % 2:02d}" for i in range(10) if i not in (3, 7)]
    assert s.missing == 0
    s.save(0, LAB)
    row = list(csv.DictReader(open(env[2], encoding="utf-8")))[0]
    assert row["box_h"] == "100.0"


def test_csv_format_and_vocab(env):
    s = session(env)
    s.save(0, LAB)
    s.save(1, {**LAB, "color": "black", "color_2": "gray", "type": "jacket", "visible": "спиной", "gender": "male"})
    with open(env[2], newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        assert rd.fieldnames == ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h",
                                 "labeler", "gender", "dataset"]
    gold = open("eval/gold_real/gold_people_saniya.csv", encoding="utf-8-sig").readline().strip().split(",")
    assert rd.fieldnames[:9] == gold
    assert {r["dataset"] for r in rows} == {"kbtu"} and {r["labeler"] for r in rows} == {"Saniya"}
    assert rows[1]["color_2"] == "gray" and rows[0]["color_2"] == ""
    for bad in ({"color": "pinkish"}, {"type": ""}, {"visible": "yes"}, {"gender": "m"}, {"color_2": "red"}, {"color": ""}):
        with pytest.raises(kl.InputError):
            s.save(2, {**LAB, **bad})
    assert len(list(csv.DictReader(open(env[2], encoding="utf-8")))) == 2  # плохие метки не записались


def test_resume_from_where_stopped_and_rewrite_keeps_order(env):
    s = session(env)
    for i in range(3):
        s.save(i, LAB)
    s2 = session(env)  # закрыли и открыли снова
    assert s2.first_unlabeled() == 3 and len(s2.labels) == 3
    assert s2.state()["start"] == 3 and s2.state()["items"][0]["label"]["color"] == "red"
    s2.save(0, {**LAB, "color": "blue"})  # исправили первый
    s2.save(3, LAB)
    rows = list(csv.DictReader(open(env[2], encoding="utf-8")))
    assert [r["snapshot_id"] + r["person_idx"] for r in rows] == ["sn_00000", "sn_00001", "sn_00010", "sn_00020"]
    assert rows[0]["color"] == "blue"


def test_blind_state_has_no_hints(env):
    st = session(env).state()
    assert set(st["items"][0]) == {"i", "found", "box_h", "label"} and st["items"][0]["label"] is None
    blob = json.dumps(st) + kl.PAGE
    for word in ("pseudo", "vlm", "hint", "flag_", "pred"):
        assert word not in blob.lower().replace("preventdefault", "")


def test_paths_other_than_expected_are_found_by_name(tmp_path):
    base = tmp_path / "kbtu_local"
    idx = make_fake(base, absolute=True)
    data = json.loads(idx.read_text())
    for e in data:  # абсолютные пути с чужой машины + путь в стиле Windows
        e["full_path"] = "C:\\Users\\x\\crops\\full\\" + Path(e["full_path"]).name if e["person_idx"] else "/nonexistent/abc/" + Path(e["full_path"]).name
        e["path"] = ""
    data[0]["full_path"] = "/nonexistent/abc/no_such_file.jpg"
    idx.write_text(json.dumps(data))
    s = kl.Session(idx, base, tmp_path / "o.csv", repo_root=tmp_path)
    assert s.missing == 1 and s.by_name_hits == 7 and len(s.items) == 8


def test_out_path_check(tmp_path):
    kl.check_out_path(tmp_path / "x.csv", repo_root=tmp_path / "repo")  # вне репо
    with pytest.raises(kl.InputError):
        kl.check_out_path(kl.ROOT / "eval" / "gold_people_kbtu_leak.csv")  # внутри репо, не в .gitignore
    kl.check_out_path(kl.ROOT / "kbtu_local" / "gold_people_kbtu_saniya.csv")  # kbtu_*/ закрыта .gitignore


def test_http_flow(env):
    s = session(env)
    srv, token = kl.make_server(s, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, data=None, t=token):
        req = urllib.request.Request(f"{base}{path}?t={t}", data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    try:
        assert call("/", t="wrong")[0] == 403
        code, body = call("/api/state")
        assert code == 200 and json.loads(body)["n"] == 8
        code, body = call("/crop/0")
        assert code == 200 and body[:2] == b"\xff\xd8"
        assert call("/api/save", {"i": 0, "label": {"color": "red"}})[0] == 400  # неполная метка
        assert call("/api/save", {"i": 0, "label": LAB}) == (200, b'{"ok": true, "labeled": 1}')
        assert call("/api/save", {"i": 99, "label": LAB})[0] == 400
        assert len(list(csv.DictReader(open(env[2], encoding="utf-8")))) == 1
    finally:
        srv.shutdown()
        srv.server_close()
