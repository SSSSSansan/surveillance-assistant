"""Тесты CV-части этапа 4 без YOLO и без интернета: флаги, дубли, сплит, утечка, инвентаризация, обезличивание.
    python -m pytest cv/test_stage4_cv.py -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.anonymize_frames import anonymize  # noqa: E402
from cv.build_train_set import finalize, make_split  # noqa: E402
from cv.check_split import check_leakage, date_of  # noqa: E402
from cv.crop_flags import add_flags, normalize_wb  # noqa: E402
from cv.dedup_crops import apply_dedup, find_near_duplicates  # noqa: E402
from cv.kbtu_inventory import clock_offset, name_start  # noqa: E402

VID = "2018-03-01.10-00-00.10-05-00.school.G421.r13"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # Windows: консоль cp1251, а мы печатаем кириллицу


def _sub(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=ENV)


def crop(i, snap, t, box, kept=True, reason=None, vid=VID):
    return {"crop_id": f"{snap}_p{i:02d}", "video_id": vid, "snapshot_id": snap, "person_idx": i, "t": t, "box": box,
            "box_h": box[3] - box[1], "kept": kept, "reason": reason, "frame_path": "f.jpg", "path": None, "h_bucket": ">150"}


def test_flags():
    cs = [crop(0, "s0", 0, [100, 100, 200, 400]), crop(1, "s0", 0, [110, 110, 210, 410]),  # перекрыты
          crop(2, "s0", 0, [0, 100, 50, 400]), crop(3, "s0", 0, [800, 100, 880, 150])]  # край / мелкий
    s = add_flags(cs, None, (1000, 500), min_h=100)
    assert cs[0]["flag_overlap"] and cs[1]["flag_overlap"] and not cs[0]["flag_edge"]
    assert cs[2]["flag_edge"] and cs[3]["flag_small"] and not cs[3]["flag_overlap"]
    assert s["hard"] == 1.0
    assert add_flags([crop(0, "s0", 0, [0, 0, 5, 5])], None, None)["edge_unknown"] == 1  # размер неизвестен -> None, не False


def test_dup_boxes_do_not_count_as_overlap():
    cs = [crop(0, "s0", 0, [100, 100, 200, 400]), crop(1, "s0", 0, [102, 100, 202, 400], kept=False, reason="dup_of_p00")]
    add_flags(cs, None, (1000, 500))
    assert not cs[0]["flag_overlap"]


def test_dedup_chain_keeps_one_and_moving_person_survives():
    cs = [crop(0, "s0", 0, [100, 100, 200, 400]), crop(0, "s1", 30, [101, 100, 201, 400]), crop(0, "s2", 60, [102, 100, 202, 400]),
          crop(1, "s0", 0, [500, 100, 600, 400]), crop(1, "s1", 30, [700, 100, 800, 400])]
    g = find_near_duplicates(cs, use_appearance=False)
    assert len(g) == 1 and len(g[0]) == 3
    assert apply_dedup(cs, g) == 2 and sum(c["kept"] for c in cs) == 3
    assert find_near_duplicates(cs, max_dt=10, use_appearance=False) == []


def test_split_by_date_and_leak():
    vids = [f"2018-03-{d:02d}.10-00-00.10-05-00.s.G421.r13" for d in (1, 2, 3, 4, 5)]
    tr, va, mode = make_split(vids, 0.2)
    assert mode == "by_date" and va and not set(tr) & set(va) and not {date_of(v) for v in tr} & {date_of(v) for v in va}
    assert check_leakage(tr, va, ["2018-03-15.x"]) == []
    assert check_leakage(tr, va, ["2018-03-01.x"])  # та же дата
    assert check_leakage(tr, va, [tr[0]])  # тот же video_id
    assert check_leakage(tr, va, ["2018-03-15.x"], {("a", "s", 0)}, {("a", "s", 0)})  # тот же кроп


def test_finalize(tmp_path):
    dirs = []
    for d in (1, 2, 3, 4):
        vid = f"2018-03-{d:02d}.10-00-00.10-05-00.school.G421.r13"
        (tmp_path / vid / "crops").mkdir(parents=True)
        items = [crop(0, "s0", 0, [10, 10, 60, 200], vid=vid), crop(0, "s1", 30, [11, 10, 61, 200], vid=vid)]
        for c in items:
            c["hard"] = False
        (tmp_path / vid / "crops" / "crops_index.json").write_text(json.dumps(items))
        dirs.append(tmp_path / vid)
    # у кропов нет картинок: дубли ищутся только по рамкам, проверим что без картинок finalize не падает
    import cv.dedup_crops as dd
    orig = dd.find_near_duplicates
    dd.find_near_duplicates = lambda items, **k: orig(items, use_appearance=False)
    import cv.build_train_set as b
    b.find_near_duplicates = dd.find_near_duplicates
    problems, st = finalize(dirs, tmp_path, ["2018-03-15.15-00-00.x"])
    assert problems == [] and st["clips"] == 4 and st["train_crops"] + st["val_crops"] == 4
    assert (tmp_path / "split.json").exists() and (tmp_path / "report.md").exists()


def test_wb_and_anonymize():
    img = np.full((40, 20, 3), (60, 60, 120), np.uint8)
    assert (normalize_wb(img, "gray_world", 0.0) == img).all()
    assert not (normalize_wb(img, "gray_world", 1.0) == img).all()
    fr = np.random.default_rng(0).integers(0, 255, (200, 100, 3), dtype=np.uint8)
    out = anonymize(fr, [[10, 20, 90, 180]], 0.3, draw=False)
    assert (out[20:60, 10:90] != fr[20:60, 10:90]).any() and (out[100:180, 10:90] == fr[100:180, 10:90]).all()


def test_inventory_helpers():
    assert clock_offset("2026-11-27 10:05:12", "2026-11-27 10:05:40") == 28.0
    assert clock_offset("2026-11-27 10:05:40", "2026-11-27 10:05:12") == -28.0
    assert name_start("cam1_2026-11-27_10-05-12").isoformat() == "2026-11-27T10:05:12"


# ---------- Windows: кириллица в путях (OpenCV читает/пишет такие пути молча неправильно) ----------

def _windows_like_cv2(monkeypatch):
    """Эмулирует OpenCV на Windows: пути с не-ASCII символами не читаются и не пишутся."""
    ri, wi, VC = cv2.imread, cv2.imwrite, cv2.VideoCapture
    monkeypatch.setattr(cv2, "imread", lambda p, *a, **k: None if not str(p).isascii() else ri(p, *a, **k))
    monkeypatch.setattr(cv2, "imwrite", lambda p, *a, **k: False if not str(p).isascii() else wi(p, *a, **k))

    class VCW(VC):
        def __init__(self, p, *a, **k):
            super().__init__("" if not str(p).isascii() else p, *a, **k)
    monkeypatch.setattr(cv2, "VideoCapture", VCW)


def test_imgio_roundtrip_in_cyrillic_dir(tmp_path, monkeypatch):
    from cv.imgio import imread, imwrite
    _windows_like_cv2(monkeypatch)
    p = tmp_path / "Арай" / "кроп.png"
    img = np.full((8, 4, 3), (10, 20, 30), np.uint8)
    assert cv2.imwrite(str(p), img) is False  # sanity: обычный cv2 в этой эмуляции не справляется
    assert imwrite(p, img) and (imread(p) == img).all()


def test_inventory_probe_on_cyrillic_path(tmp_path, monkeypatch):
    import shutil
    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("нужен ffmpeg")
    from cv.kbtu_inventory import scan
    d = tmp_path / "Документы"
    d.mkdir()
    vw = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    grad = np.tile(np.linspace(40, 255, 64, dtype=np.uint8), (48, 1))
    frame = np.dstack([grad // 4, grad // 4, grad])  # красный градиент: цвет есть, кадр не "ровный"
    for _ in range(25):
        vw.write(frame)
    vw.release()
    (tmp_path / "v.avi").rename(d / "запись.avi")
    _windows_like_cv2(monkeypatch)
    rows = scan([d], 3)
    assert rows[0]["light_guess"] == "день" and rows[0]["mean_s"] > 0.5  # яркий красный: цвет есть, не "?"


# ---------- этап T57: фильтр часов, отчёт, контактный лист ----------

def test_hours_filter():
    from cv.build_train_set import hour_of, in_hours
    n = "drops-123-r13/2018-03-13/15/2018-03-13.15-50-00.15-55-00.school.G421.r13.avi"
    assert hour_of(n) == 15 and in_hours(n, (8, 19)) and not in_hours(n, (8, 12)) and in_hours(n, None)
    assert not in_hours("2018-03-13.02-10-00.02-15-00.school.G421.r13.avi", (8, 19))
    assert in_hours("непонятное_имя.avi", (8, 19))  # час неизвестен: не выбрасываем


def test_report_warns_when_val_shares_date_and_logs_tries(tmp_path):
    from cv.build_train_set import finalize
    dirs = []
    for vid in ("2018-03-13.15-50-00.15-55-00.school.G421.r13", "2018-03-13.16-20-00.16-25-00.school.G421.r13",
                "2018-03-13.17-42-52.17-45-00.school.G421.r13"):  # одна дата: val точно делит её с train
        (tmp_path / vid / "crops").mkdir(parents=True)
        items = [crop(0, "s0", 0, [10, 10, 60, 200], vid=vid)]
        items[0]["hard"] = False
        (tmp_path / vid / "crops" / "crops_index.json").write_text(json.dumps(items), encoding="utf-8")
        dirs.append(tmp_path / vid)
    tried = [{"clip": "x.avi", "people_mean": 0.4, "status": "отброшен (< 3.0)"}]
    problems, st = finalize(dirs, tmp_path, ["2018-03-15.15-00-00.x"], tried=tried)
    rep = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert problems == [] and st["mode"] == "by_clip"
    assert "ВНИМАНИЕ: val делит даты с train" in rep and "Журнал отбора" in rep and "x.avi" in rep


def test_contact_sheet(tmp_path):
    from cv.dedup_crops import contact_sheet
    from cv.imgio import imwrite
    cs = []
    for k in range(3):
        p = tmp_path / f"c{k}.png"
        imwrite(p, np.full((60, 30, 3), 50 * k, np.uint8))
        c = crop(0, f"s{k}", 30 * k, [100, 100, 130, 160])
        c["full_path"] = str(p)
        cs.append(c)
    assert contact_sheet(cs, [[0, 1, 2]], tmp_path / "sheet.jpg") and (tmp_path / "sheet.jpg").exists()


def test_merge_index_replaces_same_video(tmp_path):
    from cv.make_crops import merge_index
    p = tmp_path / "kbtu_crops_index.json"
    a = [crop(0, "s0", 0, [1, 1, 50, 120], vid="clipA")]
    b = [crop(0, "s0", 0, [1, 1, 50, 120], vid="clipB"), crop(1, "s0", 0, [60, 1, 110, 120], vid="clipB")]
    assert merge_index(p, a) == 1 and merge_index(p, b) == 3
    assert merge_index(p, b) == 3  # повторный запуск того же клипа не плодит дубли


def test_manual_offset_with_uncertainty(tmp_path):
    out = tmp_path / "off.json"
    r = _sub([sys.executable, "-m", "cv.kbtu_inventory", "offset", "--manual", "-30", "--uncertainty", "30", "--write", str(out)])
    assert r.returncode == 0, r.stderr
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["offset_sec"] == -30 and rec["uncertainty_sec"] == 30 and rec["manual"] is True
    r2 = _sub([sys.executable, "-m", "cv.kbtu_inventory", "offset"])
    assert r2.returncode != 0  # без пары и без --manual: понятная ошибка, а не молчаливый ноль


def test_check_split_fails_on_missing_index(tmp_path):
    sp = tmp_path / "split.json"
    sp.write_text(json.dumps({"train": ["2018-03-01.a"], "val": [], "test": ["2018-03-15.b"]}), encoding="utf-8")
    r = _sub([sys.executable, "-m", "cv.check_split", "--split", str(sp), "--test-index", str(tmp_path / "нет_такого.json")])
    assert r.returncode == 1 and "файл не найден" in r.stdout


def test_split_balances_crops_not_clips():
    """Реальные числа первого большого запуска: одна дата (03-13) = 69% кропов. Старый сплит отдавал её целиком в val."""
    w = {}
    for d, n in (("2018-03-13", 1130), ("2018-05-16", 206), ("2018-03-05", 128), ("2018-03-08", 110), ("2018-03-12", 35), ("2018-03-11", 28)):
        for k in range(3):
            w[f"{d}.1{k}-00-00.1{k}-05-00.school.G421.r13"] = n // 3
    tr, va, mode = make_split(list(w), 0.2, 0, w)
    frac = sum(w[v] for v in va) / sum(w.values())
    assert mode == "by_date" and abs(frac - 0.2) < 0.06 and not {date_of(v) for v in tr} & {date_of(v) for v in va}


def test_light_guess_flat_gray_color(tmp_path):
    import shutil
    import subprocess
    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("нужен ffmpeg")
    from cv.kbtu_inventory import scan

    def mk(name, vf):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", vf, "-c:v", "mpeg4", str(tmp_path / name)], check=True)
    mk("color.mp4", "testsrc2=size=320x180:rate=25:duration=6")
    mk("gray.mp4", "testsrc2=size=320x180:rate=25:duration=6,hue=s=0")
    mk("flat.mp4", "color=c=gray:size=320x180:rate=25:duration=6")
    g = {r["file"]: r["light_guess"] for r in scan([tmp_path], 4)}
    assert g == {"color.mp4": "день", "gray.mp4": "ИК/ч-б?", "flat.mp4": "кадры не прочитаны"}


def test_interval_is_recorded(tmp_path):
    from cv.build_train_set import clip_interval, finalize
    vid = "2018-03-01.10-00-00.10-05-00.school.G421.r13"
    items = [crop(0, f"s{k}", 15.0 * k, [10, 10, 60, 200], vid=vid) for k in range(4)]
    assert clip_interval(items) == 15.0
    (tmp_path / vid / "crops").mkdir(parents=True)
    for c in items:
        c["hard"] = False
    (tmp_path / vid / "crops" / "crops_index.json").write_text(json.dumps(items), encoding="utf-8")
    finalize([tmp_path / vid], tmp_path, ["2018-03-15.x"])
    assert json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))["params"]["interval_sec"] == [15.0]
    assert "интервал срезов: 15.0 с" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_resplit_keeps_selection_journal(tmp_path):
    from cv.build_train_set import extract_journal, finalize
    old = ("# Отчёт\n\nКлипов: 27 (train 14, val 13)\n## Журнал отбора кандидатов\n\n| клип | людей | результат |\n|---|---|---|\n"
           "| x.avi | 0.4 | отброшен (< 2.0) |\n\n\n**Итого кропов после дедупликации: 1637**\n")
    j = extract_journal(old)
    assert j.startswith("## Журнал отбора кандидатов") and "x.avi" in j and "Итого" not in j and "train 14" not in j
    assert extract_journal("нет такого раздела") is None
    vid = "2018-03-01.10-00-00.10-05-00.school.G421.r13"
    (tmp_path / vid / "crops").mkdir(parents=True)
    it = [crop(0, "s0", 0, [10, 10, 60, 200], vid=vid)]
    it[0]["hard"] = False
    (tmp_path / vid / "crops" / "crops_index.json").write_text(json.dumps(it), encoding="utf-8")
    finalize([tmp_path / vid], tmp_path, ["2018-03-15.x"], journal_md=j)
    rep = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "x.avi" in rep and "train 14" not in rep  # журнал сохранён, а старые числа train/val не перенесены


def test_scan_does_not_overwrite_edited_md(tmp_path):
    import shutil
    if not shutil.which("ffmpeg"):
        import pytest
        pytest.skip("нужен ffmpeg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=10:duration=3", "-c:v", "mpeg4",
                    str(tmp_path / "v.mp4")], check=True)
    md = tmp_path / "kbtu_data.md"
    md.write_text("РУЧНЫЕ ПРАВКИ", encoding="utf-8")
    r = _sub([sys.executable, "-m", "cv.kbtu_inventory", "scan", str(tmp_path / "v.mp4"), "--csv", str(tmp_path / "i.csv"), "--md", str(md)])
    assert r.returncode == 0 and md.read_text(encoding="utf-8") == "РУЧНЫЕ ПРАВКИ" and (tmp_path / "kbtu_data.new.md").exists()
    r = _sub([sys.executable, "-m", "cv.kbtu_inventory", "scan", str(tmp_path / "v.mp4"), "--csv", str(tmp_path / "i.csv"), "--md", str(md), "--force"])
    assert "РУЧНЫЕ ПРАВКИ" not in md.read_text(encoding="utf-8")


def test_wb_ablation_table(tmp_path, monkeypatch):
    import cv.wb_ablation as w
    import ml.gold
    from cv.imgio import imwrite
    items = []
    for i in range(12):
        p = tmp_path / f"c{i}.png"
        imwrite(p, np.full((40, 20, 3), (30, 30, 200) if i % 2 else (200, 60, 30), np.uint8))
        items.append({"crop_id": f"sn_0000_p{i:02d}", "video_id": "v", "snapshot_id": "sn_0000", "person_idx": i, "kept": True,
                      "path": str(p), "hard": bool(i % 3 == 0), "box_h": 90})
    idx = tmp_path / "idx.json"
    idx.write_text(json.dumps(items), encoding="utf-8")
    gold = {("v", "sn_0000", i): {"color": "red" if i % 2 else "blue", "type": None, "gender": None, "visible": "да", "box_h": 90} for i in range(12)}
    monkeypatch.setattr(w, "get_gold", lambda *a, **k: gold)
    monkeypatch.setattr(sys, "argv", ["wb", "--index", str(idx), "--out", str(tmp_path / "wb.md")])
    w.main()
    md = (tmp_path / "wb.md").read_text(encoding="utf-8")
    assert "macro-F1" in md and "всегда black" in md and "Бонферрони" in md and md.count("\n| ") >= 6
