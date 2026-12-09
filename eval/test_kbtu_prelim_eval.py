"""Тест eval/kbtu_prelim_eval.py на фиктивных данных (реальные данные КБТУ не нужны).

    python -m pytest eval/test_kbtu_prelim_eval.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import kbtu_prelim_eval as pe  # noqa: E402
from eval.metrics import wilson_interval  # noqa: E402


def _preds(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "video_id", "snapshot_id", "person_idx", "dataset", "color_pred", "color_conf", "type_pred",
                    "type_conf", "gender_pred", "gender_conf", "ms_per_crop"])
        for i, (c, t, g) in enumerate(rows):
            w.writerow([f"c{i}", "V", f"sn_{i}", 0, "kbtu", c, 0.9, t, 0.9, g, 0.9, 1.0])


def _gold(path, rows, bom=False):
    with open(path, "w", newline="", encoding="utf-8-sig" if bom else "utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL if bom else csv.QUOTE_MINIMAL)
        w.writerow(["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler", "gender", "dataset"])
        for i, (c, t, v, g) in enumerate(rows):
            w.writerow(["V", f"sn_{i}", 0, c, "", t, v, 100, "x", g, "kbtu"])


@pytest.fixture()
def files(tmp_path):
    # предсказания: 6 кропов
    _preds(tmp_path / "p.csv", [("red", "shirt", "male"), ("red", "shirt", "male"), ("blue", "jacket", "female"),
                                ("blue", "jacket", "female"), ("black", "shirt", "male"), ("white", "shirt", "male")])
    # разметчик 1: цвет совпал 4 из 5 оцениваемых (кроп 5 «не видно» не считается), тип 3 из 5
    _gold(tmp_path / "g1.csv", [("red", "shirt", "да", "male"), ("red", "jacket", "да", "male"), ("blue", "jacket", "да", "female"),
                                ("green", "shirt", "частично", "female"), ("black", "jacket", "да", "male"),
                                ("white", "shirt", "не видно", "male")])
    # разметчик 2 (файл с BOM и кавычками, как у Айгерим): всё как предсказано
    _gold(tmp_path / "g2.csv", [("red", "shirt", "да", "male"), ("red", "shirt", "да", "male"), ("blue", "jacket", "да", "female"),
                                ("blue", "jacket", "да", "female"), ("black", "shirt", "да", "male"), ("white", "shirt", "да", "male")],
          bom=True)
    return tmp_path


def test_scores_by_hand(files):
    msgs = []
    res = pe.run({"m": files / "p.csv"}, {"a": files / "g1.csv", "b": files / "g2.csv"}, files / "out.md", say=msgs.append)
    c = res[("m", "a", "color")]
    # оцениваются 5 кропов (шестой «не видно»): совпали red, red, blue, black; green предсказан как blue
    assert (c["n"], c["acc"], c["skipped_visible"]) == (5, 4 / 5, 1)
    lo, hi = wilson_interval(4, 5)
    assert (c["lo"], c["hi"]) == pytest.approx((lo, hi))
    assert c["f1"] == pytest.approx((1 + 2 / 3 + 0 + 1) / 4)                 # red 1, blue 2/3, green 0, black 1
    assert c["top_share"] == pytest.approx(2 / 5)
    assert res[("m", "a", "type")]["acc"] == pytest.approx(2 / 5)
    assert res[("m", "a", "gender")]["acc"] == 1.0
    b = res[("m", "b", "color")]                                              # файл с BOM и кавычками читается
    assert (b["n"], b["acc"], b["f1"]) == (6, 1.0, pytest.approx(1.0))


def test_report_text_and_missing_predictions(files, tmp_path):
    msgs = []
    pe.run({"m": files / "p.csv"}, {"a": files / "g1.csv"}, files / "out.md", say=msgs.append)
    text = (files / "out.md").read_text(encoding="utf-8")
    assert "предварительно: эталон ещё не согласован" in text and "accuracy" in text
    # у модели нет предсказаний на часть кропов: они считаются отдельно, не как ошибки
    _preds(tmp_path / "short.csv", [("red", "shirt", "male")])
    res = pe.run({"m": tmp_path / "short.csv"}, {"a": files / "g1.csv"}, None, say=lambda m: None)
    s = res[("m", "a", "color")]
    assert s["n"] == 1 and s["no_pred"] == 4 and s["acc"] == 1.0


def test_no_pairs_gives_nothing_not_a_number(tmp_path, files):
    _preds(tmp_path / "empty.csv", [])
    res = pe.run({"m": tmp_path / "empty.csv"}, {"a": files / "g1.csv"}, None, say=lambda m: None)
    assert all(v is None for v in res.values())
    assert "нет" in pe.table_md(res)


def test_bad_args_and_out_path(files):
    with pytest.raises(pe.InputError):
        pe.parse_pairs(["без_равно"])
    with pytest.raises(pe.InputError):
        pe.run({"m": files / "nope.csv"}, {"a": files / "g1.csv"}, None, say=lambda m: None)
    with pytest.raises(pe.InputError):
        pe.run({"m": files / "p.csv"}, {"a": files / "g1.csv"}, ROOT / "zz_prelim_not_ignored.md", say=lambda m: None)
