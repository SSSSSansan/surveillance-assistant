"""Тесты eval/kbtu_agreement.py и eval/build_consensus_kbtu.py на фиктивных метках (данные КБТУ не нужны).

    python -m pytest eval/test_kbtu_agreement.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import build_consensus_kbtu as bc  # noqa: E402
from eval import kbtu_agreement as ag  # noqa: E402
from eval.kbtu_label import InputError  # noqa: E402
from eval.metrics import wilson_interval  # noqa: E402

COLS = ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler", "gender", "dataset"]


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)


def _row(i, color, typ="t-shirt", vis="да", gender="male", c2="", who="x"):
    return ["D01", f"sn_{i:04d}", 0, color, c2, typ, vis, 100 + i, who, gender, "kbtu"]


@pytest.fixture()
def labels(tmp_path):
    """10 общих кропов. Цвет: 8 из 10 совпало (red/brown, brown/red), kappa = 0.5833. Тип: 9 из 10. visible: 7 из 10."""
    ca = ["red"] * 6 + ["brown"] * 4
    cb = ["red"] * 5 + ["brown"] * 4 + ["red"]
    # расхождения: кроп 5 (Сания red, Айгерим brown) и кроп 9 (Сания brown, Айгерим red); обе доли red/brown 6:4, pe = 0.52
    ta = ["t-shirt"] * 10
    tb = ["t-shirt"] * 9 + ["shirt"]
    va = ["да"] * 10
    vb = ["да"] * 7 + ["частично", "спиной", "частично"]
    a = [_row(i, ca[i], ta[i], va[i], who="saniya", c2="black" if i == 0 else "") for i in range(10)]
    b = [_row(i, cb[i], tb[i], vb[i], who="aigerim", c2="black" if i == 0 else ("white" if i == 1 else "")) for i in range(10)]
    pa, pb = tmp_path / "s.csv", tmp_path / "a.csv"
    _write(pa, a)
    _write(pb, b)
    return pa, pb, tmp_path


def test_stats_match_hand_calculation(labels):
    pa, pb, _ = labels
    a, _ = ag.load_labels(pa)
    b, _ = ag.load_labels(pb)
    pairs = ag.common_pairs(a, b)
    s = ag.field_stats(pairs, "color")
    assert (s["n"], s["k"]) == (10, 8)
    assert s["pct"] == pytest.approx(80.0)
    assert s["kappa"] == pytest.approx((0.8 - 0.52) / 0.48, abs=1e-9)    # pe = 0.6*0.6 + 0.4*0.4
    lo, hi = wilson_interval(8, 10)
    assert (s["lo"], s["hi"]) == pytest.approx((100 * lo, 100 * hi))
    assert ag.field_stats(pairs, "gender")["pct"] == 100.0
    c2 = ag.color2_stats(pairs)
    assert c2["a_set"] == 1 and c2["b_set"] == 2 and c2["both_n"] == 1 and c2["both_k"] == 1 and c2["any_n"] == 2


def test_disputes_grouped_and_empty_decision(labels):
    pa, pb, tmp = labels
    msgs = []
    rep = ag.run(pa, pb, tmp / "rep.md", tmp / "d.csv", tmp / "q.md", say=msgs.append)
    assert rep["pairs"] == 10 and rep["claimed_ok"] is False
    assert any("НЕ СОВПАЛО" in m for m in msgs)
    rows = list(csv.reader(open(tmp / "d.csv", encoding="utf-8-sig")))
    assert rows[0] == ag.DISPUTE_HEADER
    body = rows[1:]
    assert all(r[6] == "" for r in body)                                  # решения не придуманы
    fields = [r[3] for r in body]
    assert fields == sorted(fields, key=ag.FIELDS.index)                  # сгруппировано по полю
    color = [(r[4], r[5]) for r in body if r[3] == "color"]
    assert color == [("brown", "red"), ("red", "brown")]                  # одна неупорядоченная пара, оба направления рядом
    text = (tmp / "rep.md").read_text(encoding="utf-8")
    assert "sn_" not in text and "согласие" in text                       # в отчёте нет ключей кропов
    q = (tmp / "q.md").read_text(encoding="utf-8")
    assert "Граница red / brown" in q and "Расхождений: 2" in q and "sn_0005" in q


def _decisions(tmp, a, b, fill):
    pairs = ag.common_pairs(a, b)
    rows = ag.dispute_rows(pairs)
    for r in rows:
        r[6] = fill.get((r[1], r[3]), "")
    ag.write_csv(tmp / "d2.csv", ag.DISPUTE_HEADER, rows)
    return tmp / "d2.csv"


def test_consensus_unresolved_decisions_and_no_majority(labels):
    pa, pb, tmp = labels
    a, _ = ag.load_labels(pa)
    b, _ = ag.load_labels(pb)
    d0 = _decisions(tmp, a, b, {})
    r0 = bc.run(pa, pb, d0, tmp / "c0.csv", say=lambda m: None)
    nd = len(ag.dispute_rows(ag.common_pairs(a, b)))
    assert r0["unresolved"] == nd and r0["decisions"] == 0
    d1 = _decisions(tmp, a, b, {("sn_0005", "color"): "brown", ("sn_0009", "color"): "red", ("sn_0007", "visible"): "частично"})
    r1 = bc.run(pa, pb, d1, tmp / "c1.csv", say=lambda m: None)
    assert r1["decisions"] == 3 and r1["unresolved"] == nd - 3
    rows = list(csv.DictReader(open(tmp / "c1.csv", encoding="utf-8")))
    by = {r["snapshot_id"]: r for r in rows}
    assert by["sn_0005"]["color_final"] == "brown" and by["sn_0005"]["color_status"] == "решено вручную"
    assert by["sn_0001"]["color_final"] == "red" and by["sn_0001"]["color_status"] == "единогласно"
    assert by["sn_0008"]["visible_final"] == "" and by["sn_0008"]["visible_status"] == "спор"
    assert "большинство" not in open(tmp / "c1.csv", encoding="utf-8").read()
    assert by["sn_0000"]["color_2_final"] == "black" and by["sn_0001"]["color_2_final"] == ""
    assert rows[0]["dataset"] == "kbtu" and rows[0]["n_raters"] == "2"
    assert list(rows[0])[:6] == ["dataset", "video_id", "snapshot_id", "person_idx", "box_h", "n_raters"]


def test_bad_decisions_are_rejected(labels):
    pa, pb, tmp = labels
    a, _ = ag.load_labels(pa)
    b, _ = ag.load_labels(pb)
    bad = _decisions(tmp, a, b, {("sn_0005", "color"): "purple-ish"})
    with pytest.raises(InputError):
        bc.run(pa, pb, bad, tmp / "c.csv", say=lambda m: None)
    # устаревший файл споров: голоса не совпадают с разметками
    ok = _decisions(tmp, a, b, {("sn_0005", "color"): "brown"})
    rows = list(csv.reader(open(ok, encoding="utf-8-sig")))
    for r in rows[1:]:
        if r[1] == "sn_0005" and r[3] == "color":
            r[4] = "green"
    with open(ok, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(InputError):
        bc.run(pa, pb, ok, tmp / "c.csv", say=lambda m: None)


def test_missing_file_and_out_path(labels):
    pa, pb, tmp = labels
    with pytest.raises(InputError):
        ag.run(pa, tmp / "nope.csv", tmp / "r.md")
    with pytest.raises(InputError):
        ag.run(pa, pb, tmp / "r.md", ROOT / "zz_disputes_not_ignored.csv")   # в репо и не закрыт .gitignore


def test_resolved_file_only_when_nothing_unresolved(labels):
    pa, pb, tmp = labels
    a, _ = ag.load_labels(pa)
    b, _ = ag.load_labels(pb)
    out = tmp / "resolved.csv"
    bc.run(pa, pb, _decisions(tmp, a, b, {}), tmp / "c0.csv", out, say=lambda m: None)
    assert not out.exists()                                               # есть споры: файл эталона не пишется
    full = {(r[1], r[3]): (r[5] if r[3] != "visible" else "частично") for r in ag.dispute_rows(ag.common_pairs(a, b))}
    r = bc.run(pa, pb, _decisions(tmp, a, b, full), tmp / "c1.csv", out, say=lambda m: None)
    assert r["unresolved"] == 0 and out.exists()
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 10 and {x["labeler"] for x in rows} == {"consensus"} and not any(x["color"] == "" for x in rows)
    assert list(rows[0]) == bc.RESOLVED_COLS
    # bench_clothing читает этот файл как одного разметчика
    from eval.bench_common import load_gold_people
    gold, info = load_gold_people(str(out))
    assert info["n_objects"] == 10 and info["n_color_ties"] == 0 and info["n_type_ties"] == 0
