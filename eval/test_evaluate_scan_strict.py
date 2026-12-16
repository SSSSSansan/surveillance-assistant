"""Тесты eval/evaluate_scan_strict.py на синтетике (без реальных данных КБТУ)."""
import json
import tempfile
from pathlib import Path

from eval import evaluate_scan_strict as S


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"[{status}] {label}")
    return cond


def test_load_gold_interactions_filters_type_and_keeps_zone():
    data = {"events": [
        {"event_id": "g1", "event_type": "pick_up", "t_start": 10, "t_end": 10, "zone_id": "table_1"},
        {"event_id": "g2", "event_type": "enter", "t_start": 5, "t_end": 5, "zone_id": "door"},
        {"event_id": "g3", "event_type": "put_down", "t_start": 20, "t_end": 21, "zone_id": None},
    ]}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "gold.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        out = S.load_gold_interactions(p)
    ok = check("enter исключён, 2 interactions остались", len(out) == 2)
    ok &= check("zone_id сохранён как есть, включая None", out[1]["zone_id"] is None)
    return ok


def test_load_scan_events_excludes_door():
    data = {"video_id": "v", "events": [
        {"event_id": "s1", "t_start": 0, "t_end": 1, "zone_id": "door"},
        {"event_id": "s2", "t_start": 2, "t_end": 3, "zone_id": "table_1"},
    ]}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "scan.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        out = S.load_scan_events(p)
    return check("door-окно исключено, осталось 1", len(out) == 1 and out[0]["event_id"] == "s2")


def test_split_long_cuts_into_6s_chunks():
    preds = [{"event_id": "p1", "t_start": 0.0, "t_end": 20.0, "zone_id": "table_1"},  # 20с > 12с
             {"event_id": "p2", "t_start": 0.0, "t_end": 5.0, "zone_id": "table_1"}]   # короче порога
    out = S.split_long(preds, chunk=6.0, long_thresh=12.0)
    p1_parts = [p for p in out if p["event_id"].startswith("p1_part")]
    p2_parts = [p for p in out if p["event_id"] == "p2"]
    ok = check("20с интервал разрезан на 4 куска (6+6+6+2)", len(p1_parts) == 4)
    ok &= check("последний кусок короче chunk", abs((p1_parts[-1]["t_end"] - p1_parts[-1]["t_start"]) - 2.0) < 1e-9)
    ok &= check("короткий интервал не тронут", len(p2_parts) == 1)
    return ok


def test_match_requires_zone_equality():
    gold = [{"event_id": "g1", "t_start": 10.0, "t_end": 10.0, "zone_id": "table_1"}]
    pred_same_zone = [{"event_id": "p1", "t_start": 9.0, "t_end": 11.0, "zone_id": "table_1"}]
    pred_other_zone = [{"event_id": "p2", "t_start": 9.0, "t_end": 11.0, "zone_id": "chair_2"}]
    m_same = S.match_one_to_one(gold, pred_same_zone, tolerance=3, require_zone=True)
    m_other = S.match_one_to_one(gold, pred_other_zone, tolerance=3, require_zone=True)
    ok = check("совпадение по времени и зоне -> TP=1", m_same["TP"] == 1)
    ok &= check("совпадение по времени, но НЕ по зоне -> TP=0", m_other["TP"] == 0)
    return ok


def test_match_none_zone_never_matches():
    gold = [{"event_id": "g1", "t_start": 10.0, "t_end": 10.0, "zone_id": None}]
    pred = [{"event_id": "p1", "t_start": 10.0, "t_end": 10.0, "zone_id": "table_1"}]
    m = S.match_one_to_one(gold, pred, tolerance=5, require_zone=True)
    return check("gold без zone_id никогда не совпадает (FN)", m["TP"] == 0 and m["FN"] == 1)


def test_match_is_one_to_one_hungarian():
    """Один pred не должен закрывать два gold одновременно."""
    gold = [{"event_id": "g1", "t_start": 10.0, "t_end": 10.0, "zone_id": "table_1"},
            {"event_id": "g2", "t_start": 10.5, "t_end": 10.5, "zone_id": "table_1"}]
    pred = [{"event_id": "p1", "t_start": 9.0, "t_end": 12.0, "zone_id": "table_1"}]
    m = S.match_one_to_one(gold, pred, tolerance=3, require_zone=True)
    ok = check("1 pred покрывает оба gold по времени, но TP максимум 1 (не 2)", m["TP"] == 1)
    ok &= check("второй gold остаётся FN", m["FN"] == 1)
    return ok


def test_match_tolerance_boundary():
    gold = [{"event_id": "g1", "t_start": 10.0, "t_end": 10.0, "zone_id": "table_1"}]
    pred_in = [{"event_id": "p1", "t_start": 13.0, "t_end": 13.0, "zone_id": "table_1"}]  # dist=3
    m_tol3 = S.match_one_to_one(gold, pred_in, tolerance=3, require_zone=True)
    m_tol1 = S.match_one_to_one(gold, pred_in, tolerance=1, require_zone=True)
    ok = check("расстояние 3с помещается в допуск 3с -> TP=1", m_tol3["TP"] == 1)
    ok &= check("расстояние 3с НЕ помещается в допуск 1с -> TP=0", m_tol1["TP"] == 0)
    return ok


def test_duration_stats():
    preds = [{"t_start": 0, "t_end": 5}, {"t_start": 0, "t_end": 13}, {"t_start": 0, "t_end": 20}]
    s = S.duration_stats(preds, long_thresh=12.0)
    return check("2 из 3 интервалов длиннее 12с", s["n_long"] == 2 and s["n"] == 3)


def run_all():
    tests = [test_load_gold_interactions_filters_type_and_keeps_zone,
             test_load_scan_events_excludes_door,
             test_split_long_cuts_into_6s_chunks,
             test_match_requires_zone_equality,
             test_match_none_zone_never_matches,
             test_match_is_one_to_one_hungarian,
             test_match_tolerance_boundary,
             test_duration_stats]
    results = [t() for t in tests]
    print(f"\nпройдено {sum(results)}/{len(results)}")
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if run_all() else 1)
