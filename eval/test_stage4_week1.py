"""Tests of stage 4, week 1 (Saniya): consensus, score_consensus, gender, pseudo_labels, cascade, bench_clothing dataset.
Synthetic data only (video_id contains 'synthetic'); no GPU, no server, no real crops.   py -m pytest eval/test_stage4_week1.py"""
import csv
import json
import random
from pathlib import Path

import pytest

from eval import bench_common  # noqa: F401  (puts vlm/ on sys.path)
from eval import cascade, consensus, gender_eval, metrics as M, score_consensus as sc
from eval.bench_common import write_csv
from vlm import pseudo_labels as pl

VID = "synthetic_stage4_a"
HEAD = ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler", "gender"]


def labels(tmp_path, per_labeler: dict, name="gold_people_{}.csv") -> list:
    """per_labeler = {"Ann": [(person_idx, color, type, visible, gender), ...]} -> one CSV per labeler."""
    paths = []
    for lab, items in per_labeler.items():
        rows = [[VID, "sn_0000", i, c, "", t, v, 120.0, lab, g] for i, c, t, v, g in items]
        p = tmp_path / name.format(lab)
        write_csv(p, HEAD, rows)
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------- consensus ---
def test_vote_rules():
    assert consensus.vote([("a", "x"), ("b", "x"), ("c", "y")])[:2] == ("x", consensus.MAJORITY)
    assert consensus.vote([("a", "x"), ("b", "x"), ("c", "x")])[:2] == ("x", consensus.UNANIMOUS)
    assert consensus.vote([("a", "x"), ("b", "y"), ("c", "z")])[:2] == ("", consensus.DISPUTE)
    assert consensus.vote([("a", "x"), ("b", "y")])[:2] == ("", consensus.DISPUTE)
    assert consensus.vote([("a", "x"), ("b", "")])[:2] == ("x", consensus.SINGLE)
    assert consensus.vote([("a", ""), ("b", "")])[:2] == ("", consensus.NONE_)


def test_consensus_files_and_no_overwrite(tmp_path):
    paths = labels(tmp_path, {
        "Ann": [(0, "black", "jacket", "да", "male"), (1, "red", "coat", "да", "female")],
        "Bob": [(0, "black", "jacket", "да", "male"), (1, "pink", "hoodie", "да", "unknown")],
        "Cy": [(0, "gray", "jacket", "да", "male"), (1, "blue", "shirt", "не видно", "female")]})
    before = {p: Path(p).read_bytes() for p in paths}
    res = consensus.run(paths, tmp_path / "out")
    cons = {c["person_idx"]: c for c in res["consensus"]}
    assert cons[0]["color_final"] == "black" and cons[0]["color_status"] == consensus.MAJORITY
    assert cons[1]["color_final"] == "" and cons[1]["color_status"] == consensus.DISPUTE  # all three differ: left empty
    assert cons[1]["type_final"] == "" and cons[1]["gender_final"] == "female"
    assert {d["field"] for d in res["disputes"]} == {"color", "type"}
    assert all(d["decision"] == "" for d in res["disputes"])
    assert before == {p: Path(p).read_bytes() for p in paths}  # source labels untouched
    assert (tmp_path / "out" / "people_consensus.csv").exists() and (tmp_path / "out" / "consensus_summary.md").exists()


def test_consensus_without_gender_column(tmp_path):
    p = tmp_path / "gold_people_x.csv"
    write_csv(p, HEAD[:-1], [[VID, "sn_0000", 0, "black", "", "jacket", "да", 100.0, "Ann"]])
    res = consensus.run([str(p)], tmp_path / "out")
    assert "gender_final" not in res["consensus"][0]


def test_consensus_refuses_gold_real_folder(tmp_path):
    (tmp_path / "gold_real").mkdir()
    p = labels(tmp_path, {"Ann": [(0, "black", "jacket", "да", "male")]})
    with pytest.raises(SystemExit):
        consensus.run(p, tmp_path / "gold_real")


# ------------------------------------------------------------------ metrics ---
def test_wilson_and_f1_and_mcnemar():
    lo, hi = M.wilson_interval(255, 300)
    assert 0.80 < lo < 0.85 < hi < 0.89 and (hi - lo) / 2 < 0.045
    assert M.wilson_interval(0, 0)[0] != M.wilson_interval(0, 0)[0]  # nan
    # classes only in predictions do not enter the gold-class macro-F1
    assert M.macro_f1_gold(["a", "a", "b"], ["a", "c", "b"]) == pytest.approx((2 / 3 + 1.0) / 2)
    assert M.mcnemar_exact_p([True] * 10, [False] * 10) < 0.01
    assert M.mcnemar_exact_p([True, False], [True, False]) == 1.0


def test_leader_group_winner_only_if_gap_exceeds_interval():
    def mk(acc, n=300):
        k = round(acc * n)
        lo, hi = M.wilson_interval(k, n)
        return {"color_acc": k / n, "color_lo": lo, "color_hi": hi}
    tie = sc.leader_group([("A", mk(0.85)), ("B", mk(0.83)), ("C", mk(0.60))], "color")
    assert tie[3] is None and set(tie[1]) == {"A", "B"}
    win = sc.leader_group([("A", mk(0.90)), ("B", mk(0.70))], "color")
    assert win[3] == "A"


def test_score_consensus_gold_filters(tmp_path):
    paths = labels(tmp_path, {
        "Ann": [(0, "black", "jacket", "да", ""), (1, "red", "coat", "не видно", ""), (2, "blue", "shirt", "да", "")],
        "Bob": [(0, "black", "jacket", "да", ""), (1, "red", "coat", "не видно", ""), (2, "green", "hoodie", "да", "")],
        "Cy": [(0, "black", "jacket", "да", ""), (1, "red", "coat", "не видно", ""), (2, "gray", "sweater", "да", "")]})
    consensus.run(paths, tmp_path / "c")
    gold = sc.load_gold(tmp_path / "c" / "people_consensus.csv", "meva")
    assert list(gold) == [(VID, "sn_0000", 0)]  # 'не видно' dropped, color dispute dropped
    ex = {(VID, "sn_0000", 0)}
    assert sc.load_gold(tmp_path / "c" / "people_consensus.csv", "meva", ex) == {}


# ------------------------------------------------------------------- gender ---
def test_prompt_e_is_prompt_a_plus_gender():
    import prompts
    a, e = prompts.PROMPT_A, prompts.PROMPT_E
    assert e != a and '"gender"' in e and "male" in e and "unknown" in e
    assert e.replace(prompts._E_GENDER_ITEM, "").replace('"gender": "...", ', "") == a  # nothing else changed
    assert "E" in prompts.VARIANTS and prompts.VARIANTS[:4] == ("A", "B", "C", "D")


def test_parse_gender_and_old_answers_unchanged():
    from vlm.describers import vlm_api
    from vlm.describers.base import make_answer
    p, w = vlm_api.parse_crop_e('{"clothing_color": "black", "clothing_type": "jacket", "gender": "Woman", "description": "x"}')
    assert p["gender"] == "female" and p["clothing_color"] == "black"
    p, w = vlm_api.parse_crop_e('{"clothing_color": "black", "clothing_type": "jacket", "description": "x"}')
    assert p["gender"] == "unknown" and any("gender" in x for x in w)
    p, _ = vlm_api.parse_crop_e('{"clothing_color": "red", "clothing_type": "coat", "gender": "robot", "description": "x"}')
    assert p["gender"] == "unknown"
    assert "gender" not in make_answer(color="red")  # old methods: contract unchanged
    assert make_answer(color="red", gender="male")["gender"] == "male"


def test_flat_row_has_gender_only_for_variant_e():
    import run_predictions as rp
    rec = {"color": "red", "color_2": None, "type": "coat", "confidence": None, "description": "", "method": "m",
           "mode": "crop", "prompt_variant": "E", "gender": "male"}
    row = rp.flat_row({"status": "ok", "record": rec, "video_id": "v", "snapshot_id": "s", "person_idx": 0}, "m", "E")
    assert row["gender"] == "male"
    row_a = rp.flat_row({"status": "ok", "record": {k: v for k, v in rec.items() if k != "gender"}, "video_id": "v",
                         "snapshot_id": "s", "person_idx": 0}, "m", "A")
    assert "gender" not in row_a


def test_gender_eval_waits_without_labels_and_scores_with(tmp_path):
    no = labels(tmp_path, {"Ann": [(0, "black", "jacket", "да", "")]})
    assert gender_eval.run(no) == gender_eval.WAIT
    paths = labels(tmp_path, {"Ann": [(0, "b", "j", "да", "male"), (1, "b", "j", "да", "female"), (2, "b", "j", "да", "unknown")],
                              "Bob": [(0, "b", "j", "да", "male"), (1, "b", "j", "да", "female"), (2, "b", "j", "да", "male")],
                              "Cy": [(0, "b", "j", "да", "male"), (1, "b", "j", "да", "male"), (2, "b", "j", "да", "female")]})
    pred = tmp_path / "pred_E.jsonl"
    rows = [{"video_id": VID, "snapshot_id": "sn_0000", "person_idx": i, "color": "black", "type": "jacket", "gender": g, "status": "ok"}
            for i, g in enumerate(["male", "female", "unknown"])]
    pred.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    md = gender_eval.run(paths, [str(pred)])
    assert "Согласие разметчиков по гендеру" in md and "воспринимаемый" in md.lower() and "accuracy" in md


# ------------------------------------------------------------- pseudo labels ---
def idx_item(vid, sid, i, kept=True):
    return {"crop_id": f"{sid}_p{i:02d}", "video_id": vid, "snapshot_id": sid, "person_idx": i, "box_h": 150.0, "kept": kept}


def flat(vid, sid, i, color, typ, status="ok", gender=None):
    r = {"video_id": vid, "snapshot_id": sid, "person_idx": i, "color": color, "type": typ, "status": status, "sec": 1.5,
         "method": "vlm:x", "prompt_variant": "A"}
    if gender:
        r["gender"] = gender
    return r


def test_check_detects_leak_split_overlap_and_dupes():
    train = [idx_item("2018-03-01.10-00-00.x", "sn_0000", 0), idx_item("2018-03-01.10-00-00.x", "sn_0000", 1)]
    assert pl.check(train, {"2018-03-15.15-00-00.x"})["errors"] == []
    leak = pl.check(train, {"2018-03-01.10-00-00.x"})
    assert any(e.startswith(pl.LEAK) for e in leak["errors"])
    same_day = pl.check(train, {"2018-03-01.12-00-00.y"})
    assert same_day["errors"] == [] and same_day["warnings"]
    dup = pl.check(train + [idx_item("2018-03-01.10-00-00.x", "sn_0000", 1)], set())
    assert any("дубли" in e for e in dup["errors"])
    bad = pl.check(train, {"t"}, {"train": {"a", "b"}, "test": {"b"}, "val": set()})
    assert any("пересека" in e for e in bad["errors"])


def test_merge_agreement_and_review_queue():
    v = "2018-03-01.10-00-00.x"
    items = [idx_item(v, "sn_0000", i) for i in range(5)] + [idx_item(v, "sn_0001", 0, kept=False)]
    a = {pl.crop_key(r): r for r in [flat(v, "sn_0000", 0, "red", "coat"), flat(v, "sn_0000", 1, "red", "coat"),
                                     flat(v, "sn_0000", 2, "unknown", "unknown"), flat(v, "sn_0000", 3, "red", "coat", "truncated")]}
    b = {pl.crop_key(r): r for r in [flat(v, "sn_0000", 0, "red", "coat"), flat(v, "sn_0000", 1, "red", "jacket"),
                                     flat(v, "sn_0000", 2, "unknown", "unknown"), flat(v, "sn_0000", 3, "red", "coat")]}
    res = pl.merge(a, b, items)
    assert [r["person_idx"] for r in res["agreed"]] == [0]  # 1: type differs, 2: both unknown, 3: not ok, 4: no answer
    assert res["agreed"][0]["color"] == "red" and res["agreed"][0]["type"] == "coat"
    assert [r["person_idx"] for r in res["review"]][0] == 1 or res["review"][0]["n_disagree"] >= res["review"][-1]["n_disagree"]
    assert {r["person_idx"] for r in res["review"]} == {1, 2, 3, 4}
    row1 = next(r for r in res["agreed"] + res["review"] if r["person_idx"] == 1)
    assert row1.get("color_agreed") == "red" or row1.get("color_a") == "red"  # color agreed even if the crop did not pass
    assert res["stats"]["n_crops"] == 5 and res["stats"]["n_agreed"] == 1  # the not-kept crop is not counted
    kept_unknown = pl.merge(a, b, items, keep_unknown=True)
    assert 2 in [r["person_idx"] for r in kept_unknown["agreed"]]


def test_merge_refuses_test_videos_and_writes_files_otherwise(tmp_path):
    v_train, v_test = "2018-03-01.10-00-00.x", VID
    gold = labels(tmp_path, {"Ann": [(0, "black", "jacket", "да", "")]})  # its video_id (VID) is the MEVA test
    idx = tmp_path / "idx.json"
    idx.write_text(json.dumps([idx_item(v_train, "sn_0000", 0), idx_item(v_test, "sn_0000", 0)]), encoding="utf-8")
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    for p in (pa, pb):
        p.write_text("\n".join(json.dumps(flat(v, "sn_0000", 0, "red", "coat")) for v in (v_train, v_test)), encoding="utf-8")
    base = ["merge", "--preds-a", str(pa), "--preds-b", str(pb), "--crops-index", str(idx), "--gold", gold[0], "--out-dir", str(tmp_path / "o")]
    assert pl.main(base) == 1 and not (tmp_path / "o").exists()  # leak -> nothing written
    assert pl.main(base + ["--dry-run"]) == 1  # a dry run does not bypass the check ...
    assert pl.main(base + ["--dry-run", "--allow-test-videos"]) == 0 and not (tmp_path / "o").exists()  # ... only the explicit flag does
    idx.write_text(json.dumps([idx_item(v_train, "sn_0000", 0)]), encoding="utf-8")
    assert pl.main(base) == 0
    out = tmp_path / "o"
    assert (out / "pseudo_labels.csv").exists() and (out / "review_queue.csv").exists() and (out / "pseudo_stats.md").exists()
    text = (out / "pseudo_labels.csv").read_text(encoding="utf-8")
    assert "description" not in text and "path" not in text  # attributes and ids only


# ------------------------------------------------------------------ cascade ---
CLS_HEAD = ["crop_id", "video_id", "dataset", "color_pred", "color_conf", "type_pred", "type_conf", "gender_pred", "gender_conf",
            "ms_per_crop", "flags_edge", "flags_overlap", "flags_small"]


def synthetic_case(tmp_path, n=120, seed=3):
    """gold consensus + VLM (88 % right) + classifier (70 % right, confidence tied to being right)."""
    rnd = random.Random(seed)
    cols, typs = ["black", "white", "red", "blue", "gray"], ["jacket", "coat", "sweater"]
    cons, cls_rows, vlm_rows = [], [], []
    for i in range(n):
        c, t = rnd.choice(cols), rnd.choice(typs)
        cons.append({"dataset": "meva", "video_id": VID, "snapshot_id": f"sn_{i // 10:04d}", "person_idx": i % 10, "box_h": 150.0,
                     "color_final": c, "type_final": t, "visible_final": "да"})
        ok = rnd.random() < 0.7
        conf = rnd.uniform(0.7, 1) if ok else rnd.uniform(0.2, 0.7)
        cls_rows.append([f"sn_{i // 10:04d}_p{i % 10:02d}", VID, "meva", c if ok else rnd.choice(cols), round(conf, 3),
                         t if ok else rnd.choice(typs), round(conf, 3), "unknown", 0.5, 4.0, 0, int(rnd.random() < .1), int(rnd.random() < .1)])
        vlm_rows.append({"video_id": VID, "snapshot_id": f"sn_{i // 10:04d}", "person_idx": i % 10,
                         "color": c if rnd.random() < .88 else rnd.choice(cols), "type": t if rnd.random() < .88 else rnd.choice(typs),
                         "sec": 1.8, "status": "ok"})
    gold = tmp_path / "people_consensus.csv"
    write_csv(gold, list(cons[0]), [list(r.values()) for r in cons])
    cls = tmp_path / "cls.csv"
    write_csv(cls, CLS_HEAD, cls_rows)
    vlm = tmp_path / "vlm.jsonl"
    vlm.write_text("\n".join(json.dumps(r) for r in vlm_rows), encoding="utf-8")
    return cls, vlm, gold


def test_cascade_curve_bounds_and_files(tmp_path):
    cls, vlm, gold = synthetic_case(tmp_path)
    out = tmp_path / "casc"
    rc = cascade.main(["--preds", str(cls), "--vlm-preds", str(vlm), "--gold", str(gold), "--out-dir", str(out), "--seeds", "20",
                       "--banner", "> **SYNTHETIC**"])
    assert rc == 0
    for name in ("cascade_curve.csv", "cascade_report.md", "cascade_curve.png"):
        assert (out / name).stat().st_size > 0
    rows = list(csv.DictReader(open(out / "cascade_curve.csv", encoding="utf-8")))
    by = {r["kind"]: [] for r in rows}
    for r in rows:
        by[r["kind"]].append(r)
    assert len(by["cascade"]) == 5 and float(by["all_cls"][0]["share_vlm"]) == 0 and float(by["all_vlm"][0]["share_vlm"]) == 1
    shares = [float(r["share_vlm"]) for r in by["cascade"]]
    assert shares == sorted(shares)  # a higher threshold sends more crops to the VLM
    assert float(by["all_vlm"][0]["color_acc"]) > float(by["all_cls"][0]["color_acc"])
    assert all(float(r["sec_low"]) <= float(r["sec_high"]) for r in rows)
    mid = by["cascade"][1]
    assert float(mid["color_acc"]) > float(mid["rand_color_acc"])  # confidence router beats random on this data
    assert "SYNTHETIC" in (out / "cascade_report.md").read_text(encoding="utf-8")


def test_cascade_dry_run_writes_nothing_and_input_errors_are_clear(tmp_path, capsys):
    cls, vlm, gold = synthetic_case(tmp_path)
    out = tmp_path / "casc"
    assert cascade.main(["--preds", str(cls), "--vlm-preds", str(vlm), "--gold", str(gold), "--out-dir", str(out), "--dry-run"]) == 0
    assert not out.exists()
    broken = tmp_path / "broken.csv"
    broken.write_text("crop_id,video_id,color_pred\nsn_0000_p00,v,red\n", encoding="utf-8")
    assert cascade.main(["--preds", str(broken), "--vlm-preds", str(vlm), "--gold", str(gold), "--out-dir", str(out)]) == 2
    assert "нет колонок" in capsys.readouterr().out
    text = cls.read_text(encoding="utf-8")
    dup = tmp_path / "dup.csv"
    dup.write_text(text + text.splitlines()[1] + "\n", encoding="utf-8")
    assert cascade.main(["--preds", str(dup), "--vlm-preds", str(vlm), "--gold", str(gold), "--out-dir", str(out)]) == 2
    assert "дважды" in capsys.readouterr().out


def test_cascade_rename_and_no_flags(tmp_path):
    cls, vlm, gold = synthetic_case(tmp_path)
    lines = cls.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("ms_per_crop", "ms").replace(",flags_edge,flags_overlap,flags_small", "")
    short = tmp_path / "short.csv"
    short.write_text("\n".join(",".join(l.split(",")[:10]) if i else l for i, l in enumerate(lines)), encoding="utf-8")
    rc = cascade.main(["--preds", str(short), "--vlm-preds", str(vlm), "--gold", str(gold), "--out-dir", str(tmp_path / "o"),
                       "--rename", "ms_per_crop=ms", "--no-flags", "--seeds", "5"])
    assert rc == 0


def test_router_flags_and_threshold():
    rows = [{"color_conf": .9, "type_conf": .9, "flags": {"edge": False, "overlap": False, "small": False}},
            {"color_conf": .9, "type_conf": .4, "flags": {"edge": False, "overlap": False, "small": False}},
            {"color_conf": .99, "type_conf": .99, "flags": {"edge": True, "overlap": False, "small": False}}]
    assert cascade.route(rows, 0.5, "min", ("edge", "overlap", "small")) == [False, True, True]
    assert cascade.route(rows, 0.5, "min", ()) == [False, True, False]
    assert cascade.route(rows, 0.5, "color", ()) == [False, False, False]
    assert cascade.route(rows, None, "min", ("edge",)) == [False, False, True]


# ------------------------------------------------------------ bench_clothing ---
def test_bench_clothing_dataset_and_domain_table(tmp_path):
    from eval import bench_clothing as bc
    cls, vlm, gold_cons = synthetic_case(tmp_path)
    raw = tmp_path / "gold_people_x.csv"
    rows = list(csv.DictReader(open(gold_cons, encoding="utf-8")))
    write_csv(raw, ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler"],
              [[r["video_id"], r["snapshot_id"], r["person_idx"], r["color_final"], "", r["type_final"], "да", 150.0, "Ann"] for r in rows])
    out = tmp_path / "res"
    import sys
    sys.argv = ["bench", "--gold", str(raw), "--predictions", str(cls), "--method-name", "cls:syn", "--dataset", "meva",
                "--out-dir", str(out)]
    bc.main()
    summ = list(csv.DictReader(open(out / "clothing_summary.csv", encoding="utf-8")))
    assert summ[0]["dataset"] == "meva" and float(summ[0]["color_acc_lo"]) < float(summ[0]["color_acc"]) < float(summ[0]["color_acc_hi"])
    runs = [json.loads(l) for l in open(out / "runs.jsonl", encoding="utf-8")] if (out / "runs.jsonl").exists() else []
    assert not runs  # ready predictions: runs.jsonl comes from whoever made them
    k = dict(summ[0], dataset="kbtu", run_id="clo_99999999_999999_zzzz", color_acc="0.5", color_acc_lo="0.4", color_acc_hi="0.6")
    write_csv(out / "s2.csv", list(k), [list(r.values()) for r in summ] + [list(k.values())])
    md = bc.domain_table(out / "s2.csv")
    assert "MEVA" in md and "КБТУ" in md and "ждём прогон" not in md.split("accuracy цвета")[1].split("\n")[0]


def test_load_gold_people_accepts_mask_and_keeps_old_signature(tmp_path):
    paths = labels(tmp_path, {"Ann": [(0, "black", "jacket", "да", "male")], "Bob": [(0, "black", "coat", "да", "male")],
                              "Cy": [(0, "gray", "jacket", "да", "female")]})
    gold, info = bench_common.load_gold_people(str(tmp_path / "gold_people_*.csv"))
    assert gold[(VID, "sn_0000", 0)]["color"] == "black" and gold[(VID, "sn_0000", 0)]["gender"] == "male" and info["n_labelers"] == 3
    one, _ = bench_common.load_gold_people(paths[0])
    assert one[(VID, "sn_0000", 0)]["type"] == "jacket"


# ---------- проверка гендера с подсказкой VLM (eval/gender_review.py) ----------
def _gr_fixture(tmp_path):
    import csv as _csv
    gold = tmp_path / "gold_real" / "gold_people_ann.csv"
    gold.parent.mkdir()
    keys = [("v1", "sn_0000", 0), ("v1", "sn_0000", 1), ("v2", "sn_0000", 0)]
    with open(gold, "w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["video_id", "snapshot_id", "person_idx", "color", "type", "labeler"])
        for k in keys:
            w.writerow([*k, "black", "jacket", "Ann"])
    vlm = {keys[0]: ("sn_0000_p00", "male"), keys[1]: ("sn_0000_p01", "female"), keys[2]: ("sn_0000_p00", "unknown")}
    return gold, vlm, keys


def test_gender_review_roundtrip_and_originals_untouched(tmp_path):
    import csv as _csv
    from eval import gender_review as gr
    gold, vlm, keys = _gr_fixture(tmp_path)
    before = gold.read_bytes()
    rows = gr.build_review_rows(gold, vlm, blind=False)
    assert [r["gender"] for r in rows] == ["male", "female", "unknown"] and all(r["hint"] == "vlm" for r in rows)
    assert all(r["gender"] == "" and r["hint"] == "blind" for r in gr.build_review_rows(gold, vlm, blind=True))
    rows[1]["gender"] = "male"  # человек исправил
    for r in rows:
        r["checked"] = 1
    rev = tmp_path / "rev.csv"
    gr.write_review_csv(rev, rows)
    out = tmp_path / "gold_real_gender"
    res = gr.merge(rev, gold, out)
    assert gold.read_bytes() == before and res["changed"] == 1 and res["backup"] is None
    got = list(_csv.DictReader(open(out / gold.name, encoding="utf-8")))
    assert [g["gender"] for g in got] == ["male", "male", "unknown"] and got[0]["type"] == "jacket" and got[0]["gender_hint"] == "vlm"
    res2 = gr.merge(rev, gold, out)  # повторная запись: резерв старой копии
    assert res2["backup"] is not None and res2["backup"].exists()
    # копия читается consensus и считается как отдельный разметчик по имени файла/колонке labeler
    from eval.consensus import load_rows
    assert sum(1 for r in load_rows([str(out / gold.name)]) if r["gender"]) == 3


def test_gender_review_merge_guards(tmp_path):
    import pytest
    from eval import gender_review as gr
    gold, vlm, keys = _gr_fixture(tmp_path)
    rows = gr.build_review_rows(gold, vlm, blind=False)
    rev = tmp_path / "rev.csv"
    gr.write_review_csv(rev, rows)
    with pytest.raises(gr.InputError):  # нельзя писать рядом с исходной разметкой
        gr.merge(rev, gold, gold.parent)
    rows[0]["gender"] = "woman"
    gr.write_review_csv(rev, rows)
    with pytest.raises(gr.InputError):  # недопустимое значение
        gr.merge(rev, gold, tmp_path / "o1")
    rows[0]["gender"] = ""
    gr.write_review_csv(rev, rows)
    with pytest.raises(gr.InputError):  # пустое значение без --allow-partial
        gr.merge(rev, gold, tmp_path / "o2")
    assert gr.merge(rev, gold, tmp_path / "o3", allow_partial=True)["empty"] == 1
    with pytest.raises(gr.InputError):  # --require-checked: никто ничего не просмотрел
        rows[0]["gender"] = "male"
        gr.write_review_csv(rev, rows)
        gr.merge(rev, gold, tmp_path / "o4", require_checked=True)


def test_gender_review_page_paths_relative_and_out_dir_guard(tmp_path):
    import json as _json
    import re
    import pytest
    from pathlib import Path
    from eval import gender_review as gr
    gold, vlm, keys = _gr_fixture(tmp_path)
    img = tmp_path / "crops" / "a.jpg"
    img.parent.mkdir()
    img.write_bytes(b"x")
    rows = gr.build_review_rows(gold, vlm, blind=False)
    page = tmp_path / "out" / "p.html"
    gr.write_html(page, rows, {gr.key_of(r): img for r in rows}, blind=False)
    data = _json.loads(re.search(r"const D=(\[.*?\]);\n", page.read_text(encoding="utf-8"), re.S).group(1))
    assert data[0]["src"] == "../crops/a.jpg"  # относительный путь, не абсолютный путь этого компьютера
    with pytest.raises(gr.InputError):  # внутри репо, но не в data/: страница рядом с кропами людей не должна попасть в git
        gr.check_out_dir(gr.ROOT / "eval" / "results" / "x", allow_unignored=False)
    gr.check_out_dir(gr.ROOT / "data" / "gender_review", allow_unignored=False)


def test_gender_eval_anchor_note_when_hint_column(tmp_path):
    from eval import gender_eval as ge
    from eval import gender_review as gr
    gold, vlm, keys = _gr_fixture(tmp_path)
    rows = gr.build_review_rows(gold, vlm, blind=False)
    for r in rows:
        r["checked"] = 1
    rev = tmp_path / "rev.csv"
    gr.write_review_csv(rev, rows)
    gr.merge(rev, gold, tmp_path / "g")
    assert ge.hint_modes([str(tmp_path / "g" / gold.name)]) == {"vlm": 1}
    assert "якор" in ge.run([str(tmp_path / "g" / gold.name)]).lower()


# ---------- формат Арай: флаги flag_* и индекс кропов ----------
def _cls_csv(path, cols, rows):
    import csv as _csv
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def test_cascade_flag_alias_and_flags_from_index(tmp_path):
    import json as _json
    import pytest
    from eval import cascade as cs
    base = ["crop_id", "video_id", "color_pred", "color_conf", "type_pred", "type_conf", "ms_per_crop"]
    rows = [["sn_0000_p00", "v1", "black", 0.9, "jacket", 0.8, 5], ["sn_0000_p01", "v1", "red", 0.5, "coat", 0.4, 5]]
    # 1) флаги в CSV под именами flag_* (как в индексе Арай)
    p1 = tmp_path / "a.csv"
    _cls_csv(p1, base + ["flag_edge", "flag_overlap", "flag_small"], [r + [0, 1, 0] for r in rows])
    got = cs.load_classifier(p1)
    assert got[("v1", "sn_0000", 0)]["flags"] == {"edge": False, "overlap": True, "small": False}
    # 2) флагов в CSV нет: без индекса понятная ошибка, с индексом флаги берутся из него
    p2 = tmp_path / "b.csv"
    _cls_csv(p2, base, rows)
    with pytest.raises(cs.InputError):
        cs.load_classifier(p2)
    idx = tmp_path / "idx.json"
    idx.write_text(_json.dumps([{"video_id": "v1", "snapshot_id": "sn_0000", "person_idx": 0, "flag_edge": True, "flag_overlap": False, "flag_small": False},
                                {"video_id": "v1", "snapshot_id": "sn_0000", "person_idx": 1, "flag_edge": False, "flag_overlap": False, "flag_small": True}]))
    got = cs.load_classifier(p2, flags_index=cs.load_index_flags(str(idx)))
    assert got[("v1", "sn_0000", 0)]["flags"]["edge"] is True and got[("v1", "sn_0000", 1)]["flags"]["small"] is True
    # 3) индекс не от тех кропов: ошибка, а не молчаливые False
    idx2 = tmp_path / "idx2.json"
    idx2.write_text(_json.dumps([{"video_id": "other", "snapshot_id": "sn_0000", "person_idx": 0, "flag_edge": True}]))
    with pytest.raises(cs.InputError):
        cs.load_classifier(p2, flags_index=cs.load_index_flags(str(idx2)))


def test_pseudo_labels_copy_arai_flags_and_split():
    from vlm import pseudo_labels as pl
    items = [{"crop_id": "sn_0000_p00", "video_id": "v1", "snapshot_id": "sn_0000", "person_idx": 0, "kept": True, "box_h": 100.0,
              "flag_edge": True, "flag_overlap": False, "flag_small": False, "hard": True, "split": "train", "dataset": "meva"}]
    a = {("v1", "sn_0000", 0): {"color": "black", "type": "jacket", "status": "ok", "method": "m1"}}
    b = {("v1", "sn_0000", 0): {"color": "black", "type": "jacket", "status": "ok", "method": "m2"}}
    res = pl.merge(a, b, items)
    row = res["agreed"][0]
    assert row["flag_edge"] is True and row["hard"] is True and row["split"] == "train" and row["dataset"] == "meva"


# ---------- vlm/run_predictions.py: индекс train_v2 (много видео, относительный full_path) ----------
def _load_rp(name, path):
    import importlib.util
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vlm"))
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_run_predictions_many_video_index_any_cwd(tmp_path, monkeypatch):
    import json as _json
    from pathlib import Path
    rp = _load_rp("rp_new", Path(__file__).resolve().parent.parent / "vlm" / "run_predictions.py")
    repo = tmp_path / "repo"
    entries = []
    for v in ("vidA", "vidB"):  # crop_id повторяются между видео
        d = repo / "data" / "train_v2" / v / "crops" / "full"
        d.mkdir(parents=True)
        (d / "sn_0000_p00.jpg").write_bytes(v.encode())
        entries.append({"video_id": v, "snapshot_id": "sn_0000", "person_idx": 0, "crop_id": "sn_0000_p00", "kept": True, "box_h": 100.0,
                        "box": [0, 0, 10, 100], "full_path": f"data/train_v2/{v}/crops/full/sn_0000_p00.jpg"})
    idx = repo / "data" / "train_v2" / "train_crops_index.json"
    idx.write_text(_json.dumps(entries))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # не корень репо
    got = rp.load_crops_index([str(idx)], None)
    assert len(got) == 2  # ключ включает video_id: повторяющийся crop_id не затирается
    files = {c["video_id"]: rp.find_crop(c) for c in got}
    assert files["vidA"].read_bytes() == b"vidA" and files["vidB"].read_bytes() == b"vidB"


def test_run_predictions_stage3_indexes_unchanged():
    """Старый и новый find_crop дают те же файлы на индексах этапа 3 (arai_data/video*): без регресса."""
    import glob
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    files = sorted(glob.glob(str(root / "arai_data" / "video*" / "video*_crops_index.json")))
    if not files:
        return  # кропов нет на этом компьютере: нечего сравнивать
    old_src = subprocess.run(["git", "show", "HEAD:vlm/run_predictions.py"], cwd=root, capture_output=True, text=True).stdout
    if "cands += [anc / fp" in old_src or not old_src:
        return  # HEAD уже содержит правку: сравнивать не с чем
    old_p = root / "eval" / "_old_run_predictions_tmp.py"
    old_p.write_text(old_src, encoding="utf-8")
    try:
        old = _load_rp("rp_old", old_p)
        new = _load_rp("rp_new2", root / "vlm" / "run_predictions.py")
        for f in files:
            for a, b in zip(old.load_crops_index([f], None), new.load_crops_index([f], None)):
                pa, pb = old.find_crop(a), new.find_crop(b)
                assert (str(pa) == str(pb)) or pa is None, f"{f}: {a['crop_id']} {pa} != {pb}"
    finally:
        old_p.unlink()


def test_run_predictions_flat_row_has_video_id_and_crop_id():
    from pathlib import Path
    rp = _load_rp("rp_new3", Path(__file__).resolve().parent.parent / "vlm" / "run_predictions.py")
    r = {"video_id": "v", "snapshot_id": "sn_0001", "person_idx": 2, "crop_id": "sn_0001_p02", "box": [0, 0, 1, 1], "box_h": 5,
         "record": {"color": "black", "type": "jacket", "method": "m", "mode": "crop", "prompt_variant": "A"}, "seconds": 1.0, "status": "ok"}
    row = rp.flat_row(r, "m", "A")
    assert row["video_id"] == "v" and row["crop_id"] == "sn_0001_p02" and row["person_idx"] == 2


# ---------- vlm/pseudo_labels.py fields: согласие по каждому полю ----------
def _flat(method, **kw):
    return {"status": "ok", "method": method, **kw}


def test_pseudo_fields_agreement_and_review_queue():
    from vlm import pseudo_labels as pl
    k1, k2, k3 = ("v1", "sn_0000", 0), ("v1", "sn_0000", 1), ("v2", "sn_0000", 0)  # sn_0000 повторяется между видео
    items = [{"crop_id": "sn_0000_p00", "video_id": "v1", "snapshot_id": "sn_0000", "person_idx": 0, "kept": True, "box_h": 100, "hard": True,
              "split": "train", "flag_edge": True},
             {"crop_id": "sn_0000_p01", "video_id": "v1", "snapshot_id": "sn_0000", "person_idx": 1, "kept": True, "box_h": 100, "split": "train"},
             {"crop_id": "sn_0000_p00", "video_id": "v2", "snapshot_id": "sn_0000", "person_idx": 0, "kept": True, "box_h": 100, "split": "val"},
             {"crop_id": "sn_0000_p09", "video_id": "v2", "snapshot_id": "sn_0000", "person_idx": 9, "kept": False}]
    a = {k1: _flat("A", color="black", type="jacket", gender="male"), k2: _flat("A", color="red", type="coat", gender="unknown"),
         k3: _flat("A", color="unknown", type="jacket", gender="female")}
    b = {k1: _flat("B", color="black", type="coat", gender="male"), k2: _flat("B", color="red", type="coat", gender="unknown"),
         k3: _flat("B", color="unknown", type="jacket", gender="male")}
    res = pl.merge_fields(items, a, b, a, b)
    r = {(x["video_id"], x["person_idx"]): x for x in res["rows"]}
    assert len(res["rows"]) == 3  # kept=false не берётся
    assert r[("v1", 0)]["color"] == "black" and r[("v1", 0)]["type"] == "" and r[("v1", 0)]["gender"] == "male" and r[("v1", 0)]["hard"] == 1
    assert r[("v1", 0)]["flag_edge"] == 1 and r[("v1", 0)]["split"] == "train"
    assert r[("v1", 1)]["gender"] == "unknown" and r[("v1", 1)]["gender_agreed"] == 1  # unknown по гендеру — класс
    assert r[("v2", 0)]["color_agreed"] == 0 and r[("v2", 0)]["type"] == "jacket" and r[("v2", 0)]["gender_agreed"] == 0
    assert [(q["video_id"], q["person_idx"]) for q in res["review"]][0] == ("v2", 0)  # больше всего расхождений: первым
    assert len(res["review"]) == 2 and r[("v1", 1)]["all_agreed"] == 1


def test_pseudo_fields_test_quality_counts_only_agreed():
    from vlm import pseudo_labels as pl
    k1, k2, k3 = ("v", "sn_0", 0), ("v", "sn_0", 1), ("v", "sn_0", 2)
    gold = {k: {"color_final": c, "type_final": t, "gender_final": g} for k, (c, t, g) in
            {k1: ("black", "jacket", "male"), k2: ("red", "coat", "female"), k3: ("blue", "shirt", "male")}.items()}
    a = {k1: _flat("A", color="black", type="jacket", gender="male"), k2: _flat("A", color="red", type="jacket", gender="male"),
         k3: _flat("A", color="blue", type="shirt", gender="male")}
    b = {k1: _flat("B", color="black", type="jacket", gender="male"), k2: _flat("B", color="red", type="jacket", gender="female"),
         k3: _flat("B", color="gray", type="shirt", gender="male")}
    q = {x["field"]: x for x in pl.test_quality(gold, a, b, a, b)}
    assert (q["color"]["n_agreed"], q["color"]["k_correct"]) == (2, 2)
    assert (q["type"]["n_agreed"], q["type"]["k_correct"]) == (3, 2)  # согласны на jacket у k2, но эталон coat
    assert (q["gender"]["n_agreed"], q["gender"]["k_correct"]) == (2, 2)


# ---- eval/pseudo_review.py ----
def _pr_rows():
    import random
    rnd = random.Random(3)
    cols, types, gens = ["red", "blue", "gray", "black"], ["jacket", "coat", "vest", "hoodie"], ["male", "female", "unknown"]
    rows = []
    for i in range(60):
        rows.append({"video_id": f"v{i % 6}", "crop_id": f"c{i}", "snapshot_id": f"s{i}", "person_idx": str(i % 3),
                     "split": "train" if i % 3 else "val", "hard": str(int(i % 7 == 0)), "flag_edge": "0", "flag_overlap": "0", "flag_small": "0",
                     "full_path": f"data/x/c{i}.jpg", "pseudo_color": rnd.choice(cols), "pseudo_type": rnd.choice(types) if i % 5 else "",
                     "pseudo_gender": rnd.choice(gens), "assigned": ""})
    return rows


def test_pseudo_review_sample_and_assign():
    from eval import pseudo_review as pr
    rows = _pr_rows()
    idx, _ = pr.pick_stratified(rows, 30, seed=0, key_min=2, class_min=1, split_min=5, hard_min=2)
    assert len(idx) == 30 and len(set(idx)) == 30
    assert idx == pr.pick_stratified(rows, 30, seed=0, key_min=2, class_min=1, split_min=5, hard_min=2)[0]
    sel = pr.assign([rows[i] for i in idx], list(pr.LABELERS), 6, 0)
    assert sum(r["assigned"] == "all" for r in sel) == 6
    assert {r["assigned"] for r in sel} == {"all", "saniya", "aigerim", "aray"}
    assert any(r["split"] == "val" for r in sel) and any(r["hard"] == "1" for r in sel)


def test_pseudo_review_correctness_and_agreement():
    from eval import pseudo_review as pr
    assert pr.is_correct("type", "vest", "other", "") and pr.is_correct("type", "vest", "other", "vest")
    assert not pr.is_correct("type", "vest", "jacket") and not pr.is_correct("type", "vest", "other", "dress")
    assert pr.is_correct("color", "red", "red") and not pr.is_correct("color", "red", "pink")
    a = ["x", "x", "y", "y"]
    assert pr.kappa(a, a) == 1.0 and pr.kappa(a, ["y", "y", "x", "x"]) == -1.0
    lo, hi = pr.wilson(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0


def test_pseudo_review_prepare_evaluate(tmp_path, monkeypatch):
    from eval import pseudo_review as pr
    rows = pr.assign(_pr_rows()[:24], list(pr.LABELERS), 6, 0)
    for r in rows:
        r["pseudo_type"] = r["pseudo_type"] or "jacket"
    crop_dir = tmp_path / "data" / "x"
    crop_dir.mkdir(parents=True)
    for r in rows:
        (crop_dir / (r["crop_id"] + ".jpg")).write_bytes(b"x")
    monkeypatch.setattr(pr, "ROOT", tmp_path)
    sample = tmp_path / "sample.csv"
    pr.write_csv(sample, rows, pr.SAMPLE_COLS)
    out = tmp_path / "data" / "pages"
    made = pr.prepare(sample, out, only=["saniya"])
    assert len(made) == 1 and made[0][1] == 6 + 6 and made[0][2] == 6
    html = (out / "pseudo_review_saniya.html").read_text(encoding="utf-8")
    assert "file://" not in html and "../x/" in html
    try:
        pr.prepare(sample, tmp_path / "pages_in_repo", only=["saniya"])
        assert False
    except pr.InputError:
        pass
    # синтетические «ответы»: все три принимают псевдо-метки, у aray один цвет исправлен
    revs = []
    for lab in pr.LABELERS:
        rr = pr.review_rows_for(rows, lab, False, 0)
        for r in rr:
            r["checked"] = 1
            if lab == "aray" and r is rr[0]:
                r["color"] = "pink" if r["color"] != "pink" else "red"
        pr.write_csv(tmp_path / f"pseudo_review_{lab}.csv", rr, pr.REVIEW_COLS)
    md, res = pr.evaluate(sample, [str(tmp_path / "pseudo_review_*.csv")], thr=0.5, min_n=2)
    assert "Согласие разметчиков" in md and res["agreement"]["n_common"] == 6
    ok = sum(r["ok"] for r in res["tabs"]["gender"])
    assert ok == len(res["tabs"]["gender"]) > 0
    # чужое значение вне словаря отвергается
    bad = pr.read_csv(tmp_path / "pseudo_review_saniya.csv")
    bad[0]["color"] = "turquoise"
    pr.write_csv(tmp_path / "bad.csv", bad, pr.REVIEW_COLS)
    try:
        pr.evaluate(sample, [str(tmp_path / "bad.csv")])
        assert False
    except pr.InputError:
        pass


# ---- vlm/export_pseudo_for_ml.py ----
def _exp_setup(tmp_path):
    import json
    v_tr, v_va, v_te = (f"2018-03-0{d}.10-00-00.10-05-00.school.G421.r13" for d in (5, 6, 7))
    cols = ["video_id", "crop_id", "snapshot_id", "person_idx", "split", "dataset", "color", "type", "gender",
            "color_agreed", "type_agreed", "gender_agreed"]
    rows = [
        [v_tr, "sn_0001_p00", "sn_0001", 0, "train", "meva", "red", "vest", "male", 1, 1, 1],
        [v_tr, "sn_0001_p01", "sn_0001", 1, "train", "meva", "", "jacket", "unknown", 0, 1, 1],
        [v_va, "sn_0002_p00", "sn_0002", 0, "val", "meva", "blue", "", "", 1, 0, 0],
        [v_va, "sn_0002_p01", "sn_0002", 1, "val", "meva", "", "", "", 0, 0, 0],
    ]
    inp = tmp_path / "in.csv"
    with open(inp, "w", newline="", encoding="utf-8") as f:
        import csv as _c
        w = _c.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    idx = [{"video_id": r[0], "crop_id": r[1], "snapshot_id": r[2], "person_idx": r[3], "kept": True, "full_path": f"x/{r[1]}.jpg"} for r in rows]
    (tmp_path / "idx.json").write_text(json.dumps(idx), encoding="utf-8")
    (tmp_path / "split.json").write_text(json.dumps({"train": [v_tr], "val": [v_va], "test": [v_te]}), encoding="utf-8")
    tidx = [{"video_id": v_te, "crop_id": "t0", "snapshot_id": "sn_0000", "person_idx": 0, "kept": True, "full_path": "t0.jpg"}]
    (tmp_path / "test.json").write_text(json.dumps(tidx), encoding="utf-8")
    return inp, v_tr, v_va, v_te


def _exp_args(tmp_path, inp, out, *extra):
    return ["--in", str(inp), "--out", str(out), "--index", str(tmp_path / "idx.json"), "--split", str(tmp_path / "split.json"),
            "--test-index", str(tmp_path / "test.json"), *extra]


def test_export_pseudo_agreed_and_loader(tmp_path):
    from ml.data import load_pseudo
    from vlm import export_pseudo_for_ml as ex
    inp, v_tr, v_va, _ = _exp_setup(tmp_path)
    out = tmp_path / "pl.csv"
    assert ex.main(_exp_args(tmp_path, inp, out)) == 0
    ps = load_pseudo(out)
    assert ps == {(v_tr, "sn_0001", 0): {"color": "red", "type": "vest", "gender": "male"},
                  (v_tr, "sn_0001", 1): {"type": "jacket", "gender": "unknown"}, (v_va, "sn_0002", 0): {"color": "blue"}}
    rows = ex.read_csv(out)
    assert rows[1]["color"] == "" and rows[1]["color_agree"] == "0" and rows[1]["type_agree"] == "1"
    # all_agreed: только кроп, где согласны все три поля
    out2 = tmp_path / "pl2.csv"
    assert ex.main(_exp_args(tmp_path, inp, out2, "--mode", "all_agreed")) == 0
    assert len(load_pseudo(out2)) == 1
    # --drop убирает класс, но не кроп целиком
    out3 = tmp_path / "pl3.csv"
    assert ex.main(_exp_args(tmp_path, inp, out3, "--drop", "type:vest")) == 0
    assert "type" not in load_pseudo(out3)[(v_tr, "sn_0001", 0)]


def test_export_pseudo_leak_and_kbtu_stop(tmp_path):
    from vlm import export_pseudo_for_ml as ex
    inp, v_tr, v_va, v_te = _exp_setup(tmp_path)
    text = inp.read_text(encoding="utf-8")
    bad = tmp_path / "bad.csv"
    bad.write_text(text.replace(v_va, v_te), encoding="utf-8")  # тестовое видео в метках
    out = tmp_path / "o1.csv"
    assert ex.main(_exp_args(tmp_path, bad, out)) == 1 and not out.exists()
    kb = tmp_path / "kb.csv"
    kb.write_text(text.replace(",meva,", ",kbtu,"), encoding="utf-8")
    out = tmp_path / "o2.csv"
    assert ex.main(_exp_args(tmp_path, kb, out)) == 1 and not out.exists()
    # метка без кропа в индексе
    import json
    (tmp_path / "idx.json").write_text(json.dumps([]), encoding="utf-8")
    out = tmp_path / "o3.csv"
    assert ex.main(_exp_args(tmp_path, inp, out)) == 1 and not out.exists()


def test_export_pseudo_reviewed_modes(tmp_path):
    from ml.data import load_pseudo
    from vlm import export_pseudo_for_ml as ex
    inp, v_tr, v_va, _ = _exp_setup(tmp_path)
    rev = tmp_path / "pseudo_review_x.csv"
    cols = ["video_id", "snapshot_id", "person_idx", "color", "type", "type_note", "gender", "checked"]
    with open(rev, "w", newline="", encoding="utf-8") as f:
        import csv as _c
        w = _c.writer(f)
        w.writerow(cols)
        w.writerow([v_tr, "sn_0001", 0, "pink", "other", "dress", "female", 1])  # человек исправил
        w.writerow([v_va, "sn_0002", 1, "gray", "coat", "", "male", 1])           # модели расходились, человек добавил
        w.writerow([v_va, "sn_0002", 0, "blue", "coat", "", "male", 0])           # не закончено: игнорируется
    out = tmp_path / "r.csv"
    assert ex.main(_exp_args(tmp_path, inp, out, "--mode", "reviewed", "--reviewed", str(rev))) == 0
    ps = load_pseudo(out)
    assert ps == {(v_tr, "sn_0001", 0): {"color": "pink", "type": "dress", "gender": "female"},
                  (v_va, "sn_0002", 1): {"color": "gray", "type": "coat", "gender": "male"}}
    out2 = tmp_path / "r2.csv"
    assert ex.main(_exp_args(tmp_path, inp, out2, "--mode", "agreed+reviewed", "--reviewed", str(rev))) == 0
    ps2 = load_pseudo(out2)
    assert ps2[(v_tr, "sn_0001", 0)]["color"] == "pink" and ps2[(v_tr, "sn_0001", 1)] == {"type": "jacket", "gender": "unknown"}
    assert ps2[(v_va, "sn_0002", 0)] == {"color": "blue"}  # незаконченная проверка не перекрывает
    assert ex.main(_exp_args(tmp_path, inp, tmp_path / "r3.csv", "--mode", "reviewed", "--reviewed", str(tmp_path / "нет.csv"))) == 2
