"""Тесты локального прогона классификатора: eval/compare_cls_preds.py и офлайн-запасной конфиг SigLIP в ml/nets.py.
Только фиктивные данные, реальные кропы КБТУ не нужны.

    python -m pytest eval/test_cls_predict_local.py -q
"""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import compare_cls_preds as cc  # noqa: E402

COLS = ["crop_id", "video_id", "snapshot_id", "person_idx", "dataset", "color_pred", "color_conf", "type_pred", "type_conf",
        "gender_pred", "gender_conf", "ms_per_crop", "flags_edge", "flags_overlap", "flags_small"]


def _csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for i, (c, t, g, cc_, tc, gc) in enumerate(rows):
            w.writerow({"crop_id": f"c{i}", "video_id": "V", "snapshot_id": f"sn_{i}", "person_idx": 0, "dataset": "meva",
                        "color_pred": c, "color_conf": cc_, "type_pred": t, "type_conf": tc, "gender_pred": g, "gender_conf": gc})


def test_compare_same_and_small_diff(tmp_path):
    _csv(tmp_path / "a.csv", [("red", "shirt", "male", 0.9, 0.5, 1.0), ("blue", "jacket", "female", 0.6, 0.4, 0.8)])
    _csv(tmp_path / "b.csv", [("red", "shirt", "male", 0.905, 0.5, 1.0), ("blue", "jacket", "female", 0.6, 0.41, 0.8)])
    res = cc.compare(cc.load(tmp_path / "a.csv"), cc.load(tmp_path / "b.csv"))
    assert res["common"] == 2 and res["heads"]["color"]["same"] == 2
    assert res["heads"]["color"]["max_diff"] == pytest.approx(0.005) and res["heads"]["type"]["max_diff"] == pytest.approx(0.01)
    assert cc.main(["--a", str(tmp_path / "a.csv"), "--b", str(tmp_path / "b.csv")]) == 0
    assert cc.main(["--a", str(tmp_path / "a.csv"), "--b", str(tmp_path / "b.csv"), "--max-conf-diff", "0.001"]) == 3


def test_compare_label_mismatch_and_missing_keys(tmp_path):
    _csv(tmp_path / "a.csv", [("red", "shirt", "male", 0.9, 0.5, 1.0), ("blue", "jacket", "female", 0.6, 0.4, 0.8)])
    _csv(tmp_path / "b.csv", [("red", "shirt", "male", 0.9, 0.5, 1.0), ("green", "jacket", "female", 0.6, 0.4, 0.8)])
    res = cc.compare(cc.load(tmp_path / "a.csv"), cc.load(tmp_path / "b.csv"))
    assert res["heads"]["color"]["same"] == 1 and len(res["heads"]["color"]["mismatch"]) == 1
    assert cc.main(["--a", str(tmp_path / "a.csv"), "--b", str(tmp_path / "b.csv")]) == 2
    _csv(tmp_path / "c.csv", [("red", "shirt", "male", 0.9, 0.5, 1.0)])
    r2 = cc.compare(cc.load(tmp_path / "a.csv"), cc.load(tmp_path / "c.csv"))
    assert r2["common"] == 1 and r2["only_a"] == 1 and r2["only_b"] == 0


def test_siglip_offline_config_fallback(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import SiglipVisionConfig
    from ml import nets

    def boom(*a, **k):
        raise OSError("нет сети")
    monkeypatch.setattr(SiglipVisionConfig, "from_pretrained", classmethod(lambda cls, *a, **k: boom()))
    monkeypatch.delenv("SIGLIP_OFFLINE_CONFIG", raising=False)
    with pytest.raises(OSError):                                         # без флага поведение прежнее: ошибка, подмены нет
        nets.Backbone("siglip", pretrained="config")
    monkeypatch.setenv("SIGLIP_OFFLINE_CONFIG", "1")
    bb = nets.Backbone("siglip", pretrained="config")                  # с флагом: берётся конфиг по умолчанию (как у siglip-base-patch16-224)
    assert bb.dim == 768 and bb.m.config.num_hidden_layers == 12 and bb.m.config.patch_size == 16
