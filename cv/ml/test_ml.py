"""Смоук-тесты этапа 4 (запуск из корня репозитория, ~1-2 минуты на CPU, без интернета и без настоящих кропов):
    python -m pytest ml/test_ml.py -q          (или: python ml/test_ml.py)
Часть без torch проверяет эталон, псевдо-метки, веса классов, метрики. Часть с torch (пропускается, если torch не
установлен) создаёт крошечные цветные "кропы", обучает tiny-сеть и крошечный SigLIP без весов и проверяет весь путь:
утечка -> обучение -> сохранение -> predict -> jsonl. Точность на таких данных ничего не говорит о качестве на MEVA:
тест проверяет, что КОД работает, а не что модель хорошая.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.data import VOCAB, build_samples, class_weights, gold_to_labels, key_of, load_pseudo  # noqa: E402
from ml.metrics import evaluate_head, fit_temperature, softmax, wilson  # noqa: E402

COL_BGR = {"red": (30, 30, 200), "blue": (200, 60, 30), "green": (40, 180, 40)}
TYPES = ["jacket", "shirt"]


def make_fixture(tmp: Path, n_per_clip=24):
    """3 train-даты, 1 val-дата, 2 test-видео. Цвет = класс картинки; тип = случайный, но согласованный."""
    rng = np.random.default_rng(0)
    clips = {"train": ["2018-03-01.10-00-00.10-05-00.s.G421.r13", "2018-03-02.10-00-00.10-05-00.s.G421.r13",
                       "2018-03-03.10-00-00.10-05-00.s.G421.r13"],
             "val": ["2018-03-04.10-00-00.10-05-00.s.G421.r13"],
             "test": ["2018-03-15.15-00-00.15-05-00.s.G421.r13", "2018-03-09.17-35-00.17-40-00.s.G421.r13"]}
    items, pseudo, gold = {}, [], []
    for split, vids in clips.items():
        for v in vids:
            lst = []
            for i in range(n_per_clip):
                color = list(COL_BGR)[i % 3]
                typ = TYPES[(i // 3) % 2]
                img = np.full((96, 48, 3), COL_BGR[color], np.uint8)
                img = np.clip(img + rng.integers(-15, 15, img.shape), 0, 255).astype(np.uint8)
                if typ == "shirt":
                    img[:, :6] = 255
                d = tmp / v
                d.mkdir(parents=True, exist_ok=True)
                p = str(d / f"c{i}.png")
                cv2.imwrite(p, img)
                c = {"crop_id": f"sn_{i // 6:04d}_p{i % 6:02d}", "video_id": v, "snapshot_id": f"sn_{i // 6:04d}",
                     "person_idx": i % 6, "t": float(i), "box": [0, 0, 48, 96], "box_h": 96, "h_bucket": "<150",
                     "kept": True, "reason": None, "path": p, "full_path": p, "hard": bool(i % 5 == 0)}
                lst.append(c)
                if split in ("train", "val"):
                    pseudo.append({"video_id": v, "snapshot_id": c["snapshot_id"], "person_idx": i % 6, "color": color,
                                   "type": typ, "gender": "", "color_agree": 1, "type_agree": int(i % 7 != 0)})
                else:
                    for lab in ("saniya", "aigerim", "aray"):
                        gold.append({"video_id": v, "snapshot_id": c["snapshot_id"], "person_idx": i % 6, "labeler": lab,
                                     "color": color, "type": typ, "visible": "да", "box_h": 96})
            items[v] = lst
    idx_train = tmp / "train_crops_index.json"
    idx_train.write_text(json.dumps([c for v in clips["train"] + clips["val"] for c in items[v]]), encoding="utf-8")
    for k, v in enumerate(clips["test"]):
        (tmp / f"test{k}.json").write_text(json.dumps(items[v]), encoding="utf-8")
    (tmp / "split.json").write_text(json.dumps({"train": clips["train"], "val": clips["val"], "test": clips["test"]}), encoding="utf-8")
    with open(tmp / "pseudo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pseudo[0]))
        w.writeheader()
        w.writerows(pseudo)
    for lab in ("saniya", "aigerim", "aray"):
        rows = [r for r in gold if r["labeler"] == lab]
        with open(tmp / f"gold_people_{lab}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return clips


# ---------- без torch ----------

def test_pseudo_and_samples(tmp_path):
    clips = make_fixture(tmp_path)
    ps = load_pseudo(tmp_path / "pseudo.csv")
    assert all("color" in v for v in ps.values())
    n_type = sum("type" in v for v in ps.values())
    assert 0 < n_type < len(ps)  # type_agree=0 у части строк: эти метки не берутся
    items = json.loads((tmp_path / "train_crops_index.json").read_text(encoding="utf-8"))
    tr = build_samples(items, ps, ["type"], set(clips["train"]))
    assert tr and all("type" in s["y"] for s in tr)


def test_class_weights_and_wilson():
    s = [{"y": {"color": VOCAB["color"].index("black")}}] * 90 + [{"y": {"color": VOCAB["color"].index("red")}}] * 10
    w = class_weights(s, "color", "inv")
    assert w[VOCAB["color"].index("red")] > w[VOCAB["color"].index("black")]
    assert class_weights(s, "color", "none")[0] == 1.0
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60


def test_calibration_runs():
    rng = np.random.default_rng(1)
    L = rng.normal(size=(300, 4)) * 4
    y = np.where(rng.random(300) < 0.6, L.argmax(1), rng.integers(0, 4, 300))
    T = fit_temperature(L, y)
    assert T > 1.0  # сеть переуверена -> температура больше 1
    r = evaluate_head(L, y, list("abcd"), T)
    assert 0 <= r["ece"] <= 1 and softmax(L, T).max() <= 1


def test_gold_consensus(tmp_path):
    from ml.gold import load_consensus
    make_fixture(tmp_path)
    gold, info = load_consensus((str(tmp_path / "gold_people_*.csv"),), verbose=False)
    assert info["labelers"] == ["aigerim", "aray", "saniya"] and len(gold) == 48
    assert gold_to_labels(gold)[next(iter(gold))]["color"] in COL_BGR


# ---------- с torch ----------

torch = pytest.importorskip("torch")


ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # Windows: консоль cp1251, а мы печатаем кириллицу


def _sub(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=ENV)


def _run(args, tmp):
    r = _sub([sys.executable, "-m", "ml.train", *args, "--train-index", str(tmp / "train_crops_index.json"),
                        "--split", str(tmp / "split.json"), "--pseudo", str(tmp / "pseudo.csv"),
                        "--test-index", str(tmp / "test0.json"), str(tmp / "test1.json"),
                        "--gold-globs", str(tmp / "gold_people_*.csv"), "--models-dir", str(tmp / "models"),
                        "--device", "cpu", "--no-pretrained", "--batch", "16"])
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return r.stdout


@pytest.mark.parametrize("kind,arch,extra", [("vanilla", "tiny", ["--epochs", "30", "--lr", "3e-3"]),
                                             ("siglip_ft", "siglip", ["--probe-epochs", "1", "--ft-epochs", "1"])])
def test_train_predict_roundtrip(tmp_path, kind, arch, extra):
    make_fixture(tmp_path)
    out = _run(["--kind", kind, "--arch", arch, "--mode", "multi", "--attrs", "color", "type", *extra], tmp_path)
    assert "проверка утечки: OK" in out
    mdir = next((tmp_path / "models").iterdir())
    for f in ("model.pt", "config.json", "metrics.json", "record.json", "confusion_color.csv"):
        assert (mdir / f).exists(), f
    m = json.loads((mdir / "metrics.json").read_text(encoding="utf-8"))
    assert m["test"]["color"]["n"] == 48 and m["latency"]["ms_per_crop_b1"] > 0
    if kind == "vanilla":
        assert m["test"]["color"]["accuracy"] > 0.9  # три чисто цветных класса: tiny должна выучить
    rec = json.loads((mdir / "record.json").read_text(encoding="utf-8"))
    assert rec["kind"] == "multihead" and rec["heads"] == "color,type"
    # predict: перезагрузка чекпоинта и jsonl в формате run_method
    outp = tmp_path / "pred.jsonl"
    r = _sub([sys.executable, "-m", "ml.predict", "--model", str(mdir), "--index", str(tmp_path / "test0.json"),
                        "--out", str(outp), "--gold-globs", str(tmp_path / "gold_people_*.csv"), "--device", "cpu"])
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-1500:]
    rows = [json.loads(x) for x in outp.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24 and {"color", "type", "gender", "confidence", "sec", "crop_id", "status"} <= set(rows[0])
    assert rows[0]["method"] == "cls:multihead"


def test_leak_stops_training(tmp_path):
    clips = make_fixture(tmp_path)
    sp = json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))
    sp["train"].append(clips["test"][0])  # намеренная утечка
    (tmp_path / "split.json").write_text(json.dumps(sp), encoding="utf-8")
    r = _sub([sys.executable, "-m", "ml.train", "--kind", "vanilla", "--arch", "tiny", "--train-index",
                        str(tmp_path / "train_crops_index.json"), "--split", str(tmp_path / "split.json"),
                        "--pseudo", str(tmp_path / "pseudo.csv"), "--test-index", str(tmp_path / "test0.json"),
                        "--gold-globs", str(tmp_path / "gold_people_*.csv"), "--models-dir", str(tmp_path / "m"),
                        "--device", "cpu", "--no-pretrained"])
    assert r.returncode == 1 and "УТЕЧКА" in r.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_pack_for_server(tmp_path, monkeypatch):
    import zipfile
    from ml.pack_for_server import pack
    clips = make_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    n, missing = pack(tmp_path / "p.zip", ["train_crops_index.json", "test0.json"], ["split.json", "нет_такого.csv"], Path("."))
    names = zipfile.ZipFile(tmp_path / "p.zip").namelist()
    assert n > 0 and not missing and "RUN.txt" in names and "split.json" in names and "train_crops_index.json" in names
    idx = json.loads(zipfile.ZipFile(tmp_path / "p.zip").read("train_crops_index.json").decode("utf-8"))
    assert not Path(idx[0]["path"]).is_absolute() and "\\" not in idx[0]["path"]
