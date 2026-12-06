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

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cv.imgio import imwrite  # noqa: E402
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
                assert imwrite(p, img), f"не записалась картинка {p}"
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


def test_foreign_pseudo_labels_stop_training(tmp_path):
    """Метки от другого запуска (другие ключи кропов) не должны молча лечь на чужих людей."""
    make_fixture(tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "pseudo.csv", encoding="utf-8")))
    for r in rows:
        r["snapshot_id"] = "sn_9999"  # номера срезов другого запуска
    with open(tmp_path / "pseudo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = _sub([sys.executable, "-m", "ml.train", "--kind", "vanilla", "--arch", "tiny", "--train-dir", str(tmp_path),
              "--train-index", str(tmp_path / "train_crops_index.json"), "--split", str(tmp_path / "split.json"),
              "--pseudo", str(tmp_path / "pseudo.csv"), "--test-index", str(tmp_path / "test0.json"),
              "--gold-globs", str(tmp_path / "gold_people_*.csv"), "--models-dir", str(tmp_path / "m"), "--device", "cpu"])
    assert r.returncode != 0 and "НЕ НАШЛА СВОИХ КРОПОВ" in (r.stdout + r.stderr)


def _consensus_csv(path, rows, gender=False):
    cols = ["dataset", "video_id", "snapshot_id", "person_idx", "box_h", "n_raters", "color_final", "color_status", "color_votes",
            "type_final", "type_status", "type_votes", "visible_final", "visible_status", "visible_votes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for c, col, typ, vis in rows:
            w.writerow(["meva", c["video_id"], c["snapshot_id"], c["person_idx"], c["box_h"], 3, col, "единогласно", "", typ,
                        "единогласно", "", vis, "единогласно", ""])


def test_get_gold_from_consensus_file_and_fewshot(tmp_path):
    from ml.gold import get_gold
    make_fixture(tmp_path)
    items = json.loads((tmp_path / "test0.json").read_text(encoding="utf-8"))
    rows = [(items[0], "red", "jacket", "да"), (items[1], "blue", "", "не видно"), (items[2], "green", "shirt", "да"),
            (items[3], "", "shirt", "да")]  # пустой цвет = спор
    _consensus_csv(tmp_path / "cons.csv", rows)
    fs = {"examples": [{"video_id": items[2]["video_id"], "snapshot_id": items[2]["snapshot_id"], "person_idx": items[2]["person_idx"]}]}
    (tmp_path / "fs.json").write_text(json.dumps(fs), encoding="utf-8")
    g = get_gold(consensus=str(tmp_path / "cons.csv"), exclude_file=str(tmp_path / "fs.json"), verbose=False)
    keys = {k[2] for k in g}
    assert keys == {items[0]["person_idx"], items[3]["person_idx"]} or len(g) == 2  # 'не видно' и few-shot убраны
    assert [v["color"] for v in g.values()] == ["red", None]  # спор по цвету -> нет метки (None), кроп остаётся для типа


def test_cascade_csv_contract(tmp_path):
    """Наш CSV должен приниматься eval.cascade Сании без переименований (--dry-run)."""
    pytest.importorskip("eval.cascade")
    make_fixture(tmp_path)
    _run(["--kind", "vanilla", "--arch", "tiny", "--mode", "multi", "--attrs", "color", "type", "--epochs", "2"], tmp_path)
    mdir = next((tmp_path / "models").iterdir())
    r = _sub([sys.executable, "-m", "ml.predict", "--model", str(mdir), "--index", str(tmp_path / "test0.json"),
              "--out", str(tmp_path / "p.jsonl"), "--csv-out", str(tmp_path / "c.csv"), "--batch", "1", "--device", "cpu"])
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    head = (tmp_path / "c.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    for col in ("crop_id", "video_id", "dataset", "color_pred", "color_conf", "type_pred", "type_conf", "ms_per_crop",
                "flags_edge", "flags_overlap", "flags_small"):
        assert col in head, col
    items = json.loads((tmp_path / "test0.json").read_text(encoding="utf-8"))
    _consensus_csv(tmp_path / "cons.csv", [(c, "red", "jacket", "да") for c in items])
    with open(tmp_path / "v.jsonl", "w", encoding="utf-8") as f:
        for c in items:
            f.write(json.dumps({"video_id": c["video_id"], "snapshot_id": c["snapshot_id"], "person_idx": c["person_idx"],
                                "color": "red", "type": "jacket", "sec": 2.0, "status": "ok", "confidence": None}) + "\n")
    r = _sub([sys.executable, "-m", "eval.cascade", "--preds", str(tmp_path / "c.csv"), "--vlm-preds", str(tmp_path / "v.jsonl"),
              "--gold", str(tmp_path / "cons.csv"), "--dataset", "meva", "--out-dir", str(tmp_path / "out"), "--dry-run"])
    assert r.returncode == 0 and "вход в порядке" in r.stdout, r.stdout[-600:] + r.stderr[-600:]
