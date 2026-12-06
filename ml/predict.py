"""Инференс обученных моделей (T62-T64) на любом crops_index.json: тест MEVA, КБТУ, что угодно.
Пишет jsonl в формате eval/run_method.py (его читает eval.score_methods), CSV-контракт каскада Сании (eval.cascade --preds)
и, если дан эталон, печатает метрики.

    # одна модель на все атрибуты (multi) или несколько отдельных (separate): перечисли все папки
    python -m ml.predict --model models/siglip_ft_color_... models/siglip_ft_type_... --batch 1 --gold \
        --index data/video1/crops/video1_crops_index.json data/video2/crops/video2_crops_index.json \
        --out results/cls-siglip__crop__A.jsonl --csv-out results/cls-siglip_meva.csv
    # КБТУ: свой консенсус (eval.consensus --dataset kbtu), dataset=kbtu в CSV
    python -m ml.predict --model models/... --index kbtu_crops_index.json --out results/cls-siglip_kbtu.jsonl \
        --csv-out results/cls-siglip_kbtu.csv --dataset kbtu --batch 1 --gold --consensus eval/results/consensus_kbtu/people_consensus.csv

--batch 1: ms_per_crop в CSV тогда честно "мс на один кроп" (так ждёт каскад); пакет 32 даёт меньшую цифру.
--gold без других ключей берёт эталон Сании (eval/results/consensus/people_consensus.csv) и убирает few-shot кропы, как в её таблицах.
Поля ответа в jsonl: color, color_2 (если вторая вероятность >= 0.2), type, gender, confidence (по цвету, либо по первому
атрибуту), conf_color / conf_type / conf_gender (после температурной калибровки), sec (секунд на кроп).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data import ATTRS, VOCAB, key_of, load_index  # noqa: E402
from ml.imgs import load_array  # noqa: E402
from ml.metrics import evaluate_head, softmax  # noqa: E402


def load_model(model_dir, device="cpu"):
    import torch
    from ml.nets import Net
    ck = torch.load(Path(model_dir) / "model.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    net = Net(cfg["arch"], cfg["attrs"], pretrained="config" if not cfg.get("tiny_siglip") else False)  # веса из чекпоинта
    net.load_state_dict(ck["state_dict"])
    return {"net": net.to(device).eval(), "cfg": cfg, "dir": str(model_dir)}


def to_tensor(arrs, arch, device):
    import torch
    from ml.nets import norm_stats
    mean, std = norm_stats(arch)
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float().div(255.0)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return ((x - m) / s).to(device)


def run_logits(model, items, batch=32, device="cpu"):
    """-> ({attr: ndarray [N, C]}, секунд всего на сеть без загрузки картинок)."""
    import torch
    cfg = model["cfg"]
    arrs = [load_array(c, cfg.get("crop_kind", "full"), cfg.get("wb", "none")) for c in items]
    out = {a: [] for a in cfg["attrs"]}
    dt = 0.0
    with torch.no_grad():
        for i in range(0, len(arrs), batch):
            x = to_tensor(arrs[i:i + batch], cfg["arch"], device)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            lg = model["net"](x)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            dt += time.perf_counter() - t0
            for a in out:
                out[a].append(lg[a].float().cpu().numpy())
    return {a: np.concatenate(v) if v else np.zeros((0, len(VOCAB[a]))) for a, v in out.items()}, dt


def build_rows(items, logits_by_attr, temps, sec_per_crop, method):
    """logits_by_attr: {attr: [N, C]}, temps: {attr: T}. -> список строк в формате run_method."""
    probs = {a: softmax(l, temps.get(a, 1.0)) for a, l in logits_by_attr.items()}
    rows = []
    for i, c in enumerate(items):
        ans = {"color": "unknown", "color_2": None, "type": "unknown", "gender": "unknown",
               "confidence": 0.0, "description": "", "method": method, "mode": "crop", "prompt_variant": "A"}
        confs = {}
        for a, P in probs.items():
            order = np.argsort(-P[i])
            best = VOCAB[a][order[0]]
            confs[a] = float(P[i][order[0]])
            ans[a] = best
            if a == "color" and P[i][order[1]] >= 0.2:
                ans["color_2"] = VOCAB[a][order[1]]
            ans[f"conf_{a}"] = round(confs[a], 4)
            ans[f"top2_{a}"] = [VOCAB[a][order[0]], VOCAB[a][order[1]]]
        first = "color" if "color" in confs else (next(iter(confs)) if confs else None)
        ans["confidence"] = round(confs[first], 4) if first else 0.0
        rows.append({"video_id": c["video_id"], "snapshot_id": c["snapshot_id"], "person_idx": c["person_idx"],
                     "crop_id": c["crop_id"], "box_h": c["box_h"], "box": c["box"], "sec": round(sec_per_crop, 5),
                     **ans, "status": "ok", "finish_reason": None, "error": None, "raw_response": None})
    return rows


CASCADE_COLS = ["crop_id", "video_id", "snapshot_id", "person_idx", "dataset", "color_pred", "color_conf", "type_pred", "type_conf",
                "gender_pred", "gender_conf", "ms_per_crop", "flags_edge", "flags_overlap", "flags_small"]


def write_cascade_csv(path, items, logits_by_attr, temps, ms_per_crop, dataset=None):
    """CSV-контракт eval.cascade (T55): предсказания классификатора по ВСЕМ кропам + уверенность + флаги.
    Флаги берутся из индекса (cv.crop_flags / cv.make_crops); нет флага -> пусто (тогда у Сании --no-flags). Нет головы -> пусто."""
    probs = {a: softmax(L, temps.get(a, 1.0)) for a, L in logits_by_attr.items()}

    def flag(c, k):
        v = c.get(k)
        return "" if v is None else int(bool(v))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CASCADE_COLS)
        w.writeheader()
        for i, c in enumerate(items):
            row = {"crop_id": c["crop_id"], "video_id": c["video_id"], "snapshot_id": c["snapshot_id"], "person_idx": c["person_idx"],
                   "dataset": dataset or c.get("dataset") or "meva", "ms_per_crop": round(ms_per_crop, 3),
                   "flags_edge": flag(c, "flag_edge"), "flags_overlap": flag(c, "flag_overlap"), "flags_small": flag(c, "flag_small")}
            for a in ("color", "type", "gender"):
                if a in probs:
                    j = int(np.argmax(probs[a][i]))
                    row[f"{a}_pred"], row[f"{a}_conf"] = VOCAB[a][j], round(float(probs[a][i][j]), 4)
            w.writerow(row)


def score_rows(items, logits_by_attr, temps, gold):
    """Метрики по эталону {key: {attr: значение}}: только кропы, где у эталона есть значение."""
    res = {}
    for a, L in logits_by_attr.items():
        idx = [i for i, c in enumerate(items) if gold.get(key_of(c), {}).get(a) in VOCAB[a]]
        if not idx:
            continue
        y = np.array([VOCAB[a].index(gold[key_of(items[i])][a]) for i in idx])
        res[a] = evaluate_head(L[idx], y, VOCAB[a], temps.get(a, 1.0))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default=None, help="имя метода в jsonl (по умолчанию cls:<kind>)")
    ap.add_argument("--csv-out", default=None, help="CSV-контракт каскада Сании (eval.cascade --preds): crop_id, video_id, color_pred, color_conf, ..., ms_per_crop, flags_*")
    ap.add_argument("--dataset", default=None, help="значение колонки dataset в --csv-out (meva | kbtu); по умолчанию из индекса, иначе meva")
    ap.add_argument("--gold", action="store_true", help="посчитать метрики по эталону (консенсус Сании, если есть)")
    ap.add_argument("--consensus", default=None, help="people_consensus.csv (для КБТУ: eval/results/consensus_kbtu/people_consensus.csv)")
    ap.add_argument("--exclude-file", default=None, help="few-shot кропы, убираются из оценки")
    ap.add_argument("--gold-globs", nargs="+", default=None, help="вместо консенсуса: большинство по этим CSV разметчиков")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    items = load_index(a.index)
    print(f"кропов: {len(items)}, устройство: {device}")
    models = [load_model(d, device) for d in a.model]
    logits, temps, secs = {}, {}, 0.0
    for m in models:
        lg, dt = run_logits(m, items, a.batch, device)
        secs += dt
        for at, L in lg.items():
            logits[at] = L
            temps[at] = m["cfg"].get("temperature", {}).get(at, 1.0)
    method = a.method or "cls:" + models[0]["cfg"]["kind"]
    rows = build_rows(items, logits, temps, secs / max(1, len(items)), method)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"записано {len(rows)} строк -> {a.out}; {1000 * secs / max(1, len(items)):.2f} мс на кроп (пакет {a.batch}, {device})")
    if a.csv_out:
        write_cascade_csv(a.csv_out, items, logits, temps, 1000 * secs / max(1, len(items)), a.dataset)
        print(f"CSV для каскада: {a.csv_out}; ms_per_crop = {1000 * secs / max(1, len(items)):.2f} (для честной цифры 'на один кроп' запускай с --batch 1)")
        if not any(c.get("flag_edge") is not None or c.get("flag_overlap") is not None for c in items):
            print("  ! в индексе нет флагов сложности: колонки flags_* пустые (запусти python -m cv.crop_flags --index ...)")
    if a.gold or a.gold_globs or a.consensus:
        from ml.data import gold_to_labels
        from ml.gold import get_gold
        gold = get_gold(a.consensus, a.gold_globs, None, a.exclude_file)
        res = score_rows(items, logits, temps, gold_to_labels(gold))
        for at, r in res.items():
            print(f"  {at:7s} n={r['n']:4d}  acc {r['accuracy']:.3f} [{r['acc_ci95'][0]:.2f}-{r['acc_ci95'][1]:.2f}]  "
                  f"macroF1 {r['macro_f1']:.3f}  top2 {r['top2']:.3f}  ECE {r['ece']:.3f}")
        Path(a.out).with_suffix(".metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
