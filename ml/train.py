"""T62 / T63 / T64 (этап 4). Обучение классификатора цвета / типа / гендера на псевдо-метках, оценка на эталоне.

Три задачи = три запуска одного скрипта:

  T62  ванильный (ResNet18 с весами ImageNet, линейные головы, без баланса классов, без калибровки):
       python -m ml.train --kind vanilla --mode separate --attrs color type
  T63  оптимизированный (SigLIP-base: сначала только головы, потом последние блоки; веса классов;
       аугментации, которые не портят цвет; температурная калибровка):
       python -m ml.train --kind siglip_ft --mode separate --attrs color type gender
  T64  три отдельные модели против одной с тремя головами (рецепт T63):
       python -m ml.train --kind siglip_ft --mode separate --attrs color type gender     # 3 модели
       python -m ml.train --kind siglip_ft --mode multi    --attrs color type gender     # 1 модель
       python -m ml.summarize_models                                                    # общая таблица

Входы (пути по умолчанию как в cv.build_train_set и в howto):
  --train-index data/train/train_crops_index.json   --split data/train/split.json
  --pseudo data/train/pseudo_labels.csv             (формат: ml/data.py, от Сании, T53)
  --test-index data/video1/crops/video1_crops_index.json data/video2/crops/video2_crops_index.json   (тест = эталон, большинство троих)
Тест НЕ участвует ни в обучении, ни в выборе эпохи, ни в калибровке. Эпоха выбирается по val (псевдо-метки);
калибровка (T) тоже по val. Перед обучением проверяется отсутствие утечки (cv.check_split), при нарушении выход.

GPU общий. Перед запуском проверь свободную память (check_gpu.sh), предупреди Санию. ResNet18 учится и на CPU
(--device cpu, дольше). SigLIP-base с fp16 (--amp) занимает порядка 2-4 ГБ при batch 32: проверь замером, это цифра для
таблицы, а не обещание. Результат: models/<model_id>/{model.pt, config.json, metrics.json, record.json, confusion_*.csv}
и results/<method>__crop__A.jsonl на тесте (формат eval/run_method.py).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.check_split import check_leakage, keys_of  # noqa: E402
from eval import metrics as emetrics  # noqa: E402
from ml.data import (ATTRS, VOCAB, build_samples, class_weights, gold_to_labels, key_of, label_stats,  # noqa: E402
                     load_index, load_pseudo)
from ml.gold import get_gold  # noqa: E402
from ml.imgs import load_array  # noqa: E402
from ml.metrics import evaluate_head, fit_temperature  # noqa: E402

DEFAULTS = {
    "vanilla": dict(arch="resnet18", epochs=10, probe_epochs=0, ft_epochs=0, lr=3e-4, lr_backbone=3e-4, aug="basic",
                    class_weights="none", label_smoothing=0.0, calibrate=False, amp=False),
    "siglip_ft": dict(arch="siglip", epochs=0, probe_epochs=5, ft_epochs=8, lr=1e-3, lr_backbone=2e-5, aug="geo",
                      class_weights="sqrt_inv", label_smoothing=0.1, calibrate=True, amp=True),
}


def seed_all(s):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_aug(name, has_color):
    """basic: только зеркало. geo: + небольшие сдвиг/масштаб/поворот и размытие (цвет не трогаем).
    full: + яркость/контраст (ТОЛЬКО если цвет не обучаем: иначе чёрное становится серым и метки лгут)."""
    from torchvision import transforms as T
    if name == "full" and has_color:
        print("  ! aug=full ломает цвет: использую geo")
        name = "geo"
    ops = [T.RandomHorizontalFlip()]
    if name in ("geo", "full"):
        ops += [T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                T.GaussianBlur(3, sigma=(0.1, 1.0))]
    if name == "full":
        ops += [T.ColorJitter(brightness=0.3, contrast=0.3)]
    return T.Compose(ops), name


class DS:
    """Список заранее загруженных uint8-кропов; метка -100 = нет метки по этому атрибуту."""

    def __init__(self, samples, attrs, kind, wb, aug=None, mean=None, std=None):
        import torch
        self.x = [load_array(s["item"], kind, wb) for s in samples]
        self.y = {a: np.array([s["y"].get(a, -100) for s in samples], dtype=np.int64) for a in attrs}
        self.aug, self.attrs = aug, attrs
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        import torch
        t = torch.from_numpy(self.x[i]).permute(2, 0, 1).contiguous()  # uint8 CHW
        if self.aug is not None:
            t = self.aug(t)
        t = (t.float() / 255.0 - self.mean) / self.std
        return t, {a: int(self.y[a][i]) for a in self.attrs}


def collate(batch):
    import torch
    xs = torch.stack([b[0] for b in batch])
    ys = {a: torch.tensor([b[1][a] for b in batch]) for a in batch[0][1]}
    return xs, ys


def predict_logits(net, ds, device, batch=64, amp=False):
    import torch
    from torch.utils.data import DataLoader
    net.eval()
    outs = {a: [] for a in ds.attrs}
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.startswith("cuda")):
                lg = net(x.to(device))
            for a in outs:
                outs[a].append(lg[a].float().cpu().numpy())
    return {a: np.concatenate(v) if v else np.zeros((0, len(VOCAB[a]))) for a, v in outs.items()}


def eval_split(net, ds, device, temps=None, amp=False):
    """-> (метрики по атрибутам, логиты). Метрики считаются только по кропам с меткой."""
    lg = predict_logits(net, ds, device, amp=amp)
    res = {}
    for a in ds.attrs:
        m = ds.y[a] >= 0
        if m.sum():
            res[a] = evaluate_head(lg[a][m], ds.y[a][m], VOCAB[a], (temps or {}).get(a, 1.0))
    return res, lg


def fit(attrs, args, tr, va, te, tr_s, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from ml.nets import Net, norm_stats, set_trainable

    has_color = "color" in attrs
    aug, aug_name = make_aug(args.aug, has_color)
    mean, std = norm_stats(args.arch)
    pre = False if args.no_pretrained else True
    net = Net(args.arch, attrs, pretrained=pre).to(device)
    dtr = DS(tr, attrs, args.crop_kind, args.wb, aug, mean, std)
    dva = DS(va, attrs, args.crop_kind, args.wb, None, mean, std)
    dte = DS(te, attrs, args.crop_kind, args.wb, None, mean, std)
    loader = DataLoader(dtr, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=args.workers, drop_last=len(dtr) > args.batch)
    cw = {a: torch.tensor(class_weights(tr_s, a, args.class_weights), dtype=torch.float32, device=device) for a in attrs}
    losses = {a: nn.CrossEntropyLoss(weight=cw[a], ignore_index=-100, label_smoothing=args.label_smoothing) for a in attrs}

    phases = []
    if args.kind == "vanilla":
        phases.append(("all", args.epochs, args.lr, args.lr_backbone))
    else:
        if args.probe_epochs:
            phases.append(("heads", args.probe_epochs, args.lr, 0.0))
        if args.ft_epochs:
            phases.append(("last", args.ft_epochs, args.lr * 0.1, args.lr_backbone))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.startswith("cuda"))
    best, best_state, hist, ep_total = -1.0, None, [], 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for mode, epochs, lr_h, lr_b in phases:
        head_p, bb_p = set_trainable(net, mode, args.unfreeze)
        groups = [{"params": head_p, "lr": lr_h}] + ([{"params": bb_p, "lr": lr_b}] if bb_p else [])
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        for ep in range(epochs):
            net.train()
            tot, nb = 0.0, 0
            for x, y in loader:
                x = x.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp and device.startswith("cuda")):
                    lg = net(x)
                    loss = sum(losses[a](lg[a].float(), y[a].to(device)) for a in attrs if (y[a] >= 0).any())
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += float(loss.detach())
                nb += 1
            sched.step()
            ep_total += 1
            vres, _ = eval_split(net, dva, device, amp=args.amp)
            score = float(np.mean([r["macro_f1"] for r in vres.values()])) if vres else -1.0
            hist.append({"epoch": ep_total, "phase": mode, "loss": tot / max(1, nb), "val_macro_f1": score,
                         "val_acc": {a: r["accuracy"] for a, r in vres.items()}})
            print(f"  [{mode}] эпоха {ep_total:2d}  loss {tot / max(1, nb):.3f}  val macro-F1 {score:.3f}  "
                  + " ".join(f"{a}:{r['accuracy']:.2f}" for a, r in vres.items()))
            if score > best:
                best, best_epoch = score, ep_total
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    train_sec = time.time() - t_start
    vram_train = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
    if best_state is not None:
        net.load_state_dict(best_state)

    temps = {a: 1.0 for a in attrs}
    vres, vlg = eval_split(net, dva, device, amp=args.amp)
    if args.calibrate:
        for a in attrs:
            m = dva.y[a] >= 0
            if m.sum() >= 20:
                temps[a] = fit_temperature(vlg[a][m], dva.y[a][m])
    vres, _ = eval_split(net, dva, device, temps, args.amp)
    tres, tlg = eval_split(net, dte, device, temps, args.amp)
    return {"net": net, "temps": temps, "val": vres, "test": tres, "test_logits": tlg, "dte": dte, "hist": hist,
            "best_epoch": best_epoch if best_state is not None else None, "aug": aug_name, "train_sec": train_sec,
            "vram_train_mb": vram_train, "n_train": {a: int((dtr.y[a] >= 0).sum()) for a in attrs}}


def latency(net, device, arch, amp=False):
    """мс на один кроп: batch 1 (как в каскаде) и batch 32; пиковая память на инференсе."""
    import torch
    net.eval()
    out = {}
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for b in (1, 32):
        x = torch.randn(b, 3, 224, 224, device=device)
        with torch.no_grad():
            for _ in range(3):
                net(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0, n = time.perf_counter(), 15 if b == 1 else 5
            for _ in range(n):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.startswith("cuda")):
                    net(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
        out[f"ms_per_crop_b{b}"] = 1000 * (time.perf_counter() - t0) / n / b
    out["vram_inference_mb"] = torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None
    return out


def breakdown(samples, logits, attr):
    """accuracy на лёгких / сложных (флаг hard) и по бакетам высоты, только кропы с эталоном."""
    y = np.array([s["y"].get(attr, -100) for s in samples])
    pred = logits[attr].argmax(1)
    res = {}
    for name, sel in (("easy", lambda c: c.get("hard") is False), ("hard", lambda c: c.get("hard") is True)):
        idx = [i for i, s in enumerate(samples) if y[i] >= 0 and sel(s["item"])]
        if idx:
            res[name] = {"n": len(idx), "accuracy": float((pred[idx] == y[idx]).mean())}
    for b in sorted({s["item"].get("h_bucket") for s in samples if s["item"].get("h_bucket")}):
        idx = [i for i, s in enumerate(samples) if y[i] >= 0 and s["item"].get("h_bucket") == b]
        if idx:
            res[f"h{b}"] = {"n": len(idx), "accuracy": float((pred[idx] == y[idx]).mean())}
    return res


def save_run(args, attrs, r, te_samples, train_vids, n_gold, group, models_dir, tag):
    import torch
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    kind = "multihead" if args.mode == "multi" else args.kind
    mid = f"{kind}_{'-'.join(attrs) if args.mode == 'separate' else 'multi'}_{ts}{('_' + tag) if tag else ''}"
    d = Path(models_dir) / mid
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"model_id": mid, "kind": kind, "recipe": args.kind, "mode": args.mode, "arch": args.arch, "attrs": attrs,
           "crop_kind": args.crop_kind, "wb": args.wb, "temperature": r["temps"], "aug": r["aug"],
           "class_weights": args.class_weights, "label_smoothing": args.label_smoothing, "seed": args.seed,
           "epochs": args.epochs, "probe_epochs": args.probe_epochs, "ft_epochs": args.ft_epochs,
           "lr": args.lr, "lr_backbone": args.lr_backbone, "unfreeze": args.unfreeze, "batch": args.batch,
           "group": group, "tiny_siglip": bool(args.no_pretrained and args.arch == "siglip")}
    torch.save({"state_dict": r["net"].state_dict(), "config": cfg}, d / "model.pt")
    lat = latency(r["net"], args.device, args.arch, args.amp)
    size_mb = (d / "model.pt").stat().st_size / 2**20
    bd = {a: breakdown(te_samples, r["test_logits"], a) for a in attrs}
    metrics = {"test": r["test"], "val": r["val"], "test_breakdown": bd, "latency": lat, "size_mb": size_mb,
               "device": args.device, "best_epoch": r["best_epoch"], "history": r["hist"], "n_train": r["n_train"],
               "train_sec": r["train_sec"], "vram_train_mb": r["vram_train_mb"], "n_gold_test": n_gold}
    (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in attrs:  # матрицы ошибок на тесте
        y = r["dte"].y[a]
        m = y >= 0
        if m.sum():
            labels, mat = emetrics.confusion([VOCAB[a][i] for i in y[m]], [VOCAB[a][i] for i in r["test_logits"][a][m].argmax(1)])
            with open(d / f"confusion_{a}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["gold\\pred"] + labels)
                for g in labels:
                    w.writerow([g] + [mat[g][p] for p in labels])
    record = {  # поля таблицы models у Айгерим (T60)
        "model_id": mid, "kind": kind, "heads": ",".join(attrs), "train_clips": train_vids, "n_train": r["n_train"],
        "weights_path": str(d / "model.pt"), "trained_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": {a: {k: r["test"][a][k] for k in ("n", "accuracy", "macro_f1", "top2", "ece")} for a in r["test"]},
        "split_note": "split по видео (по датам, если дат >= 3); train/val - псевдо-метки, согласные у двух VLM; "
                      f"test = эталон (большинство трёх разметчиков), {n_gold} кропов, в обучении не использовался"}
    (d / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return mid, d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--kind", choices=["vanilla", "siglip_ft"], required=True)
    ap.add_argument("--mode", choices=["separate", "multi"], default="separate")
    ap.add_argument("--attrs", nargs="+", default=["color", "type"], choices=ATTRS)
    ap.add_argument("--arch", default=None, choices=["resnet18", "mobilenet_v3_small", "siglip", "tiny"])
    ap.add_argument("--train-dir", default="data/train", help="папка запуска build_train_set (например data/train_v2): из неё берутся индекс, split и псевдо-метки")
    ap.add_argument("--train-index", nargs="+", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--pseudo", default=None)
    ap.add_argument("--allow-partial-labels", action="store_true", help="не останавливаться, если большая часть псевдо-меток не нашла своих кропов")
    ap.add_argument("--test-index", nargs="+", default=["data/video1/crops/*crops_index.json", "data/video2/crops/*crops_index.json"])
    ap.add_argument("--consensus", default=None, help="people_consensus.csv Сании (по умолчанию eval/results/consensus/people_consensus.csv, если есть): тот же эталон, что в её таблицах")
    ap.add_argument("--exclude-file", default=None, help="few-shot кропы, убираются из теста (по умолчанию eval/gold_real/fewshot_examples.json, если есть)")
    ap.add_argument("--gold-globs", nargs="+", default=None, help="вместо консенсуса Сании: большинство по этим CSV разметчиков")
    ap.add_argument("--resolved", default=None, help="CSV с ручным решением по спорным кропам эталона")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    for k, t in (("epochs", int), ("probe_epochs", int), ("ft_epochs", int), ("lr", float), ("lr_backbone", float),
                 ("label_smoothing", float)):
        ap.add_argument("--" + k.replace("_", "-"), type=t, default=None)
    ap.add_argument("--unfreeze", type=int, default=2, help="сколько последних блоков размораживать (siglip_ft)")
    ap.add_argument("--aug", choices=["basic", "geo", "full"], default=None)
    ap.add_argument("--class-weights", choices=["none", "inv", "sqrt_inv"], default=None)
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--wb", default="none", help="none | gray_world:0.5 | shades_of_gray:0.5 (cv/crop_flags.py)")
    ap.add_argument("--crop-kind", choices=["full", "torso"], default="full")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="без весов (смоук-тест)")
    ap.add_argument("--allow-same-date", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="отладка: не больше N кропов в train")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    td = args.train_dir.rstrip("/\\")
    args.train_index = args.train_index or [f"{td}/train_crops_index.json"]
    args.split = args.split or f"{td}/split.json"
    args.pseudo = args.pseudo or f"{td}/pseudo_labels.csv"
    for k, v in DEFAULTS[args.kind].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)

    import torch
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.device == "cpu" and args.amp:
        args.amp = False
    seed_all(args.seed)
    print(f"запуск: {args.kind}/{args.mode}, архитектура {args.arch}, атрибуты {args.attrs}, устройство {args.device}")

    # ---- данные и защита от утечки ----
    sp = json.loads(Path(args.split).read_text(encoding="utf-8"))
    train_items = load_index(args.train_index)
    test_items = load_index(args.test_index)
    test_vids = sorted({c["video_id"] for c in test_items})
    problems = check_leakage(sp["train"], sp.get("val", []), test_vids, keys_of([c for c in train_items if c["video_id"] in set(sp["train"]) | set(sp.get("val", []))]),
                             keys_of(test_items), args.allow_same_date)
    if problems:
        print("УТЕЧКА, ОБУЧЕНИЕ НЕ ЗАПУЩЕНО:\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print("проверка утечки: OK")
    print(f"выборка: {args.train_dir}; интервал срезов {sp.get('params', {}).get('interval_sec', 'не записан (старый split.json)')} с")
    pseudo = load_pseudo(args.pseudo)
    idx_keys = {key_of(c) for c in train_items}
    hit = len(set(pseudo) & idx_keys)
    print(f"псевдо-метки: {len(pseudo)} кропов, из них нашли кроп в индексе {hit} ({hit / max(1, len(pseudo)):.0%}); кропов индекса с меткой {hit} из {len(idx_keys)}")
    if pseudo and hit / len(pseudo) < 0.9 and not args.allow_partial_labels:
        sys.exit("БОЛЬШАЯ ЧАСТЬ ПСЕВДО-МЕТОК НЕ НАШЛА СВОИХ КРОПОВ: метки сделаны не на этом запуске (другой --train-dir или другой --interval: "
                 "номера срезов sn_XXXX у разных запусков не совпадают, метки легли бы на чужих людей). Попроси Санию разметить кропы именно из "
                 f"{args.train_index[0]}, либо --allow-partial-labels, если так и задумано.")
    gold = get_gold(args.consensus, args.gold_globs, args.resolved, args.exclude_file)
    glab = gold_to_labels(gold)

    attrs_ok = []
    for a in args.attrs:
        n_tr = len(build_samples(train_items, pseudo, [a], set(sp["train"])))
        n_te = len(build_samples(test_items, glab, [a]))
        if n_tr == 0 or n_te == 0:
            print(f"  ! атрибут {a}: меток в train {n_tr}, в тесте {n_te}: пропускаю")
        else:
            attrs_ok.append(a)
    if not attrs_ok:
        sys.exit("нечему учить: проверь --pseudo (формат в ml/data.py) и эталон")

    groups = [[a] for a in attrs_ok] if args.mode == "separate" else [attrs_ok]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for attrs in groups:
        tr_s = build_samples(train_items, pseudo, attrs, set(sp["train"]))
        va_s = build_samples(train_items, pseudo, attrs, set(sp.get("val", [])))
        te_s = build_samples(test_items, glab, attrs)
        if args.limit:
            tr_s = tr_s[:args.limit]
        print(f"\n=== {attrs}: train {len(tr_s)}, val {len(va_s)}, test (эталон) {len(te_s)} ===")
        for a in attrs:
            print(f"  классы {a} в train: {label_stats(tr_s, a)}")
        if not va_s:
            print("  ! val пуст: выбор эпохи и калибровка по train (оценка завышена), в отчёт это записать")
            va_s = tr_s
        r = fit(attrs, args, tr_s, va_s, te_s, tr_s, args.device)
        mid, d = save_run(args, attrs, r, te_s, sp["train"] + sp.get("val", []), len(te_s), f"{args.kind}_{stamp}",
                          args.models_dir, args.tag)
        print(f"\nМОДЕЛЬ {mid}")
        for a, m in r["test"].items():
            print(f"  TEST {a:7s} n={m['n']:3d}  acc {m['accuracy']:.3f} [{m['acc_ci95'][0]:.2f}-{m['acc_ci95'][1]:.2f}]  "
                  f"macroF1 {m['macro_f1']:.3f}  top2 {m['top2']:.3f}  ECE {m['ece']:.3f}  T={m['temperature']:.2f}")
        print(f"  лучшая эпоха {r['best_epoch']}, обучение {r['train_sec']:.0f} с, папка {d}")
    print("\nДля jsonl в формате каскада / score_methods: python -m ml.predict --model <папки> --index <тест> --out results/....jsonl")


if __name__ == "__main__":
    main()
