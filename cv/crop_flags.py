"""T58 (этап 4). Флаги сложности кропа + нормализация баланса белого.

Флаги (добавляются в каждую запись crops_index.json):
    flag_edge     рамка касается края кадра (человека обрезало или он входит/выходит)
    flag_overlap  рамка пересекается с другой рамкой этого же среза (IoU > --iou, по умолчанию 0.3)
    flag_small    высота рамки ниже порога --min-h (по умолчанию 100 px: критерий "мелкий" из плана)
    hard          хотя бы один из трёх флагов
Рамки, уже помеченные как дубли (reason = dup_of_pXX), с "перекрытием" не сравниваются: это не люди.

Запуск (из корня репозитория):
    python -m cv.crop_flags --index data/video1/crops/video1_crops_index.json
    python -m cv.crop_flags --index data/kbtu/run1/crops/crops_index.json --frames-root data/kbtu/run1

--frames-root: папка, от которой считается frame_path. По умолчанию = родитель папки с индексом
(раскладка cv.make_crops: <root>/frames, <root>/crops/crops_index.json). Размер кадра берём из самого кадра
(читается только заголовок картинки). Если кадров нет под рукой: --frame-size 1920x1072.

Баланс белого (функция normalize_wb): используется при обучении классификатора (флаг --wb в ml.train)
и в cv/wb_ablation.py. Методы: gray_world (alpha = сила, как в cv/color_hist.py) и shades_of_gray (p = 6).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# ---------- баланс белого ----------

def normalize_wb(img_bgr: np.ndarray, method: str = "gray_world", alpha: float = 0.5, p: float = 6.0) -> np.ndarray:
    """BGR uint8 -> BGR uint8. method: none | gray_world | shades_of_gray.
    alpha=0 -> без изменений; alpha=1 -> полная коррекция. Частичная (0.5) безопаснее: на кропе, где одна
    красная кофта занимает весь кадр, полная коррекция "обесцвечивает" кофту."""
    if method == "none" or alpha <= 0 or img_bgr is None or img_bgr.size == 0:
        return img_bgr
    x = img_bgr.reshape(-1, 3).astype(np.float64)
    if method == "gray_world":
        est = x.mean(0)
    elif method == "shades_of_gray":
        est = np.power(np.power(x, p).mean(0), 1.0 / p)
    else:
        raise ValueError(f"неизвестный метод баланса белого: {method}")
    est = est + 1e-6
    gain = est.mean() / est
    gain = 1 + alpha * (gain - 1)
    return np.clip(img_bgr.astype(np.float32) * gain.astype(np.float32), 0, 255).astype(np.uint8)


def parse_wb(spec: str | None) -> tuple[str, float]:
    """'gray_world:0.5' -> ('gray_world', 0.5); 'none' или пусто -> ('none', 0)."""
    if not spec or spec == "none":
        return "none", 0.0
    name, _, a = spec.partition(":")
    return name, float(a) if a else 0.5


# ---------- флаги ----------

def _iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _image_size(path: Path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size  # (W, H), читается только заголовок
    except Exception:  # noqa: BLE001
        from cv.imgio import imread
        im = imread(path)
        return (im.shape[1], im.shape[0]) if im is not None else None


def add_flags(crops: list, frames_root=None, frame_size=None, edge_px: float = 5.0,
              iou_thr: float = 0.3, min_h: float = 100.0) -> dict:
    """Дописывает флаги в crops (список из crops_index.json) НА МЕСТЕ. Возвращает сводку."""
    sizes: dict = {}
    by_snap: dict = {}
    for c in crops:
        by_snap.setdefault((c["video_id"], c["snapshot_id"]), []).append(c)

    for key, items in by_snap.items():
        wh = frame_size
        if wh is None and frames_root is not None:
            wh = _image_size(Path(frames_root) / items[0]["frame_path"])
        sizes[key] = wh
        # "настоящие" рамки среза: не дубли
        real = [c for c in items if not str(c.get("reason") or "").startswith("dup_of")]
        for c in items:
            b = c["box"]
            if wh:
                W, H = wh
                c["flag_edge"] = bool(b[0] <= edge_px or b[1] <= edge_px or b[2] >= W - edge_px or b[3] >= H - edge_px)
            else:
                c["flag_edge"] = None  # размер кадра неизвестен: честно "не знаем", а не False
            c["flag_overlap"] = any(_iou(b, o["box"]) > iou_thr for o in real if o is not c)
            c["flag_small"] = bool(c["box_h"] < min_h)
            c["hard"] = bool(c["flag_edge"] or c["flag_overlap"] or c["flag_small"])

    kept = [c for c in crops if c.get("kept")]
    n = len(kept)

    def share(f):
        return sum(1 for c in kept if c.get(f)) / n if n else float("nan")

    return {"n_kept": n, "edge": share("flag_edge"), "overlap": share("flag_overlap"),
            "small": share("flag_small"), "hard": share("hard"),
            "edge_unknown": sum(1 for c in kept if c.get("flag_edge") is None),
            "params": {"edge_px": edge_px, "iou_thr": iou_thr, "min_h": min_h}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--index", required=True, nargs="+", help="crops_index.json (можно несколько)")
    ap.add_argument("--frames-root")
    ap.add_argument("--frame-size", help="WxH, если кадров нет под рукой, например 1920x1072")
    ap.add_argument("--edge-px", type=float, default=5.0)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--min-h", type=float, default=100.0)
    ap.add_argument("--out", help="куда писать (по умолчанию перезаписать индекс; с несколькими --index не нужен)")
    a = ap.parse_args()
    fs = tuple(int(v) for v in a.frame_size.lower().split("x")) if a.frame_size else None
    import glob
    paths = [h for pat in a.index for h in (sorted(glob.glob(pat)) or [pat])]
    if len(paths) > 1 and a.out:
        raise SystemExit("--out только для одного индекса")
    for ip in paths:
        ipath = Path(ip)
        crops = json.loads(ipath.read_text(encoding="utf-8"))
        root = a.frames_root or ipath.parent.parent
        s = add_flags(crops, root, fs, a.edge_px, a.iou, a.min_h)
        outp = Path(a.out) if a.out else ipath
        outp.write_text(json.dumps(crops, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{ipath}: кропов {s['n_kept']}  край {s['edge']:.1%}  перекрыт {s['overlap']:.1%}  "
              f"мелкий {s['small']:.1%}  СЛОЖНЫХ {s['hard']:.1%}"
              + (f"  (размер кадра неизвестен у {s['edge_unknown']})" if s["edge_unknown"] else ""))


if __name__ == "__main__":
    main()
