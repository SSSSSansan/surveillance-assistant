"""Обезличивание кадров для отчёта и слайдов (раздел 16 плана: лица замазаны).
Замазывается верхняя часть КАЖДОЙ рамки человека из snapshots.json (голова), без детектора лиц:
рамка уже есть, поэтому результат предсказуем. Часть людей, которых детектор не нашёл, останется открытой:
перед публикацией кадр всё равно просмотреть глазами.

    python -m cv.anonymize_frames --snapshots data/kbtu/run1/snapshots.json --out docs/img/kbtu_anon
    --head-frac 0.28   доля высоты рамки сверху (по умолчанию 28%)
Рисует поверх ещё и рамки с номерами person_idx (--no-boxes, чтобы убрать).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from cv.imgio import imread, imwrite


def anonymize(img, boxes, head_frac=0.28, draw=True):
    out = img.copy()
    H, W = out.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
        hy = y1 + max(4, int((y2 - y1) * head_frac))
        roi = out[y1:hy, x1:x2]
        if roi.size:
            small = cv2.resize(roi, (max(1, roi.shape[1] // 8), max(1, roi.shape[0] // 8)), interpolation=cv2.INTER_AREA)
            out[y1:hy, x1:x2] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)  # пикселизация
        if draw:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, f"#{i}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--frames-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-frac", type=float, default=0.28)
    ap.add_argument("--no-boxes", action="store_true")
    a = ap.parse_args()
    sj = Path(a.snapshots)
    data = json.loads(sj.read_text(encoding="utf-8"))
    root = Path(a.frames_root) if a.frames_root else sj.parent
    Path(a.out).mkdir(parents=True, exist_ok=True)
    n = 0
    for s in data["snapshots"]:
        img = imread(root / s["frame_path"])
        if img is None:
            print("  ! нет кадра", s["frame_path"])
            continue
        imwrite(Path(a.out) / f"{s['snapshot_id']}.jpg", anonymize(img, s.get("boxes") or [], a.head_frac, not a.no_boxes))
        n += 1
    print(f"обезличено кадров: {n} -> {a.out}. Просмотри глазами перед публикацией.")


if __name__ == "__main__":
    main()
