"""Загрузка кропа в массив для сети (без torch). Один и тот же код при обучении и при предсказании."""
from __future__ import annotations

import cv2
import numpy as np

from cv.crop_flags import normalize_wb, parse_wb
from cv.imgio import imread

SIZE = 224


def crop_path(item, kind="full"):
    """kind: full (человек целиком, +12%) или torso (верх). Путь берётся из crops_index.json."""
    p = item.get("full_path") if kind == "full" else item.get("path")
    if not p:
        raise FileNotFoundError(f"в индексе нет пути {kind} у {item.get('crop_id')}: кропы не созданы (--no-images?)")
    return p.replace("\\", "/")  # индекс, созданный на Windows, должен читаться и на Linux-сервере


def load_array(item, kind="full", wb="none", size=SIZE):
    """-> uint8 RGB [size, size, 3]. Кроп сжимается в квадрат (как у SigLIP/ResNet без обрезки), баланс белого
    применяется ДО сжатия, на исходном кропе."""
    p = crop_path(item, kind)
    img = imread(p)
    if img is None:
        raise FileNotFoundError(f"не читается кроп {p} (запуск из корня репозитория? кропы на месте?)")
    name, alpha = parse_wb(wb)
    if name != "none":
        img = normalize_wb(img, name, alpha)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if min(img.shape[:2]) > size else cv2.INTER_CUBIC)
    return np.ascontiguousarray(img[..., ::-1])
