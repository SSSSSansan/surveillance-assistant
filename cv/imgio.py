"""Чтение и запись картинок, которые работают с кириллицей в пути на Windows.
cv2.imread / cv2.imwrite на Windows молча не справляются с путями вроде C:\\Users\\Арай\\...: читают None и ничего не пишут.
Обход: читаем байты через numpy и декодируем сами. Используй imread / imwrite отсюда вместо cv2.imread / cv2.imwrite.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """-> BGR uint8 или None (нет файла / не картинка)."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path, img, params=None) -> bool:
    ext = Path(str(path)).suffix or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True
