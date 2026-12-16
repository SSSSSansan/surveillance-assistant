"""Тесты cv/anonymize_strict.py на синтетике (без реальных кадров КБТУ, без Ollama)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cv import anonymize_strict as A


def check(label, cond):
    status = "OK" if cond else "FAIL"
    print(f"[{status}] {label}")
    return cond


def test_iou():
    ok = True
    ok &= check("IoU идентичных боксов = 1", abs(A.iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6)
    ok &= check("IoU непересекающихся = 0", A.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0)
    ok &= check("IoU половинного перекрытия", abs(A.iou((0, 0, 10, 10), (5, 0, 15, 10)) - (50 / 150)) < 1e-6)
    return ok


def test_dedup_boxes():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    kept = A.dedup_boxes(boxes, thresh=0.3)
    return check("дедуп: 3 бокса (2 пересекающихся + 1 далёкий) -> 2", len(kept) == 2)


def test_expand_box_and_head_region():
    ok = True
    exp = A.expand_box((10, 10, 20, 20), 0.5, 100, 100)
    ok &= check("expand_box расширяет и клиппит в границы кадра", exp == (5.0, 5.0, 25.0, 25.0))
    exp_clip = A.expand_box((0, 0, 10, 10), 1.0, 100, 100)
    ok &= check("expand_box не уходит за 0", exp_clip[0] == 0 and exp_clip[1] == 0)
    head = A.head_region((0, 0, 10, 100), head_frac=0.3)
    ok &= check("head_region берёт верхние 30% по высоте", head == (0, 0, 10, 30.0))
    return ok


def test_strong_blur_destroys_detail():
    img = np.zeros((60, 60, 3), dtype=np.uint8)
    img[::2, ::2] = 255  # шахматный узор высокой частоты -- должен быть уничтожен размытием
    before_var = float(np.var(img[:40, :40].astype(np.float32)))
    A.strong_blur(img, (0, 0, 40, 40))
    after_var = float(np.var(img[:40, :40].astype(np.float32)))
    ok = check("strong_blur резко снижает дисперсию (разрушает узор)", after_var < before_var * 0.2)
    ok &= check("strong_blur не выходит за границы кадра", img.shape == (60, 60, 3))
    # область ВНЕ box не тронута
    img2 = np.zeros((60, 60, 3), dtype=np.uint8)
    img2[:, :] = 128
    img2[50:, 50:] = 7
    A.strong_blur(img2, (0, 0, 40, 40))
    ok &= check("область вне box не меняется", bool(np.all(img2[50:, 50:] == 7)))
    return ok


def test_load_person_boxes():
    data = [
        {"video_id": "v1", "snapshot_id": "sn_0000", "box": [1, 2, 3, 4]},
        {"video_id": "v1", "snapshot_id": "sn_0000", "box": [5, 6, 7, 8]},
        {"video_id": "v2", "snapshot_id": "sn_0000", "box": [9, 9, 9, 9]},
    ]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "idx.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        boxes = A.load_person_boxes(p)
    ok = check("2 бокса для (v1, sn_0000)", boxes[("v1", "sn_0000")] == [(1, 2, 3, 4), (5, 6, 7, 8)])
    ok &= check("1 бокс для (v2, sn_0000), видео не перепутаны", boxes[("v2", "sn_0000")] == [(9, 9, 9, 9)])
    return ok


def _checker(size=100):
    img = np.full((size, size, 3), 128, dtype=np.uint8)
    img[::2, ::2] = 255
    img[1::2, 1::2] = 0
    return img


def test_process_frame_blurs_faces_and_extra_people():
    """detect_faces/detect_people_low_conf подменены -- проверяем только логику объединения и размытия."""
    img = _checker(100)
    img_orig = img.copy()
    known = [(60, 60, 90, 95)]            # известный человек (из индекса кропов)
    with patch.object(A, "detect_faces", return_value=[(10, 10, 30, 30)]), \
         patch.object(A, "detect_people_low_conf", return_value=[(0, 0, 20, 50), (61, 61, 89, 94)]):
        # второй бокс почти совпадает с known -> должен быть отфильтрован как дубликат
        out, stats = A.process_frame(img, known, head_frac=0.3, margin_frac=0.1,
                                      conf_person=0.07, upscale=1.0)
    ok = check("faces_found = 1", stats["faces_found"] == 1)
    ok &= check("known_people = 1", stats["known_people"] == 1)
    ok &= check("extra_people = 1 (дубликат known отфильтрован)", stats["extra_people"] == 1)

    def blurred(region):
        y1, y2, x1, x2 = region
        return float(np.var(out[y1:y2, x1:x2].astype(np.float32))) < float(np.var(img_orig[y1:y2, x1:x2].astype(np.float32))) * 0.3

    # лицо размыто (узор разрушен -- резкое падение дисперсии)
    ok &= check("область лица размыта (дисперсия узора разрушена)", blurred((10, 30, 10, 30)))
    # верх known-человека размыт
    head = A.head_region((60, 60, 90, 95), 0.3)
    hx1, hy1, hx2, hy2 = (int(v) for v in head)
    ok &= check("верх известного человека размыт", blurred((hy1, hy2, hx1, hx2)))
    # область extra hog-человека (0,0,20,50), голова -- верх 30% -> (0,0,20,15)
    ok &= check("верх extra-человека (низкий порог) размыт", blurred((0, 15, 0, 20)))
    # оригинал не мутирован
    ok &= check("process_frame не мутирует входной массив", bool(np.array_equal(img, img_orig)))
    return ok


def run_all():
    tests = [test_iou, test_dedup_boxes, test_expand_box_and_head_region,
             test_strong_blur_destroys_detail, test_load_person_boxes,
             test_process_frame_blurs_faces_and_extra_people]
    results = [t() for t in tests]
    print(f"\nпройдено {sum(results)}/{len(results)}")
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if run_all() else 1)
