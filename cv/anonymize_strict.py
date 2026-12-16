"""Строгое обезличивание кадров КБТУ: лица по всему кадру + люди с низким порогом,
необратимое размытие (не слабая пикселизация cv/anonymize_frames.py).

Почему старая версия (cv/anonymize_frames.py) неполная:
  - замазывает верхнюю часть только тех рамок, что уже есть в snapshots.json (из трекера/кропов);
    людей на заднем плане, которых детектор не поймал, не трогает вовсе;
  - пикселизация (resize вниз + INTER_NEAREST вверх) слабая для мелких лиц -- блок виден, лицо
    местами узнаваемо.

Здесь:
  1. Лица -- cv2.FaceDetectorYN (YuNet, ONNX из opencv_zoo, cv/models/face_detection_yunet_2023mar.onnx),
     прогон на полном кадре И на кадре, увеличенном в 2 раза (--upscale), для мелких лиц; результаты
     объединены (дедуп по IoU).
  2. Люди -- YOLO11n (`ultralytics`, класс 0 = person), порог уверенности --conf-person (по
     умолчанию 0.07, т.е. в запрошенном диапазоне 0.05-0.1). cv2.HOGDescriptor/CascadeClassifier
     в этой сборке opencv-python-headless 5.1.0 отсутствуют (легаси objdetect вырезан), Caffe-импортёр
     в cv2.dnn тоже убран ("Caffe importer has been removed") -- поэтому не HOG и не MobileNet-SSD.
     `pip install ultralytics` поставлен в этом окружении (~40 МБ пакет + веса yolo11n.pt, скачиваются
     один раз и кешируются). Эти боксы -- ДОПОЛНЕНИЕ к уже известным рамкам людей из
     kbtu_crops_index.json (там трекер мог что-то пропустить, YOLO при низком пороге должен словить
     часть пропущенных, особенно на заднем плане).
  3. Для каждого найденного лица и для верхних --head-frac (30%) каждой рамки человека (известной
     и найденной HOG) -- сильное безвозвратное размытие: уменьшение области в N раз (несёт основную
     потерю информации) и Gaussian blur поверх с ядром, пропорциональным размеру области (минимум 15px,
     нечётное), с запасом по краям (--margin, по умолчанию 15% от размера рамки).

Пример (--video-id в ТОМ ЖЕ порядке, что и --frames-dir -- иначе кадры второго видео получат
боксы первого, т.к. оба видео нумеруют срезы одинаково sn_0000..):
    python -m cv.anonymize_strict --crops-index data/kbtu/kbtu_crops_index.json \\
        --frames-dir kbtu_local/aray3 --video-id D01_20261119140519_s0_e600 \\
        --frames-dir kbtu_local/aray4/frames --video-id D01_20261119141338_s0_e900 \\
        --out kbtu_local/handoff/snapshots_anon_v2 --report kbtu_local/handoff/anon_v2_report.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

from cv.imgio import imread, imwrite

YUNET_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter)


def dedup_boxes(boxes, thresh=0.3):
    """Жадный NMS-подобный дедуп по IoU, без сортировки по score (score не сопоставим между прогонами)."""
    kept = []
    for b in boxes:
        if all(iou(b, k) < thresh for k in kept):
            kept.append(b)
    return kept


def detect_faces(img, upscale=2.0, score_thresh=0.6):
    """YuNet на полном кадре + на увеличенной копии (мелкие лица). Возвращает список (x1,y1,x2,y2)."""
    H, W = img.shape[:2]
    det = cv2.FaceDetectorYN_create(str(YUNET_PATH), "", (W, H), score_thresh)
    boxes = []
    faces = det.detect(img)[1]
    if faces is not None:
        for f in faces:
            x, y, w, h = f[:4]
            boxes.append((float(x), float(y), float(x + w), float(y + h)))
    if upscale and upscale != 1.0:
        big = cv2.resize(img, (int(W * upscale), int(H * upscale)), interpolation=cv2.INTER_CUBIC)
        det2 = cv2.FaceDetectorYN_create(str(YUNET_PATH), "", (big.shape[1], big.shape[0]), score_thresh)
        faces2 = det2.detect(big)[1]
        if faces2 is not None:
            for f in faces2:
                x, y, w, h = f[:4]
                boxes.append((float(x) / upscale, float(y) / upscale, float((x + w)) / upscale, float((y + h)) / upscale))
    return dedup_boxes(boxes)


_YOLO = None


def _yolo():
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        _YOLO = YOLO("yolo11n.pt")
    return _YOLO


def detect_people_low_conf(img, conf=0.07):
    """YOLO11n, класс person (0), низкий порог уверенности -> больше (менее уверенных) боксов людей."""
    r = _yolo().predict(img, conf=conf, classes=[0], verbose=False)[0]
    boxes = []
    for b in r.boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
        boxes.append((x1, y1, x2, y2))
    return boxes


def expand_box(box, margin_frac, W, H):
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin_frac, (y2 - y1) * margin_frac
    return (max(0, x1 - mw), max(0, y1 - mh), min(W, x2 + mw), min(H, y2 + mh))


def head_region(box, head_frac=0.30):
    x1, y1, x2, y2 = box
    return (x1, y1, x2, y1 + max(1.0, (y2 - y1) * head_frac))


def strong_blur(img, box):
    """Необратимое размытие области box: сильный downscale + Gaussian blur, ядро по размеру области."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    small = cv2.resize(roi, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    k = max(15, (min(w, h) // 2) | 1)  # нечётное, минимум 15
    blurred = cv2.GaussianBlur(back, (k, k), 0)
    img[y1:y2, x1:x2] = blurred


def load_person_boxes(crops_index_path):
    """(video_id, snapshot_id) -> [box, ...] из плоского индекса кропов."""
    data = json.loads(Path(crops_index_path).read_text(encoding="utf-8"))
    out = collections.defaultdict(list)
    for e in data:
        out[(e["video_id"], e["snapshot_id"])].append(tuple(e["box"]))
    return out


def process_frame(img, known_boxes, head_frac=0.30, margin_frac=0.15,
                   conf_person=0.07, upscale=2.0, score_thresh=0.6):
    """Возвращает (обезличенный img, статистика). Не мутирует входной img."""
    out = img.copy()
    H, W = out.shape[:2]
    faces = detect_faces(out, upscale=upscale, score_thresh=score_thresh)
    extra_boxes = detect_people_low_conf(out, conf=conf_person)
    extra = [b for b in extra_boxes if all(iou(b, k) < 0.3 for k in known_boxes)]
    for f in faces:
        strong_blur(out, expand_box(f, margin_frac, W, H))
    for pb in list(known_boxes) + extra:
        strong_blur(out, expand_box(head_region(pb, head_frac), margin_frac, W, H))
    return out, {"faces_found": len(faces), "known_people": len(known_boxes), "extra_people": len(extra)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--crops-index", required=True)
    ap.add_argument("--frames-dir", action="append", required=True, help="можно несколько раз")
    ap.add_argument("--video-id", action="append", required=True,
                     help="свой video_id на каждый --frames-dir, в том же порядке (оба видео КБТУ "
                          "используют одну и ту же нумерацию sn_0000.. -- угадывать video_id по "
                          "snapshot_id нельзя)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    ap.add_argument("--head-frac", type=float, default=0.30)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--conf-person", type=float, default=0.07)
    ap.add_argument("--upscale", type=float, default=2.0)
    a = ap.parse_args(argv)
    if len(a.frames_dir) != len(a.video_id):
        raise SystemExit(f"--frames-dir ({len(a.frames_dir)}) и --video-id ({len(a.video_id)}) "
                          f"должны повторяться одинаковое число раз, по одному на каждое видео")

    person_boxes = load_person_boxes(a.crops_index)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    n = 0
    for frames_dir, vid in zip(a.frames_dir, a.video_id):
        for fp in sorted(Path(frames_dir).glob("sn_*.jpg")):
            sid = fp.stem
            known = person_boxes.get((vid, sid), [])
            img = imread(fp)
            if img is None:
                print("  ! не читается", fp)
                continue
            out_img, stats = process_frame(img, known, a.head_frac, a.margin, a.conf_person, a.upscale)
            # оба видео КБТУ нумеруют срезы одинаково (sn_0000..) -- общая папка без подпапки по
            # video_id привела бы к перезаписи файлов второго видео поверх первого
            imwrite(out_dir / vid / fp.name, out_img)
            report.append({"snapshot_id": sid, "video_id": vid, "src": str(fp), **stats,
                            "n_persons_index": len(known)})
            n += 1

    print(f"обезличено кадров: {n} -> {out_dir}")
    low = [r for r in report if r["faces_found"] < r["n_persons_index"]]
    print(f"кадров, где лиц найдено меньше, чем людей в индексе: {len(low)}")
    for r in low:
        print(f"  {r['snapshot_id']}: лиц {r['faces_found']}, людей в индексе {r['n_persons_index']}, extra_people {r['extra_people']}")
    if a.report:
        Path(a.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
