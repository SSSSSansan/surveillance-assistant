"""T57. Почти-дубли кропов одного человека на соседних срезах (раздел 4 плана, правило 3).

Человек, сидящий за столом, попадает в срезы t и t+30 с почти без изменений. Для обучения это один и тот же
пример, повторённый несколько раз, и он раздувает точность на валидации. Находим такие пары и оставляем
из группы ОДИН кроп (самый высокий, не "сложный", при равенстве - самый ранний).

Пара (a, b) из одного видео считается дублем, если одновременно:
  * разница по времени среза не больше --max-dt секунд (по умолчанию 95: соседний и через один срез);
  * IoU рамок >= --iou (0.5)  (человек почти не сдвинулся);
  * цветовые гистограммы торса похожи: корреляция >= --hist (0.8)  (одежда та же; на другого человека на том же
    месте, например на смену за столом, это не срабатывает). Без картинок (--no-appearance) проверка только по рамкам.
Группы собираются транзитивно (a~b, b~c -> одна группа), поэтому цепочка из 5 срезов даёт 1 кроп.

Используется из cv.build_train_set. Отдельно:
    python -m cv.dedup_crops --index data/train/clip1/crops/crops_index.json
(печатает сколько групп и дублей, индекс НЕ меняет; для записи используй --write).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cv.imgio import imread, imwrite


def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def torso_hist(path):
    img = imread(path)
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).astype(np.float32)
    h = h.ravel()
    return h / (h.sum() + 1e-9)


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / d) if d > 0 else 0.0


def find_near_duplicates(crops, max_dt=95.0, iou_thr=0.5, hist_thr=0.8, use_appearance=True):
    """crops: записи crops_index.json (только kept=True участвуют). -> список групп (списки индексов в crops),
    только группы из 2+ элементов."""
    idx = [i for i, c in enumerate(crops) if c.get("kept")]
    parent = {i: i for i in idx}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_video = defaultdict(list)
    for i in idx:
        by_video[crops[i]["video_id"]].append(i)
    hists = {}
    for vid, ids in by_video.items():
        ids.sort(key=lambda i: crops[i]["t"])
        for ai, a in enumerate(ids):
            for b in ids[ai + 1:]:
                dt = crops[b]["t"] - crops[a]["t"]
                if dt > max_dt:
                    break
                if dt <= 0 or crops[a]["snapshot_id"] == crops[b]["snapshot_id"]:
                    continue
                if _iou(crops[a]["box"], crops[b]["box"]) < iou_thr:
                    continue
                if use_appearance:
                    for k in (a, b):
                        if k not in hists:
                            hists[k] = torso_hist(crops[k]["path"]) if crops[k].get("path") else None
                    if hists[a] is None or hists[b] is None or _corr(hists[a], hists[b]) < hist_thr:
                        continue
                parent[find(b)] = find(a)
    groups = defaultdict(list)
    for i in idx:
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def apply_dedup(crops, groups, remove=True):
    """В каждой группе выбирает лучший кроп. remove=True: остальным kept=False, reason='near_dup_of_<crop_id>'.
    remove=False ("mark"): кропы остаются, но получают group_id (нужно для интервалов с учётом зависимости кропов).
    Всем кропам группы ставит group_id. -> число удалённых (при remove=False всегда 0)."""
    removed = 0
    for gi, g in enumerate(groups):
        def rank(i):
            c = crops[i]
            return (bool(c.get("hard")), -c["box_h"], c["t"])
        best = min(g, key=rank)
        for i in g:
            crops[i]["group_id"] = f"{crops[best]['video_id']}#g{gi:03d}"
            if remove and i != best:
                crops[i]["kept"] = False
                crops[i]["reason"] = f"near_dup_of_{crops[best]['crop_id']}"
                removed += 1
    return removed


def contact_sheet(crops, groups, out, n_groups=12, per_row=8, h=140):
    """Картинка для проверки глазами: строка = одна группа дублей (крупнейшие сверху), слева направо по времени.
    Если в строке разные люди, пороги слишком мягкие (подними --hist / --iou)."""
    rows = []
    for g in sorted(groups, key=len, reverse=True)[:n_groups]:
        tiles = []
        for i in sorted(g, key=lambda k: crops[k]["t"])[:per_row]:
            im = imread(crops[i].get("full_path") or crops[i].get("path"))
            if im is None:
                continue
            tiles.append(cv2.resize(im, (max(1, int(im.shape[1] * h / im.shape[0])), h)))
        if tiles:
            rows.append(np.hstack(tiles))
    if not rows:
        return False
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    return imwrite(out, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sheet", help="сохранить контактный лист групп дублей (jpg/png) для проверки глазами")
    ap.add_argument("--index", required=True)
    ap.add_argument("--max-dt", type=float, default=95.0)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--hist", type=float, default=0.8)
    ap.add_argument("--no-appearance", action="store_true")
    ap.add_argument("--write", action="store_true", help="записать результат в индекс")
    a = ap.parse_args()
    p = Path(a.index)
    crops = json.loads(p.read_text(encoding="utf-8"))
    before = sum(1 for c in crops if c.get("kept"))
    groups = find_near_duplicates(crops, a.max_dt, a.iou, a.hist, not a.no_appearance)
    removed = apply_dedup(crops, groups)
    sizes = sorted((len(g) for g in groups), reverse=True)
    print(f"кропов {before}, групп дублей {len(groups)}, удаляется {removed}, останется {before - removed}")
    print(f"размеры групп (крупнейшие): {sizes[:10]}")
    if a.sheet:
        print("контактный лист:", a.sheet if contact_sheet(crops, groups, a.sheet) else "не создан (нет картинок кропов)")
    if a.write:
        p.write_text(json.dumps(crops, ensure_ascii=False, indent=1), encoding="utf-8")
        print("записано:", p)


if __name__ == "__main__":
    main()
