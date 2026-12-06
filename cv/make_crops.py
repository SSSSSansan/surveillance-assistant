"""T66 / T57 (этап 4). Одно видео -> срезы каждые N секунд -> YOLO -> кропы -> флаги сложности -> индекс.
Склейка существующих шагов: cv/sample_snapshots.py + cv/crop_people.py + cv/crop_flags.py. Их код не менялся.

КБТУ, разыгранный отрезок (T66):
    python -m cv.make_crops --video /путь/к/записи.mp4 --start 600 --end 1500 \
        --out data/kbtu/run1 --source kbtu --camera-id kbtu_room --gpu 1 --index-out kbtu_crops_index.json
MEVA (одиночный клип, обычно вызывается из cv.build_train_set):
    python -m cv.make_crops --video data/meva/2018-03-08.xx.school.G421.r13.avi --out data/train/clip1 --source meva

Раскладка в --out (в git не идёт: data/ в .gitignore):
    <video>_s<start>_e<end>.mp4        вырезанный клип без звука (если заданы --start/--end)
    frames/ frames_annotated/          кадры и кадры с рамками (ЛИЦА ВИДНЫ: только локально, в отчёт не класть)
    snapshots.json                     формат этапа 2
    crops/torso, crops/full            кропы; crops/crops_index.json, crops/frames_index.json
В каждой записи индекса кроме полей crop_people: dataset, flag_edge / flag_overlap / flag_small / hard,
clip_start_in_file_s (где клип начинается в исходном файле) и, если есть, clock_offset_sec (сдвиг часов камеры).
Трекер не запускается (на этой неделе не нужен).

--dedup off|mark|remove: что делать с почти-дублями одного человека на соседних срезах (по умолчанию off:
для теста мы не выкидываем кропы, чтобы число совпало с числом, которое размечают люди).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.crop_flags import add_flags  # noqa: E402
from cv.crop_people import build_index  # noqa: E402
from cv.dedup_crops import apply_dedup, find_near_duplicates  # noqa: E402


def run_sampling(video, out_dir, interval, weights, conf, min_height, camera_id, source, gpu=None):
    cmd = [sys.executable, str(HERE / "sample_snapshots.py"), str(video), "--out-dir", str(out_dir),
           "--interval", str(interval), "--weights", weights, "--conf", str(conf),
           "--min-height", str(min_height), "--source", source]
    if camera_id:
        cmd += ["--camera-id", camera_id]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    r = subprocess.run(cmd, env=env, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"sample_snapshots.py упал (код {r.returncode}). Если не хватает ultralytics/opencv: "
                         f"pip install -r cv/requirements.txt")


def process_video(video, out_dir, source, camera_id=None, start=None, end=None, interval=30.0, weights="yolo11s.pt",
                  conf=0.3, min_height=0, gpu=None, dedup="off", min_h_flag=100.0, edge_px=5.0, flag_iou=0.3,
                  clock_offset_json=None, skip_sampling=False):
    """-> (crops, summary). Пишет всё в out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_start = 0.0
    video = Path(video)
    if start is not None or end is not None:
        from cv.kbtu_inventory import _tsec, cut_clip
        s, e = _tsec(start if start is not None else 0), _tsec(end)
        clip = out_dir / f"{video.stem}_s{int(s)}_e{int(e)}.mp4"
        if not clip.exists():
            print(f"вырезаю {s:.0f}-{e:.0f} с -> {clip.name} (звук убран)")
            cut_clip(video, s, e, clip)
        video, clip_start = clip, s
    if not str(video).isascii():  # проверяем ту строку, что реально уйдёт в OpenCV (относительный путь data/... ASCII и так)
        import shutil
        safe = out_dir / (video.name if video.name.isascii() else "source" + video.suffix)
        if not safe.exists():
            print(f"путь к видео содержит не-ASCII символы (OpenCV на Windows такое не открывает): копирую в {safe}")
            shutil.copy2(video, safe)
        video = safe
    if not skip_sampling or not (out_dir / "snapshots.json").exists():
        run_sampling(video, out_dir, interval, weights, conf, min_height, camera_id, source, gpu)
    snap = json.loads((out_dir / "snapshots.json").read_text(encoding="utf-8"))
    crops_dir = out_dir / "crops"
    crops, frames = build_index(snap, out_dir, crops_dir)
    flag_sum = add_flags(crops, out_dir, None, edge_px, flag_iou, min_h_flag)
    offset, offset_unc = None, None
    if clock_offset_json and Path(clock_offset_json).exists():
        rec = json.loads(Path(clock_offset_json).read_text(encoding="utf-8"))
        offset, offset_unc = rec.get("offset_sec"), rec.get("uncertainty_sec")
    for c in crops:
        c["dataset"] = source
        c["clip_start_in_file_s"] = clip_start
        if offset is not None:
            c["clock_offset_sec"] = offset
            if offset_unc is not None:
                c["clock_offset_uncertainty_sec"] = offset_unc
    n_groups = 0
    if dedup != "off":
        groups = find_near_duplicates(crops)
        apply_dedup(crops, groups, remove=(dedup == "remove"))
        n_groups = len(groups)
    (crops_dir / "crops_index.json").write_text(json.dumps(crops, ensure_ascii=False, indent=1), encoding="utf-8")
    (crops_dir / "frames_index.json").write_text(json.dumps(frames, ensure_ascii=False, indent=1), encoding="utf-8")
    kept = [c for c in crops if c["kept"]]
    reasons = Counter(("dup" if str(c["reason"]).startswith("dup_of") else
                       "near_dup" if str(c["reason"]).startswith("near_dup") else c["reason"])
                      for c in crops if c["reason"])
    summary = {"video_id": snap["video_id"], "snapshots": len(snap["snapshots"]),
               "boxes": len(crops), "kept": len(kept), "dropped": dict(reasons),
               "hard_share": flag_sum["hard"], "flags": {k: flag_sum[k] for k in ("edge", "overlap", "small")},
               "h_buckets": dict(Counter(c["h_bucket"] for c in kept)),
               "dedup_groups": n_groups, "people_mean": (len(crops) / max(1, len(snap["snapshots"])))}
    return crops, summary


def merge_index(path, crops):
    """Дописать кропы одного клипа в общий индекс. Записи того же video_id заменяются (повторный запуск не плодит дубли).
    -> число записей в итоговом индексе."""
    path = Path(path)
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    new_ids = {c["video_id"] for c in crops}
    merged = [c for c in old if c["video_id"] not in new_ids] + crops
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(merged)


def print_summary(s):
    print(f"\nвидео {s['video_id']}: срезов {s['snapshots']}, рамок людей {s['boxes']} "
          f"(в среднем {s['people_mean']:.1f} на срез), кропов оставлено {s['kept']}, отсеяно {s['dropped'] or 0}")
    f = s["flags"]
    print(f"флаги: край {f['edge']:.1%}, перекрыт {f['overlap']:.1%}, мелкий {f['small']:.1%}; СЛОЖНЫХ {s['hard_share']:.1%}")
    print(f"высота кропов по бакетам: {s['h_buckets']}")
    if s["dedup_groups"]:
        print(f"групп почти-дублей: {s['dedup_groups']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="meva", help="meva | kbtu (идёт в поле dataset каждого кропа)")
    ap.add_argument("--camera-id")
    ap.add_argument("--start", help="секунды или ЧЧ:ММ:СС от начала файла (вырезать клип)")
    ap.add_argument("--end")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--weights", default="yolo11s.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--min-height", type=int, default=0, help="как в sample_snapshots: отсечь рамки ниже N px сразу")
    ap.add_argument("--gpu", help="номер карты (CUDA_VISIBLE_DEVICES); на общем сервере сначала check_gpu.sh")
    ap.add_argument("--dedup", choices=["off", "mark", "remove"], default="off")
    ap.add_argument("--min-h-flag", type=float, default=100.0)
    ap.add_argument("--clock-offset-json", default="data/kbtu/clock_offset.json")
    ap.add_argument("--index-out", help="дополнительно скопировать индекс сюда, например kbtu_crops_index.json")
    ap.add_argument("--merge", action="store_true", help="с --index-out: дописать в существующий файл (для нескольких клипов), а не перезаписать")
    ap.add_argument("--skip-sampling", action="store_true", help="snapshots.json уже есть: только кропы и флаги")
    a = ap.parse_args()
    crops, summary = process_video(a.video, a.out, a.source, a.camera_id, a.start, a.end, a.interval, a.weights,
                                   a.conf, a.min_height, a.gpu, a.dedup, a.min_h_flag,
                                   clock_offset_json=a.clock_offset_json, skip_sampling=a.skip_sampling)
    print_summary(summary)
    idx = Path(a.out) / "crops" / "crops_index.json"
    print("индекс:", idx)
    if a.index_out:
        if a.merge:
            print("общий индекс:", a.index_out, "- записей:", merge_index(a.index_out, crops))
        else:
            Path(a.index_out).write_text(json.dumps(crops, ensure_ascii=False, indent=1), encoding="utf-8")
            print("копия индекса:", a.index_out)
    (Path(a.out) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
