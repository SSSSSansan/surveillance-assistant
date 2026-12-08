"""T40 (этап 4). Инвентаризация записей КБТУ: что за файлы, как нарезаны, какое освещение, сдвиг часов.
Видео в репозиторий НЕ попадает; этот скрипт читает файлы на месте и пишет только таблицу и текст.

Три команды (из корня репозитория):

  1) scan - осмотреть файлы и собрать черновик docs/kbtu_data.md + data/kbtu/inventory.csv
     python -m cv.kbtu_inventory scan /путь/к/папке/с/записями --md docs/kbtu_data.md
     python -m cv.kbtu_inventory scan a.mp4 b.mp4 --probe 8 --owner "кто хранит" --where "где лежит"
     Для каждого файла: контейнер, кодек, fps, разрешение, длительность, вес, битрейт, есть ли звук,
     время создания из метаданных, яркость и цветность на --probe кадрах (ЭВРИСТИКА ночного режима: у ИК-кадров
     почти нет цвета, цвет одежды там определить нельзя). Время начала файла берётся из имени, если в нём есть
     дата и время (ГГГГ-ММ-ДД_ЧЧ-ММ-СС); тогда считаются пропуски между соседними файлами.
     Нужен ffprobe (идёт вместе с ffmpeg); без него используется OpenCV (меньше полей).

  2) cut - вырезать клип (разыгранный отрезок) БЕЗ ЗВУКА
     python -m cv.kbtu_inventory cut запись.mp4 --start 600 --end 1500 --out data/kbtu/scene.mp4
     --start/--end секунды от начала файла или ЧЧ:ММ:СС. Перекодирует (точная нарезка, а не по ключевым кадрам).
     Звук выбрасывается намеренно: разговоры людей нам не нужны (приватность, раздел 16 плана).

  3) offset - посчитать сдвиг часов камеры
     python -m cv.kbtu_inventory offset --osd "2026-11-27 10:05:12" --real "2026-11-27 10:05:40" \
         --write data/kbtu/clock_offset.json
     --osd  время, которое камера нарисовала на кадре (смотришь глазами на кадр с таймстампом);
     --real время того же момента по часам с gold-лога (когда актёр на самом деле вошёл, по телефону).
     Правило записи: реальное_время = время_камеры + offset_sec. Знак важен: пиши его в docs/kbtu_data.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".ts", ".m4v", ".mpg", ".mpeg", ".dav", ".asf", ".wmv"}
NAME_TS = re.compile(r"(\d{4})[-_.]?(\d{2})[-_.]?(\d{2})[-_ T.]?(\d{2})[-_.:]?(\d{2})[-_.:]?(\d{2})")


def find_videos(paths):
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXT and f.is_file())
        elif p.is_file():
            out.append(p)
    return out


def _frac(s):
    try:
        a, _, b = str(s).partition("/")
        return float(a) / float(b) if b else float(a)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_ffprobe(path):
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    d = json.loads(r.stdout)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        return None
    fmt = d.get("format", {})
    dur = float(fmt.get("duration") or v.get("duration") or 0)
    fps = _frac(v.get("avg_frame_rate")) or _frac(v.get("r_frame_rate"))
    return {"container": (fmt.get("format_name") or "").split(",")[0], "codec": v.get("codec_name"),
            "fps": round(fps, 3), "width": v.get("width"), "height": v.get("height"), "duration_s": round(dur, 2),
            "frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else int(round(dur * fps)),
            "bitrate_kbps": round(float(fmt.get("bit_rate") or 0) / 1000, 1),
            "has_audio": any(s.get("codec_type") == "audio" for s in d.get("streams", [])),
            "creation_time": (fmt.get("tags") or {}).get("creation_time") or (v.get("tags") or {}).get("creation_time")}


def probe_cv2(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"container": Path(path).suffix.lstrip("."), "codec": None, "fps": round(fps, 3),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration_s": round(n / fps, 2) if fps else 0, "frames": n, "bitrate_kbps": None,
            "has_audio": None, "creation_time": None}
    cap.release()
    return info


PROBE_W, PROBE_H = 320, 180


def _ffmpeg_seq_frames(path, n, duration, window=60.0):
    """n кадров, прочитанных ПОДРЯД с начала файла (в пределах первых window секунд), уменьшенных до 320x180.
    Без прыжков по файлу: у H.265 в потоке без индекса (экспорт регистратора) прыжок даёт серую заливку вместо кадра
    ("Could not find ref with POC 0"), и яркость/цветность получаются ровно 0.50 / 0.00 у ЛЮБОГО файла."""
    span = max(1.0, min(duration or window, window))
    cmd = ["ffmpeg", "-v", "error", "-t", str(span), "-i", str(path), "-vf", f"fps={n / span:.5f},scale={PROBE_W}:{PROBE_H}",
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    r = subprocess.run(cmd, capture_output=True)
    size = PROBE_W * PROBE_H * 3
    data = r.stdout
    return [np.frombuffer(data[i:i + size], np.uint8).reshape(PROBE_H, PROBE_W, 3) for i in range(0, len(data) - size + 1, size)]


def _vs(frames):
    """-> (V, S, доля_ровных_кадров). Ровный кадр (разброс яркости < 3) = кадр не декодировался, его в среднее не берём."""
    if not frames:
        return None, None, 1.0
    good, flat = [], 0
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        if float(hsv[..., 2].std()) < 3.0:
            flat += 1
        else:
            good.append(hsv)
    if not good:
        return None, None, 1.0
    return (round(float(np.mean([h[..., 2].mean() for h in good])) / 255.0, 3),
            round(float(np.mean([h[..., 1].mean() for h in good])) / 255.0, 3), flat / len(frames))


def light_probe(path, n=6, duration=None):
    """Средние яркость (V) и цветность (S) по n кадрам, прочитанным подряд. -> (V, S) в 0..1 или (None, None), если кадры
    не прочитались (тогда освещение НЕ угадываем). Кадры берёт ffmpeg; без него - OpenCV с прыжками (ненадёжно на H.265)."""
    frames = _ffmpeg_seq_frames(path, n, duration) if shutil.which("ffmpeg") else []
    if not frames:
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if cap.isOpened() and total > 0:
            for k in range(n):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / n))
                ok, fr = cap.read()
                if ok:
                    frames.append(cv2.resize(fr, (PROBE_W, PROBE_H)))
        cap.release()
    v, s, _ = _vs(frames)
    return v, s


def night_guess(v, s):
    """Грубая эвристика (проверять глазами!): почти нет цвета -> ИК / чёрно-белый; тёмный -> ночь."""
    if v is None:
        return "кадры не прочитаны"
    if s < 0.06:
        return "ИК/ч-б?"
    if v < 0.20:
        return "тёмно"
    return "день"


def name_start(path):
    m = NAME_TS.search(Path(path).stem)
    if not m:
        return None
    try:
        return datetime(*[int(x) for x in m.groups()])
    except ValueError:
        return None


def scan(paths, n_probe=6):
    rows = []
    for p in find_videos(paths):
        info = probe_ffprobe(p) or probe_cv2(p)
        if info is None:
            rows.append({"file": p.name, "error": "не открывается"})
            continue
        v, s = light_probe(p, n_probe, info.get("duration_s"))
        st = name_start(p)
        rows.append({"file": p.name, "size_mb": round(p.stat().st_size / 1e6, 1), **info, "mean_v": v, "mean_s": s,
                     "light_guess": night_guess(v, s),
                     "start_from_name": st.isoformat(sep=" ") if st else None})
    return rows


def gaps(rows):
    """Пропуски между соседними файлами по времени из имён. -> список (файл_до, файл_после, секунд пропуска)."""
    ts = [(datetime.fromisoformat(r["start_from_name"]), r) for r in rows if r.get("start_from_name") and "error" not in r]
    ts.sort(key=lambda t: t[0])
    out = []
    for (t0, r0), (t1, r1) in zip(ts, ts[1:]):
        gap = (t1 - (t0 + timedelta(seconds=r0["duration_s"]))).total_seconds()
        if abs(gap) > 2:
            out.append((r0["file"], r1["file"], round(gap, 1)))
    return out


MD_TEMPLATE = """# Записи КБТУ: инвентаризация (T40)

> Черновик собран `python -m cv.kbtu_inventory scan` {date}. Поля со знаком `[ЗАПОЛНИТЬ]` скрипт знать не может.
> Видео в репозиторий не попадает. Имён людей и кадров с лицами в этом файле быть не должно.

## Где лежит и кто владелец
- Где лежит сырое видео: {where}
- У кого доступ / кто отвечает: {owner}
- Как получить копию: [ЗАПОЛНИТЬ]
- Разрешение на использование: [ЗАПОЛНИТЬ: от кого, когда, на что именно]

## Сводка
- Файлов: {n_files}, суммарно {total_gb:.1f} ГБ, {total_h:.1f} ч
- Кодек: {codecs}; контейнер: {containers}
- Разрешение: {resolutions}; fps: {fps_list}
- Длительность одного файла: мин {dmin}, медиана {dmed}, макс {dmax} с
- Звук: {audio}
- Как нарезаны файлы: {segmentation}
- Пропуски между файлами по именам (> 2 с): {gaps}

## Файлы
| файл | вес, МБ | кодек | fps | разрешение | длит., с | яркость V | цветность S | освещение (эвристика) | время из имени |
|---|---|---|---|---|---|---|---|---|---|
{table}

Освещение: "ИК/ч-б?" означает почти нулевую цветность, то есть цвет одежды определить нельзя. Это эвристика по {n_probe}
кадрам на файл: проверить глазами.

## Часы камеры
- Часы камеры показывают то же время, что реальные? [ЗАПОЛНИТЬ: да / нет]
- Сдвиг: {offset}
- Правило пересчёта: реальное_время = время_камеры + offset_sec.
- Как мерили: кадр с таймстампом камеры против времени события по gold-логу (T33).

## Разыгранный отрезок
- Файл и интервал: [ЗАПОЛНИТЬ]
- Клип нарезан командой: [ЗАПОЛНИТЬ] (звук убран)

## Что не удалось выяснить
- [ЗАПОЛНИТЬ]
"""


def write_md(rows, path, owner="[ЗАПОЛНИТЬ]", where="[ЗАПОЛНИТЬ]", n_probe=6, offset="[ЗАПОЛНИТЬ] (команда offset)"):
    ok = [r for r in rows if "error" not in r]
    durs = [r["duration_s"] for r in ok] or [0]

    def uniq(k):
        return ", ".join(sorted({str(r.get(k)) for r in ok if r.get(k) is not None})) or "?"

    audio = "есть" if any(r.get("has_audio") for r in ok) else ("нет" if all(r.get("has_audio") is False for r in ok) else "не определено")
    dmed = round(statistics.median(durs), 1)
    seg = "одинаковые куски по ~%d с" % round(dmed) if max(durs) - min(durs) < 0.05 * max(durs) else "куски разной длины"
    g = gaps(rows)
    table = "\n".join(
        f"| {r['file']} | {r.get('size_mb')} | {r.get('codec')} | {r.get('fps')} | {r.get('width')}x{r.get('height')} | "
        f"{r.get('duration_s')} | {r.get('mean_v')} | {r.get('mean_s')} | {r.get('light_guess')} | {r.get('start_from_name') or ''} |"
        if "error" not in r else f"| {r['file']} | ! {r['error']} | | | | | | | | |" for r in rows)
    text = MD_TEMPLATE.format(
        date=datetime.now().strftime("%d.%m.%Y"), where=where, owner=owner, n_files=len(rows),
        total_gb=sum(r.get("size_mb", 0) for r in ok) / 1000, total_h=sum(durs) / 3600, codecs=uniq("codec"),
        containers=uniq("container"), resolutions=uniq("width") + " x " + uniq("height"), fps_list=uniq("fps"),
        dmin=min(durs), dmed=dmed, dmax=max(durs), audio=audio, segmentation=seg,
        gaps=(f"{len(g)}: " + "; ".join(f"{a} -> {b}: {s} с" for a, b, s in g[:5])) if g else "нет или в именах нет времени",
        table=table, n_probe=n_probe, offset=offset)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def _tsec(x):
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x)
    if ":" in s:
        parts = [float(p) for p in s.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return float(s)


def cut_clip(src, start, end, out):
    """Вырезать [start, end] секунд БЕЗ ЗВУКА, с перекодированием. -> путь out."""
    start, end = _tsec(start), _tsec(end)
    if end <= start:
        raise SystemExit("--end должен быть больше --start")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-i", str(src), "-t", str(end - start), "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("ffmpeg упал:\n" + r.stderr[-800:])
        return out
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for _ in range(int((end - start) * fps)):
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(fr)
    vw.release()
    cap.release()
    return out


def clock_offset(osd: str, real: str) -> float:
    f = "%Y-%m-%d %H:%M:%S"
    return (datetime.strptime(real, f) - datetime.strptime(osd, f)).total_seconds()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("paths", nargs="+")
    s.add_argument("--probe", type=int, default=6)
    s.add_argument("--csv", default="data/kbtu/inventory.csv")
    s.add_argument("--md", default="docs/kbtu_data.md")
    s.add_argument("--owner", default="[ЗАПОЛНИТЬ]")
    s.add_argument("--where", default="[ЗАПОЛНИТЬ]")
    s.add_argument("--force", action="store_true", help="перезаписать существующий --md (по умолчанию пишется рядом файл *.new.md, чтобы не потерять ручные правки)")
    c = sub.add_parser("cut")
    c.add_argument("video")
    c.add_argument("--start", required=True)
    c.add_argument("--end", required=True)
    c.add_argument("--out", required=True)
    o = sub.add_parser("offset")
    o.add_argument("--osd", help='"2026-11-27 10:05:12" - время на кадре')
    o.add_argument("--real", help='"2026-11-27 10:05:40" - реальное время того же момента')
    o.add_argument("--manual", type=float, help="задать сдвиг вручную, секунды (отрицательный: часы камеры идут ВПЕРЁД реальных), когда точной пары нет")
    o.add_argument("--uncertainty", type=float, help="неточность сдвига, секунды (пишется в файл)")
    o.add_argument("--write")
    a = ap.parse_args()

    if a.cmd == "scan":
        rows = scan(a.paths, a.probe)
        if not rows:
            raise SystemExit("видеофайлов не найдено (проверь путь; расширения: " + ", ".join(sorted(VIDEO_EXT)) + ")")
        cols = ["file", "size_mb", "container", "codec", "fps", "width", "height", "duration_s", "frames", "bitrate_kbps",
                "has_audio", "creation_time", "mean_v", "mean_s", "light_guess", "start_from_name", "error"]
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        md_path = a.md
        if Path(md_path).exists() and not a.force:
            md_path = str(Path(md_path).with_suffix(".new.md"))
            print(f"! {a.md} уже есть (в нём могут быть ручные правки): пишу в {md_path}. Перенеси оттуда таблицу, или --force, чтобы перезаписать")
        write_md(rows, md_path, a.owner, a.where, a.probe)
        ok = [r for r in rows if "error" not in r]
        print(f"файлов: {len(rows)} (не открылось: {len(rows) - len(ok)}); таблица {a.csv}; черновик {md_path}")
        for r in ok[:20]:
            print(f"  {r['file']:40s} {r['width']}x{r['height']} {r['fps']}fps {r['duration_s']}s  {r['light_guess']}")
    elif a.cmd == "cut":
        cut_clip(a.video, a.start, a.end, a.out)
        print("готово:", a.out, "(звук убран)")
    else:
        if a.manual is None and not (a.osd and a.real):
            raise SystemExit("нужна пара --osd и --real, либо --manual <секунды>")
        off = a.manual if a.manual is not None else clock_offset(a.osd, a.real)
        print(f"offset_sec = {off:+.1f}" + (f" ± {a.uncertainty:.0f}" if a.uncertainty is not None else "") + "  (реальное_время = время_камеры + offset_sec)")
        if a.write:
            Path(a.write).parent.mkdir(parents=True, exist_ok=True)
            rec = {"offset_sec": off, "osd": a.osd, "real": a.real, "manual": a.manual is not None,
                   "rule": "real_time = camera_osd_time + offset_sec"}
            if a.uncertainty is not None:
                rec["uncertainty_sec"] = a.uncertainty
            Path(a.write).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print("записано:", a.write)


if __name__ == "__main__":
    main()
