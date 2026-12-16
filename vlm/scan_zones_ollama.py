"""T71-доп.: сканирование зон окнами (6 с, шаг 3 с) вместо CV-кандидатов pickup_or_put_candidate.

Идея: 100% из 18 эталонных pick_up/put_down попадают внутрь какого-нибудь интервала dwell_in_zone
(допуск 0 с уже достаточен) -- верхняя граница recall для этого способа выше, чем у CV-кандидатов
(38.9% при допуске 3 с). Режим опроса -- --mode two_step из vlm/confirm_events_ollama.py (да/нет про
контакт первым запросом; экономит запросы на пустых окнах).

    python -m vlm.scan_zones_ollama --events kbtu_local/aray/events_kbtu.json \
        --video kbtu_local/scene_a.mp4 --zones kbtu_local/aray/zones_kbtu.json \
        --out kbtu_local/events_vlm/scan_zones_kbtu.json [--window 6] [--step 3] \
        [--frames 6] [--max-width 640] [--limit N]

Для каждого dwell_in_zone-интервала (video_id, track_id, zone_id, t_start, t_end) нарезает окна
длиной --window с шагом --step (ffmpeg -ss/-t прямо из --video, обрезка по bbox зоны, если есть
--zones). На каждое окно: да/нет "есть контакт с предметом?" (CONTACT_PROMPT); при "нет"/"unclear" --
1 запрос, событие в окне не фиксируется; при "да" -- второй запрос (TYPE_PROMPT: pick_up/put_down/
unclear), как в --mode two_step. Соседние окна одной зоны с контактом="да" склеиваются в одно
событие event_type="interaction" (t_start/t_end -- объединение, vlm_event_type -- первый определённый
pick_up/put_down среди склеенных окон, иначе unclear).

Выход читает eval/evaluate_stage5_events.py как vlm-экспорт: {"video_id", "events": [{"event_id",
"event_type": "interaction", "t_start", "t_end", "zone_id", "track_id", "vlm_status", "vlm_event_type",
"vlm_description", "prompt_variant"}]} -- evaluate() матчит по vlm_status/vlm_event_type, не по
event_type, так что эти события можно сравнивать как put_down/pick_up предсказания напрямую.

Повторный запуск пропускает окна, уже готовые с теми же настройками: лог в <out>.raw.jsonl рядом
с --out (как в confirm_events_ollama.py).

--skip-zones (по умолчанию door) вообще исключает окна этой зоны из прогона -- door это входная зона,
pick_up/put_down там не эталонный случай. Уже готовые записи door в <out>.raw.jsonl при этом не
удаляются (просто не используются), а возобновление прочих зон не затрагивается.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vlm.confirm_events_ollama import (  # noqa: E402
    CONTACT_PROMPT, ConfirmError, TYPE_PROMPT, append_raw, ask_event, ask_yesno, check_model, check_url,
    extract_frames_window, require_ffmpeg, video_duration, zone_bbox,
)

STATUS_BY_TYPE = {"pick_up": "confirmed", "put_down": "confirmed", "unclear": "not_checked"}


def rec_key(r: dict) -> tuple:
    return (r["video"], r["win_start"], r["win_end"], r.get("zone_id"), r.get("track_id"), r["model"],
            r["n_frames"], r["max_width"])


def read_raw_scan(path) -> dict:
    records = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                records[rec_key(r)] = r
            except (ValueError, KeyError, TypeError):
                continue
    return records


def dwell_windows(events: list, window: float, step: float) -> list:
    """dwell_in_zone -> список окон {track_id, zone_id, win_start, win_end}, покрывающих интервал."""
    out = []
    for e in events:
        if e.get("event_type") != "dwell_in_zone":
            continue
        t0, t1 = e["t_start"], e["t_end"]
        dur = t1 - t0
        n = 1 if dur < window else int((dur - window) // step) + 1
        for i in range(n):
            ws = t0 + i * step
            we = min(ws + window, t1)
            out.append({"track_id": e.get("track_id"), "zone_id": e.get("zone_id"), "win_start": ws, "win_end": we})
    return out


def scan_window(api_url, model, video, frames_dir, win, zones_data, n_frames, max_width, timeout) -> dict:
    """Одно окно, режим two_step. -> {status, contact, event, note, error, n_requests}."""
    crop = zone_bbox(zones_data, win.get("zone_id"))
    frames = extract_frames_window(video, frames_dir, win["win_start"], win["win_end"] - win["win_start"],
                                     n_frames, max_width, crop)
    contact = ask_yesno(api_url, model, frames, CONTACT_PROMPT, timeout)
    if contact["status"] != "ok":
        return {"status": "error", "error": contact.get("error"), "contact": None, "event": None, "note": "",
                "n_requests": 1}
    if contact["answer"] in ("no", "unclear"):
        return {"status": "ok", "contact": contact["answer"], "event": None, "note": contact.get("note", ""),
                "n_requests": 1}
    r = ask_event(api_url, model, frames, timeout, prompt=TYPE_PROMPT)
    if r["status"] != "ok":
        return {"status": "error", "error": r.get("error"), "contact": "yes", "event": None, "note": "",
                "n_requests": 2}
    return {"status": "ok", "contact": "yes", "event": r["event"], "note": r.get("note", ""), "n_requests": 2}


def merge_windows(results: list) -> list:
    """Окна с contact='yes' -> события interaction (соседние/перекрывающиеся окна одной зоны склеены)."""
    positive = sorted((r for r in results if r.get("contact") == "yes"), key=lambda r: (r["zone_id"], r["win_start"]))
    events = []
    cur = None
    for r in positive:
        if cur is not None and cur["zone_id"] == r["zone_id"] and r["win_start"] <= cur["t_end"]:
            cur["t_end"] = max(cur["t_end"], r["win_end"])
            cur["_types"].append(r.get("event") or "unclear")
            cur["_notes"].append(r.get("note") or "")
        else:
            if cur is not None:
                events.append(cur)
            cur = {"zone_id": r["zone_id"], "track_id": r["track_id"], "t_start": r["win_start"],
                   "t_end": r["win_end"], "_types": [r.get("event") or "unclear"], "_notes": [r.get("note") or ""]}
    if cur is not None:
        events.append(cur)
    out = []
    for n, ev in enumerate(events, 1):
        vtype = next((t for t in ev["_types"] if t in ("pick_up", "put_down")), "unclear")
        out.append({
            "event_id": f"scan_{n:04d}",
            "event_type": "interaction",
            "track_id": ev["track_id"],
            "zone_id": ev["zone_id"],
            "t_start": round(ev["t_start"], 2),
            "t_end": round(ev["t_end"], 2),
            "detected_by": "vlm_scan",
            "vlm_status": STATUS_BY_TYPE[vtype],
            "vlm_event_type": vtype,
            "vlm_description": "; ".join(x for x in ev["_notes"] if x) or None,
            "prompt_variant": "local-qwen3.5-9b",
        })
    return out


def scan(a) -> int:
    t0 = time.perf_counter()
    base_url = check_url(a.api_url)
    if a.frames < 1 or a.max_width < 64 or a.window <= 0 or a.step <= 0:
        raise ConfirmError("--frames не меньше 1, --max-width не меньше 64, --window и --step больше 0")
    if a.limit is not None and a.limit < 1:
        raise ConfirmError("--limit не меньше 1")
    events_path = Path(a.events)
    if not events_path.is_file():
        raise ConfirmError(f"нет файла: {events_path}")
    video_path = Path(a.video)
    if not video_path.is_file():
        raise ConfirmError(f"нет видео: {video_path}")
    require_ffmpeg()
    check_model(base_url, a.model)
    video_duration(video_path)  # падает, если видео битое/пустое

    zones_data = None
    if a.zones:
        zp = Path(a.zones)
        if zp.is_file():
            zones_data = json.loads(zp.read_text(encoding="utf-8"))
        else:
            print(f"предупреждение: --zones {zp} не найден, кадры не будут обрезаны по зоне", file=sys.stderr)

    data = json.loads(events_path.read_text(encoding="utf-8"))
    video_id = data.get("video_id")
    windows = dwell_windows(data["events"], a.window, a.step)
    skip_zones = {str(z).strip().lower() for z in (a.skip_zones or [])}
    if skip_zones:
        n_before = len(windows)
        windows = [w for w in windows if str(w.get("zone_id") or "").strip().lower() not in skip_zones]
        print(f"--skip-zones {sorted(skip_zones)}: пропущено {n_before - len(windows)} окон, осталось {len(windows)}")
    if a.limit is not None:
        windows = windows[:a.limit]

    out_path = Path(a.out)
    raw_path = out_path.with_suffix(out_path.suffix + ".raw.jsonl") if out_path.suffix else Path(str(out_path) + ".raw.jsonl")
    records = read_raw_scan(raw_path)
    frames_root = out_path.parent / "frames" / out_path.stem

    results, n_ok, n_err = [], 0, 0
    for n, win in enumerate(windows, 1):
        label = f"[{n}/{len(windows)}] zone={win['zone_id']} [{win['win_start']:.1f}-{win['win_end']:.1f}]"
        rec = {"events_file": str(events_path), "video": str(video_path), "win_start": round(win["win_start"], 3),
               "win_end": round(win["win_end"], 3), "zone_id": win.get("zone_id"), "track_id": win.get("track_id"),
               "model": a.model, "n_frames": a.frames, "max_width": a.max_width, "mode": "two_step"}
        old = records.get(rec_key(rec))
        if old and old.get("status") == "ok":
            print(f"{label}: уже готово, пропуск")
            res = old
        else:
            t1 = time.perf_counter()
            try:
                res = scan_window(a.api_url, a.model, video_path, frames_root / f"w{n:04d}", win, zones_data,
                                   a.frames, a.max_width, a.timeout)
            except Exception as ex:  # noqa: BLE001
                res = {"status": "error", "error": str(ex), "contact": None, "event": None, "note": ""}
            rec.update(res, seconds=round(time.perf_counter() - t1, 2))
            append_raw(raw_path, rec)
            records[rec_key(rec)] = rec
            res = rec
        res = {**win, **res}
        results.append(res)
        if res["status"] == "ok":
            n_ok += 1
            print(f"{label}: contact={res.get('contact')} event={res.get('event')}", flush=True)
        else:
            n_err += 1
            print(f"{label}: ОШИБКА {res.get('error')}", flush=True)

    events_out = merge_windows(results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"video_id": video_id, "events": events_out}, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(f"\nокон: {len(windows)} (ok: {n_ok}, ошибок: {n_err}); склеено в событий: {len(events_out)}")
    print(f"записано: {out_path}")
    print(f"всего секунд: {time.perf_counter() - t0:.1f}")
    return 1 if n_err else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, help="events_kbtu.json (источник dwell_in_zone интервалов)")
    ap.add_argument("--video", required=True, help="исходное видео (kbtu_local/scene_a.mp4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3.5:9b-q4_K_M")
    ap.add_argument("--window", type=float, default=6.0, help="длина окна, с")
    ap.add_argument("--step", type=float, default=3.0, help="шаг между окнами, с")
    ap.add_argument("--frames", type=int, default=6, help="кадров на окно")
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--zones", default=None, help="zones_kbtu.json для обрезки окна по bbox зоны")
    ap.add_argument("--skip-zones", nargs="*", default=["door"],
                     help="эти zone_id не сканируются (по умолчанию дверь/входная зона door); пустой "
                          "список --skip-zones (без значений) сканирует все зоны")
    ap.add_argument("--api-url", default="http://localhost:11434/api/chat")
    ap.add_argument("--limit", type=int, default=None, help="только первые N окон")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args(argv)
    try:
        return scan(a)
    except ConfirmError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nпрервано; готовые окна сохранены в *.raw.jsonl, запустите снова той же командой", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
