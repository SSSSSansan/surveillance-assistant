"""Черновик таблицы событий по видео: локальная VLM в Ollama смотрит окна кадров, человек потом проверяет таблицу.

    python -m vlm.scan_video --clip kbtu_local/<файл>.mp4 [--clip ...] --out-dir kbtu_local/scan \
        --model qwen3.5:9b-q4_K_M --window 20 --fps 1 --max-width 896 [--limit-windows N]

Что делает: ffmpeg режет каждое видео на окна по --window секунд, из окна берутся кадры с частотой --fps
(ширина не больше --max-width), на каждое окно уходит ОДИН запрос с несколькими картинками в нативный
/api/chat Ollama. Только localhost: другой адрес скрипт не принимает и прокси не использует.

Файлы в --out-dir:
    frames/<clip>/<окно>/frame_0001.jpg ...   кадры окна
    raw.jsonl                                  сырой ответ каждого окна (status ok | error)
    events_draft.csv                           черновик событий (utf-8-sig); verdict и fix_note заполняет человек

Повторный запуск с теми же настройками пропускает окна со status=ok, окна с ошибкой запрашивает снова.
Если в events_draft.csv уже заполнен verdict или fix_note, файл не перезаписывается: новый черновик
пишется рядом в events_draft.new.csv.

--limit-windows N: только первые N окон каждого видео (пробный прогон; потом запускать без флага).
Внутри репозитория видео и --out-dir разрешены только в папках kbtu_*/ (они в .gitignore).
"""
import argparse
import base64
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vlm.describers.base import COLORS, TYPES  # noqa: E402
from vlm.describers.vlm_api import strip_thinking  # noqa: E402
import describe_snapshot as ds  # noqa: E402  (vlm/ добавляет в sys.path пакет vlm.describers)

DEFAULT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3.5:9b-q4_K_M"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")

NUM_CTX = 16384
NUM_PREDICT = 2048  # предохранитель от бесконечного повтора: обрезанный ответ идёт в status=error
OPTIONS = {"num_ctx": NUM_CTX, "temperature": 0, "presence_penalty": 0, "top_k": 20, "num_predict": NUM_PREDICT}

EVENT_TYPES = ("enter", "exit", "sit_down", "stand_up", "pick_up", "put_down", "hand_over", "walk", "other")
CSV_COLUMNS = ["event_id", "clip", "t_start", "t_end", "event_type", "actor_desc", "clothing_color",
               "clothing_type", "object_desc", "zone_id", "vlm_note", "verdict", "fix_note"]
MERGE_GAP_SEC = 3.0

PROMPT = """You are reviewing frames from one fixed surveillance camera. The {n} images are consecutive frames of a \
{length:g}-second window, in time order.
Image number -> second inside the window: {times}.

List the events you can actually SEE happening across these frames. Event types (use exactly these values):
enter (a person comes into the scene), exit (a person leaves the scene), sit_down, stand_up, pick_up (takes an object),
put_down (leaves an object), hand_over (passes an object to another person), walk (moves through the scene, report once
per person), other.

For each event give:
- "t": the second inside the window when it happens (a number from the list above);
- "event_type": one of the values above;
- "actor_desc": a short description of the person by clothing only. No names, no guesses about identity;
- "clothing_color": main color of the upper-body clothing, ONLY one of: {colors};
- "clothing_type": ONLY one of: {types};
- "object_desc": what was taken, left or handed over, otherwise "";
- "note": anything unclear, otherwise "".

Do not invent anything that is not visible in the frames. If a color or type cannot be judged, use "unknown".
If nothing significant happens or nothing can be seen, return {{"events": []}}.
Return ONLY JSON, no other text:
{{"events": [{{"t": 0, "event_type": "enter", "actor_desc": "...", "clothing_color": "...", "clothing_type": "...", \
"object_desc": "", "note": ""}}]}}"""


class ScanError(Exception):
    """Ошибка, из-за которой прогон не начинается. Текст печатается пользователю."""


def build_prompt(times, length) -> str:
    return PROMPT.format(n=len(times), length=length, times=", ".join(f"{i}={t:g}" for i, t in enumerate(times, 1)),
                         colors=", ".join(COLORS), types=", ".join(TYPES))


# ---------- только локально ----------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# без прокси из окружения и без переадресаций: кадры не должны уйти дальше localhost
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def check_url(api_url: str) -> str:
    """-> базовый адрес Ollama (http://host:port). Только localhost и только нативный /api/chat."""
    u = urlparse(api_url)
    if u.scheme != "http" or u.hostname not in LOCAL_HOSTS:
        raise ScanError(f"--api-url {api_url!r}: разрешён только локальный адрес (http://localhost:...)")
    if u.path.rstrip("/") != "/api/chat":
        raise ScanError(f"--api-url {api_url!r}: нужен нативный endpoint Ollama /api/chat "
                        f"(через /v1 не передаётся num_ctx), например {DEFAULT_URL}")
    return f"{u.scheme}://{u.netloc}"


def check_in_repo(path, what):
    """Внутри репозитория данные КБТУ можно держать только в kbtu_*/."""
    try:
        rel = Path(path).resolve().relative_to(ROOT)
    except ValueError:
        return  # вне репозитория
    if not rel.parts or not rel.parts[0].startswith("kbtu_"):
        raise ScanError(f"{what} {path}: внутри репозитория разрешены только папки kbtu_*/ (например kbtu_local/)")


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def check_model(base_url: str, model: str, timeout: float = 30):
    """Через /api/show: модель скачана, локальная и умеет принимать картинки. Иначе ScanError."""
    try:
        info = post_json(base_url + "/api/show", {"model": model}, timeout)
    except urllib.error.HTTPError as e:
        raise ScanError(f"Ollama не отдал модель {model!r} (HTTP {e.code}). Проверьте: ollama list; "
                        f"скачать: ollama pull {model}")
    except (OSError, ValueError) as e:
        raise ScanError(f"нет ответа от Ollama на {base_url}: {e}. Запустите приложение Ollama или ollama serve")
    if info.get("remote_host") or info.get("remote_model") or model.endswith("cloud"):
        raise ScanError(f"модель {model!r} облачная: кадры ушли бы в сеть. Нужна локальная модель")
    caps = info.get("capabilities") or []
    if "vision" not in caps:
        raise ScanError(f"у модели {model!r} нет capability vision (есть: {', '.join(caps) or 'ничего'}): "
                        f"она не видит картинки. Выберите другую модель или обновите Ollama")


# ---------- кадры ----------

def require_ffmpeg():
    missing = [x for x in ("ffmpeg", "ffprobe") if shutil.which(x) is None]
    if missing:
        raise ScanError(f"не найдено: {', '.join(missing)}. Установите: brew install ffmpeg")


def video_duration(path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=noprint_wrappers=1:nokey=1", str(path)], capture_output=True, text=True)
    try:
        d = float(r.stdout.strip())
    except ValueError:
        raise ScanError(f"ffprobe не прочитал длительность {path}: {r.stderr.strip()[-300:]}")
    if not d > 0:
        raise ScanError(f"пустое видео: {path}")
    return d


def plan_windows(duration: float, window: float, fps: float) -> list:
    """[(номер, начало, длина, число кадров)]. Хвост короче половины шага кадров отбрасывается."""
    out, i = [], 0
    while i * window < duration - 0.5 / fps:
        start = i * window
        length = min(window, duration - start)
        out.append((i, start, length, max(1, math.ceil(length * fps - 1e-6))))
        i += 1
    return out


def extract_frames(clip, out_dir, start: float, length: float, n_frames: int, fps: float, max_width: int) -> list:
    """Кадры окна в out_dir; k-й кадр (с нуля) соответствует секунде k / fps внутри окна."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    vf = f"fps={fps:g}:start_time=0:round=up,scale='min(iw,{int(max_width)})':-2"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(clip),
           "-an", "-vf", vf, "-frames:v", str(n_frames), "-q:v", "3", "-y", str(out_dir / "frame_%04d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg: {r.stderr.strip()[-300:]}")
    frames = sorted(out_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("ffmpeg не выдал ни одного кадра")
    return frames


# ---------- разбор ответа ----------

def find_events_json(text: str):
    """Первый JSON-объект со списком events; вокруг может быть любой текст. None, если такого нет."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("events"), list):
            return value["events"]
    return None


def _text(value) -> str:
    if value is None or isinstance(value, (dict, list)):
        return ""
    s = " ".join(str(value).split())
    return "" if s.lower() in ("none", "null", "n/a", "-") else s


def parse_answer(content: str, length: float):
    """Ответ модели -> (список событий, None) или (None, текст ошибки). t приводится к границам окна."""
    text = strip_thinking(content)
    if "<think>" in text:  # размышление не закрыто: всё после него ответом не считаем
        text = text.split("<think>", 1)[0]
    items = find_events_json(text)
    if items is None:
        return None, "в ответе нет JSON со списком events"
    events = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        try:
            t = float(raw.get("t"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t):
            continue
        notes = [_text(raw.get("note"))]
        if not 0 <= t <= length:
            notes.append(f"t={t:g} вне окна, проверить время")
            t = min(max(t, 0.0), length)
        etype = _text(raw.get("event_type")).lower().replace(" ", "_").replace("-", "_")
        if etype not in EVENT_TYPES:
            notes.append(f"event_type модели: {etype or 'пусто'}")
            etype = "other"
        warnings = []
        events.append({"t": t, "event_type": etype, "actor_desc": _text(raw.get("actor_desc")),
                       "clothing_color": ds.normalize_color(raw.get("clothing_color"), warnings, "event"),
                       "clothing_type": ds.normalize_type(raw.get("clothing_type"), warnings, "event"),
                       "object_desc": _text(raw.get("object_desc")),
                       "note": "; ".join(n for n in notes if n)})
    if items and not events:
        return None, "список events есть, но ни одно событие не разобрано"
    return events, None


# ---------- один запрос ----------

def ask_window(api_url: str, model: str, frames: list, times: list, length: float, timeout: float) -> dict:
    """Один запрос на окно. Не бросает исключений: любая неудача -> status=error."""
    out = {"status": "error", "error": None, "events": [], "raw_response": "", "done_reason": None,
           "prompt_eval_count": None, "eval_count": None}
    try:
        images = [base64.b64encode(Path(f).read_bytes()).decode("ascii") for f in frames]
        payload = {"model": model, "stream": False, "think": False, "options": dict(OPTIONS),
                   "messages": [{"role": "user", "content": build_prompt(times, length), "images": images}]}
        result = post_json(api_url, payload, timeout)
        content = result["message"]["content"] or ""
        out.update(raw_response=content, done_reason=result.get("done_reason"),
                   prompt_eval_count=result.get("prompt_eval_count"), eval_count=result.get("eval_count"))
    except urllib.error.HTTPError as e:
        out["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
        return out
    except Exception as e:  # noqa: BLE001  (сеть, тайм-аут, не тот ответ сервера)
        out["error"] = f"запрос не удался: {type(e).__name__}: {e}"
        return out
    if out["done_reason"] == "length":
        out["error"] = f"ответ обрезан по num_predict={NUM_PREDICT} или num_ctx={NUM_CTX}"
        return out
    events, err = parse_answer(content, length)
    if err:
        out["error"] = err
    else:
        out.update(status="ok", events=events)
    return out


# ---------- raw.jsonl ----------

def record_key(r: dict) -> tuple:
    return (r["clip"], r["clip_size"], r["model"], r["window_sec"], r["fps"], r["max_width"], r["window"])


def read_raw(path) -> dict:
    """Ключ окна -> последняя запись. Битые строки (например, прерванная запись) пропускаются."""
    records = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
                records[record_key(r)] = r
            except (ValueError, KeyError, TypeError):
                continue
    return records


def append_raw(path, record: dict):
    p = Path(path)
    broken = p.is_file() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
    with open(p, "a", encoding="utf-8") as f:
        f.write(("\n" if broken else "") + json.dumps(record, ensure_ascii=False) + "\n")


# ---------- склейка и CSV ----------

_STOP = {"a", "an", "the", "person", "people", "someone", "student", "in", "with", "wearing", "wears", "dressed",
         "of", "and", "on", "clothes", "clothing", "top", "man", "woman", "guy", "girl", "boy"}
_MALE, _FEMALE = {"man", "guy", "boy"}, {"woman", "girl"}


def _words(s: str) -> set:
    return set(re.findall(r"[a-zа-яё0-9]+", (s or "").lower()))


def similar_actor(a: dict, b: dict) -> bool:
    """Похож ли человек и предмет в двух событиях (по одежде и описанию, без распознавания личности)."""
    ca, cb = a["clothing_color"], b["clothing_color"]
    if "unknown" not in (ca, cb) and ca != cb:
        return False
    wa, wb = _words(a["actor_desc"]), _words(b["actor_desc"])
    if (wa & _MALE and wb & _FEMALE) or (wa & _FEMALE and wb & _MALE):
        return False
    oa, ob = _words(a["object_desc"]) - _STOP, _words(b["object_desc"]) - _STOP
    if oa and ob and not oa & ob:
        return False
    da, db = wa - _STOP, wb - _STOP
    if da and db:
        return len(da & db) / len(da | db) >= 0.5
    return ca == cb != "unknown" and a["clothing_type"] == b["clothing_type"]


def merge_events(events: list, gap: float = MERGE_GAP_SEC) -> list:
    """События с полями clip, t_start, ... -> слиты дубли одного клипа: тот же тип, похожий человек, не дальше gap секунд."""
    out = []
    for e in sorted(events, key=lambda x: (x["clip"], x["t_start"])):
        for m in reversed(out):
            if (m["clip"] == e["clip"] and m["event_type"] == e["event_type"]
                    and e["t_start"] - m["t_end"] <= gap and similar_actor(m, e)):
                m["t_end"] = max(m["t_end"], e["t_end"])
                for k in ("actor_desc", "object_desc"):
                    m[k] = m[k] or e[k]
                for k in ("clothing_color", "clothing_type"):
                    if m[k] == "unknown":
                        m[k] = e[k]
                if e["vlm_note"] and e["vlm_note"] not in m["vlm_note"]:
                    m["vlm_note"] = "; ".join(x for x in (m["vlm_note"], e["vlm_note"]) if x)
                break
        else:
            out.append(dict(e))
    return out


def events_from_records(records: list) -> list:
    rows = []
    for r in records:
        for e in r["events"]:
            t = round(r["start"] + e["t"], 1)
            rows.append({"clip": r["clip"], "t_start": t, "t_end": t, "event_type": e["event_type"],
                         "actor_desc": e["actor_desc"], "clothing_color": e["clothing_color"],
                         "clothing_type": e["clothing_type"], "object_desc": e["object_desc"], "vlm_note": e["note"]})
    merged = merge_events(rows)
    for i, e in enumerate(merged, 1):
        e.update(event_id=f"ev_{i:03d}", zone_id="", verdict="", fix_note="")
    return merged


def _touched_by_human(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8-sig")
        first = text.split("\n", 1)[0]
        rows = csv.DictReader(text.splitlines(), delimiter=max(",;\t", key=first.count))
        if "verdict" not in (rows.fieldnames or []):
            return True
        return any((r.get("verdict") or "").strip() or (r.get("fix_note") or "").strip() for r in rows)
    except (UnicodeDecodeError, csv.Error):
        return True


def write_draft(path, events: list) -> Path:
    """Пишет черновик; если в существующем файле уже есть пометки человека, пишет рядом *.new.csv."""
    path = Path(path)
    if path.is_file() and _touched_by_human(path):
        path = path.with_name(path.stem + ".new.csv")
        print(f"ВНИМАНИЕ: в events_draft.csv есть пометки человека, не перезаписываю. Новый черновик: {path}")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(events)
    return path


# ---------- прогон ----------

def scan(a) -> int:
    t0 = time.perf_counter()
    base_url = check_url(a.api_url)
    if a.window <= 0 or a.fps <= 0 or a.window * a.fps < 1:
        raise ScanError("--window и --fps должны быть положительными, в окне нужен хотя бы один кадр")
    if a.max_width < 64 or (a.limit_windows is not None and a.limit_windows < 1):
        raise ScanError("--max-width не меньше 64, --limit-windows не меньше 1")
    check_in_repo(a.out_dir, "--out-dir")
    clips = [Path(c) for c in a.clip]
    for c in clips:
        check_in_repo(c, "--clip")
        if not c.is_file():
            raise ScanError(f"нет файла: {c}")
    if len({c.stem for c in clips}) != len(clips):
        raise ScanError("у двух --clip одинаковое имя файла: переименуйте, имя используется как идентификатор клипа")
    require_ffmpeg()
    check_model(base_url, a.model)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    records = read_raw(raw_path)
    plans = [(c, plan_windows(video_duration(c), a.window, a.fps)) for c in clips]

    total = skipped = 0
    errors, times_spent, max_prompt = [], [], 0
    for clip, windows in plans:
        todo = windows[:a.limit_windows]
        total += len(todo)
        print(f"{clip.name}: окон {len(windows)}, в этом запуске {len(todo)}", flush=True)
        for index, start, length, n_frames in todo:
            rec = {"clip": clip.stem, "clip_size": clip.stat().st_size, "model": a.model, "window_sec": float(a.window),
                   "fps": float(a.fps), "max_width": a.max_width, "window": index, "start": start, "length": length}
            old = records.get(record_key(rec))
            label = f"  окно {index} [{start:g}-{start + length:g} с]"
            if old and old.get("status") == "ok":
                skipped += 1
                print(f"{label}: уже готово, пропуск")
                continue
            w0 = time.perf_counter()
            try:
                frames = extract_frames(clip, out_dir / "frames" / clip.stem / f"w{index:03d}", start, length,
                                        n_frames, a.fps, a.max_width)
                times = [round(k / a.fps, 2) for k in range(len(frames))]
                res = ask_window(a.api_url, a.model, frames, times, length, a.timeout)
            except Exception as e:  # noqa: BLE001  (ffmpeg на одном окне не роняет прогон)
                frames = []
                res = {"status": "error", "error": str(e), "events": [], "raw_response": ""}
            sec = round(time.perf_counter() - w0, 2)
            times_spent.append(sec)
            rec.update(res, n_frames=len(frames), seconds=sec)
            append_raw(raw_path, rec)
            records[record_key(rec)] = rec
            n_prompt = rec.get("prompt_eval_count") or 0
            max_prompt = max(max_prompt, n_prompt)
            if rec["status"] == "ok":
                print(f"{label}: кадров {len(frames)}, событий {len(rec['events'])}, {sec:g} с", flush=True)
            else:
                errors.append((clip.stem, index))
                print(f"{label}: ОШИБКА {rec['error']}, {sec:g} с", flush=True)
            if n_prompt >= NUM_CTX * 0.9:
                print(f"  ВНИМАНИЕ: запрос занял {n_prompt} токенов из {NUM_CTX}, часть кадров могла обрезаться. "
                      f"Уменьшите --window, --fps или --max-width")

    sizes = {c.stem: c.stat().st_size for c in clips}
    ready = [r for r in records.values()
             if r.get("status") == "ok" and r["model"] == a.model and r["window_sec"] == float(a.window)
             and r["fps"] == float(a.fps) and r["max_width"] == a.max_width
             and sizes.get(r["clip"], r["clip_size"]) == r["clip_size"]]
    events = events_from_records(sorted(ready, key=lambda r: (r["clip"], r["window"])))
    csv_path = write_draft(out_dir / "events_draft.csv", events)

    print(f"\nокон: {total} (из них готовых с прошлых запусков: {skipped})")
    print(f"окон с ошибкой: {len(errors)}" + (f" ({', '.join(f'{c}:{i}' for c, i in errors)}), "
                                            f"повторный запуск запросит их снова" if errors else ""))
    print(f"событий в черновике: {len(events)} -> {csv_path}")
    print(f"всего секунд: {time.perf_counter() - t0:.1f}")
    if times_spent:
        print(f"на одно окно в среднем: {sum(times_spent) / len(times_spent):.1f} с "
              f"(первое в запуске: {times_spent[0]:.1f} с, в нём может быть загрузка модели)")
        rest = times_spent[1:] or times_spent
        n_all = sum(len(w) for _, w in plans)
        print(f"оценка на все {n_all} окон: около {sum(rest) / len(rest) * n_all / 60:.0f} мин")
    if max_prompt:
        print(f"токенов в самом большом запросе: {max_prompt} (num_ctx={NUM_CTX}); проверка контекста: ollama ps")
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", action="append", required=True, help="видео; можно указать несколько раз")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--window", type=float, default=20, help="длина окна, секунды")
    ap.add_argument("--fps", type=float, default=1, help="кадров в секунду из окна")
    ap.add_argument("--max-width", type=int, default=896)
    ap.add_argument("--api-url", default=DEFAULT_URL)
    ap.add_argument("--limit-windows", type=int, default=None, help="только первые N окон каждого видео")
    ap.add_argument("--timeout", type=float, default=900, help="секунд на один запрос")
    a = ap.parse_args(argv)
    try:
        return scan(a)
    except ScanError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nпрервано; готовые окна сохранены в raw.jsonl, запустите снова той же командой", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
