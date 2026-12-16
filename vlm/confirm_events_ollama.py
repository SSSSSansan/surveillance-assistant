"""T68: подтверждение событий needs_vlm=true через локальный Ollama (нативный /api/chat, только localhost).

    python -m vlm.confirm_events_ollama --events kbtu_local/aray/events_kbtu.json \
        --clips-dir kbtu_local/aray/clips --out kbtu_local/events_vlm/events_kbtu_vlm.json \
        --model qwen3.5:9b-q4_K_M [--frames 10] [--limit N] [--mode direct|before_after|two_step]

Для каждого события с needs_vlm=true берёт --frames (8-12) кадров его клипа (clip_path, только имя файла,
ищется в --clips-dir) и решает: человек взял предмет (pick_up) / положил предмет (put_down) / ничего (none) /
неясно (unclear). Три режима (--mode):

  direct (по умолчанию, как было): один запрос, --frames кадров по всему клипу, вопрос сразу про
      pick_up/put_down/none/unclear. Ответ — JSON {"event":..., "object":..., "note":...}.

  before_after: кадры из начала клипа (до события) и из конца (после), каждый набор — отдельный
      да/нет-вопрос "есть ли на столе/поверхности предмет?" (одна и та же формулировка для обоих наборов).
      Если известна zone_id события и она есть в --zones (zones_kbtu.json), кадры обрезаются по bbox
      полигона зоны (+отступ) — модель смотрит только на нужный стол/стул, а не на весь кадр. Событие
      выводится по разнице: было(да)->стало(нет) = pick_up; было(нет)->стало(да) = put_down; одинаково = none;
      любой из двух ответов unclear/ошибка = unclear. 2 запроса на событие.

  two_step: сначала один да/нет-вопрос "есть ли контакт человека с предметом?" по кадрам всего клипа.
      Если "нет" — event=none, второй запрос не делается (экономия). Если "да" — второй запрос, как в
      direct, но без варианта "none" (контакт уже подтверждён первым шагом): pick_up/put_down/unclear.
      1-2 запроса на событие.

Ответ в raw.jsonl всегда несёт поле "mode". Пишет КОПИЮ events.json (video_id, camera_id, source, fps, events)
в --out: событиям с needs_vlm=true заполняет vlm_event_type, vlm_description, prompt_variant="local-qwen3.5-9b",
vlm_status:
  pick_up / put_down -> confirmed
  none                -> rejected
  unclear / ошибка разбора -> not_checked (в VLM_STATUSES из database/loader.py нет отдельного "error";
                              not_checked — значит "не подтверждено и не отклонено", ближе всего по смыслу)
Остальные события (needs_vlm=false) копируются как есть.

Повторный запуск пропускает события, уже готовые с теми же настройками (--events, --clips-dir, --model,
--frames, --max-width, --mode): лог в <out>.raw.jsonl рядом с --out.
"""
import argparse
import base64
import json
import math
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
from vlm.describers.vlm_api import strip_thinking  # noqa: E402

DEFAULT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3.5:9b-q4_K_M"
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")

NUM_CTX = 16384
NUM_PREDICT = 512
OPTIONS = {"num_ctx": NUM_CTX, "temperature": 0, "presence_penalty": 0, "top_k": 20, "num_predict": NUM_PREDICT}

ANSWERS = ("pick_up", "put_down", "none", "unclear")
TYPE_ANSWERS = ("pick_up", "put_down", "unclear")  # two_step, второй шаг: "none" уже исключён первым шагом
YESNO = ("yes", "no", "unclear")
# VLM_STATUSES = ("not_checked", "confirmed", "rejected") -- database/loader.py
STATUS_BY_ANSWER = {"pick_up": "confirmed", "put_down": "confirmed", "none": "rejected", "unclear": "not_checked"}

PROMPT = """You are reviewing {n} frames from a short surveillance camera clip, in time order.
Look only at what is visible. Decide which ONE of these best describes what happens to an object in this clip:
- "pick_up": a person picks up / takes an object
- "put_down": a person puts down / leaves an object
- "none": no object is picked up or put down (walking, entering, exiting, sitting, talking, etc.)
- "unclear": cannot tell from the frames

Return ONLY JSON, no other text: {{"event": "pick_up|put_down|none|unclear", "object": "short description or empty \
string", "note": "anything unclear or empty string"}}"""

# two_step: тип события БЕЗ варианта "none" (контакт с предметом уже подтверждён первым да/нет-вопросом)
TYPE_PROMPT = """You are reviewing {n} frames from a short surveillance camera clip, in time order. A person is
known to be in contact with an object somewhere in these frames. Decide which ONE describes what happens to it:
- "pick_up": the person picks up / takes the object
- "put_down": the person puts down / leaves the object
- "unclear": cannot tell from the frames

Return ONLY JSON, no other text: {{"event": "pick_up|put_down|unclear", "object": "short description or empty \
string", "note": "anything unclear or empty string"}}"""

CONTACT_PROMPT = """You are reviewing {n} frames from a short surveillance camera clip, in time order.
Question: is a person touching or holding an object (not just standing or walking) in any of these frames?
Answer yes or no. If you cannot tell, say unclear.
Return ONLY JSON, no other text: {{"answer": "yes|no|unclear", "note": "anything unclear or empty string"}}"""

PRESENCE_PROMPT = """You are reviewing {n} frames from a short surveillance camera clip, in time order, showing a \
{where}.
Question: is there any object placed on the table/surface/chair in view in these frames?
Answer yes or no. If you cannot tell, say unclear.
Return ONLY JSON, no other text: {{"answer": "yes|no|unclear", "note": "anything unclear or empty string"}}"""

MODES = ("direct", "before_after", "two_step")


class ConfirmError(Exception):
    """Ошибка, из-за которой прогон не начинается."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def check_url(api_url: str) -> str:
    u = urlparse(api_url)
    if u.scheme != "http" or u.hostname not in LOCAL_HOSTS:
        raise ConfirmError(f"--api-url {api_url!r}: разрешён только локальный адрес (http://localhost:...)")
    if u.path.rstrip("/") != "/api/chat":
        raise ConfirmError(f"--api-url {api_url!r}: нужен нативный endpoint Ollama /api/chat, например {DEFAULT_URL}")
    return f"{u.scheme}://{u.netloc}"


def post_json(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def check_model(base_url: str, model: str, timeout: float = 30):
    try:
        info = post_json(base_url + "/api/show", {"model": model}, timeout)
    except urllib.error.HTTPError as e:
        raise ConfirmError(f"Ollama не отдал модель {model!r} (HTTP {e.code}). Проверьте: ollama list; "
                            f"скачать: ollama pull {model}")
    except (OSError, ValueError) as e:
        raise ConfirmError(f"нет ответа от Ollama на {base_url}: {e}. Запустите приложение Ollama или ollama serve")
    if info.get("remote_host") or info.get("remote_model") or model.endswith("cloud"):
        raise ConfirmError(f"модель {model!r} облачная: кадры ушли бы в сеть. Нужна локальная модель")
    caps = info.get("capabilities") or []
    if "vision" not in caps:
        raise ConfirmError(f"у модели {model!r} нет capability vision (есть: {', '.join(caps) or 'ничего'})")


def require_ffmpeg():
    missing = [x for x in ("ffmpeg", "ffprobe") if shutil.which(x) is None]
    if missing:
        raise ConfirmError(f"не найдено: {', '.join(missing)}. Установите: brew install ffmpeg")


def video_duration(path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=noprint_wrappers=1:nokey=1", str(path)], capture_output=True, text=True)
    try:
        d = float(r.stdout.strip())
    except ValueError:
        raise ConfirmError(f"ffprobe не прочитал длительность {path}: {r.stderr.strip()[-300:]}")
    if not d > 0:
        raise ConfirmError(f"пустое видео: {path}")
    return d


def extract_frames(clip, out_dir, n_frames: int, max_width: int) -> list:
    """n_frames кадров, равномерно по всему клипу."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    duration = video_duration(clip)
    fps = max(n_frames / duration, 1e-3)
    vf = f"fps={fps:.6f},scale='min(iw,{int(max_width)})':-2"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(clip), "-an", "-vf", vf,
           "-frames:v", str(n_frames), "-q:v", "3", "-y", str(out_dir / "frame_%04d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg: {r.stderr.strip()[-300:]}")
    frames = sorted(out_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("ffmpeg не выдал ни одного кадра")
    return frames


def extract_frames_window(clip, out_dir, start: float, length: float, n_frames: int, max_width: int,
                           crop_box=None) -> list:
    """n_frames кадров из [start, start+length] секунд клипа; crop_box = (x, y, w, h) в пикселях исходного кадра."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    length = max(length, 0.1)
    fps = max(n_frames / length, 1e-3)
    filters = []
    if crop_box is not None:
        x, y, w, h = crop_box
        filters.append(f"crop={int(w)}:{int(h)}:{int(x)}:{int(y)}")
    filters.append(f"fps={fps:.6f}")
    filters.append(f"scale='min(iw,{int(max_width)})':-2")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(clip),
           "-an", "-vf", ",".join(filters), "-frames:v", str(n_frames), "-q:v", "3", "-y",
           str(out_dir / "frame_%04d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg: {r.stderr.strip()[-300:]}")
    frames = sorted(out_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError("ffmpeg не выдал ни одного кадра")
    return frames


def zone_bbox(zones_data: dict, zone_id, pad_frac: float = 0.15):
    """Bbox полигона зоны (+ отступ pad_frac от его ширины/высоты), обрезанный по размеру кадра. None, если
    зона не найдена или данных о зонах нет."""
    if not zones_data or not zone_id:
        return None
    zid = str(zone_id).strip().lower()
    for z in zones_data.get("zones") or []:
        if str(z.get("zone_id") or "").strip().lower() != zid:
            continue
        poly = z.get("polygon") or []
        if not poly:
            return None
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        padx, pady = (x1 - x0) * pad_frac, (y1 - y0) * pad_frac
        x0, y0, x1, y1 = x0 - padx, y0 - pady, x1 + padx, y1 + pady
        width, height = zones_data.get("width"), zones_data.get("height")
        x0, y0 = max(0, x0), max(0, y0)
        x1 = min(width, x1) if width else x1
        y1 = min(height, y1) if height else y1
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1 - x0, y1 - y0)
    return None


def find_answer_json(text: str):
    """Первый JSON-объект с полем "event"; вокруг может быть любой текст. None, если такого нет."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(value, dict) and "event" in value:
            return value
    return None


def _text(value) -> str:
    if value is None or isinstance(value, (dict, list)):
        return ""
    s = " ".join(str(value).split())
    return "" if s.lower() in ("none", "null", "n/a", "-") else s


def parse_answer(content: str, allowed=ANSWERS):
    """Ответ модели -> (event, object, note, None) или (None, None, None, текст ошибки)."""
    text = strip_thinking(content)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    obj = find_answer_json(text)
    if obj is None:
        return None, None, None, "в ответе нет JSON с полем event"
    raw_event = obj.get("event")
    event = "" if raw_event is None else " ".join(str(raw_event).split()).lower().replace(" ", "_").replace("-", "_")
    note = _text(obj.get("note"))
    if event not in allowed:
        note = "; ".join(x for x in (note, f"event модели: {event or 'пусто'}") if x)
        event = "unclear"
    return event, _text(obj.get("object")), note, None


def find_yesno_json(text: str):
    """Первый JSON-объект с полем "answer"; вокруг может быть любой текст. None, если такого нет."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(value, dict) and "answer" in value:
            return value
    return None


def parse_yesno(content: str):
    """Ответ модели -> (answer in YESNO, note, None) или (None, None, текст ошибки)."""
    text = strip_thinking(content)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    obj = find_yesno_json(text)
    if obj is None:
        return None, None, "в ответе нет JSON с полем answer"
    raw = obj.get("answer")
    answer = "" if raw is None else " ".join(str(raw).split()).lower()
    note = _text(obj.get("note"))
    if answer not in YESNO:
        note = "; ".join(x for x in (note, f"answer модели: {answer or 'пусто'}") if x)
        answer = "unclear"
    return answer, note, None


def _ask_raw(api_url: str, model: str, frames: list, prompt_text: str, timeout: float) -> dict:
    """Один запрос с готовым текстом подсказки. Не бросает исключений: любая неудача -> status=error."""
    out = {"status": "error", "error": None, "raw_response": "", "done_reason": None}
    try:
        images = [base64.b64encode(Path(f).read_bytes()).decode("ascii") for f in frames]
        payload = {"model": model, "stream": False, "think": False, "options": dict(OPTIONS),
                   "messages": [{"role": "user", "content": prompt_text, "images": images}]}
        result = post_json(api_url, payload, timeout)
        content = result["message"]["content"] or ""
        out.update(raw_response=content, done_reason=result.get("done_reason"))
    except urllib.error.HTTPError as e:
        out["error"] = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
        return out
    except Exception as e:  # noqa: BLE001  (сеть, тайм-аут, не тот ответ сервера)
        out["error"] = f"запрос не удался: {type(e).__name__}: {e}"
        return out
    if out["done_reason"] == "length":
        out["error"] = f"ответ обрезан по num_predict={NUM_PREDICT} или num_ctx={NUM_CTX}"
        return out
    out["status"] = "ok"
    return out


def ask_event(api_url: str, model: str, frames: list, timeout: float, prompt=PROMPT) -> dict:
    """Один запрос на тип события (direct или второй шаг two_step). event=None при неудаче."""
    out = {"event": None, "object": "", "note": ""}
    raw = _ask_raw(api_url, model, frames, prompt.format(n=len(frames)), timeout)
    out.update(raw)
    if raw["status"] != "ok":
        return out
    event, obj, note, err = parse_answer(raw["raw_response"], allowed=ANSWERS if prompt is PROMPT else TYPE_ANSWERS)
    if err:
        out.update(status="error", error=err)
    else:
        out.update(event=event, object=obj, note=note)
    return out


def ask_yesno(api_url: str, model: str, frames: list, prompt_template: str, timeout: float, **kw) -> dict:
    """Да/нет-вопрос (before_after/two_step-контакт). answer: yes|no|unclear|None (None = ошибка запроса)."""
    out = {"answer": None, "note": ""}
    raw = _ask_raw(api_url, model, frames, prompt_template.format(n=len(frames), **kw), timeout)
    out.update(raw)
    if raw["status"] != "ok":
        return out
    answer, note, err = parse_yesno(raw["raw_response"])
    if err:
        out.update(status="error", error=err)
    else:
        out.update(answer=answer, note=note)
    return out


def run_mode(mode: str, api_url: str, model: str, clip_path, frames_dir, event: dict, zones_data,
             n_frames: int, max_width: int, timeout: float) -> dict:
    """Запускает один из трёх режимов на одном событии. -> {status, event, object, note, error, n_requests}."""
    if mode == "direct":
        frames = extract_frames(clip_path, frames_dir, n_frames, max_width)
        r = ask_event(api_url, model, frames, timeout)
        r["n_requests"] = 1
        return r

    if mode == "two_step":
        frames = extract_frames(clip_path, frames_dir, n_frames, max_width)
        contact = ask_yesno(api_url, model, frames, CONTACT_PROMPT, timeout)
        if contact["status"] != "ok":
            return {"status": "error", "error": contact.get("error"), "event": None, "object": "", "note": "",
                    "n_requests": 1}
        if contact["answer"] == "no":
            return {"status": "ok", "event": "none", "object": "", "note": contact.get("note", ""), "n_requests": 1}
        if contact["answer"] == "unclear":
            return {"status": "ok", "event": "unclear", "object": "",
                    "note": contact.get("note") or "контакт неясен", "n_requests": 1}
        r = ask_event(api_url, model, frames, timeout, prompt=TYPE_PROMPT)
        r["n_requests"] = 2
        return r

    if mode == "before_after":
        duration = video_duration(clip_path)
        n_each = max(n_frames // 2, 3)
        half = max(duration * 0.3, 0.3)
        crop = zone_bbox(zones_data, event.get("zone_id"))
        where = f"table or chair in zone '{event.get('zone_id')}'" if crop else "table or chair"
        before_frames = extract_frames_window(clip_path, Path(frames_dir) / "before", 0.0, half, n_each,
                                               max_width, crop)
        after_frames = extract_frames_window(clip_path, Path(frames_dir) / "after", max(0.0, duration - half),
                                              half, n_each, max_width, crop)
        before_r = ask_yesno(api_url, model, before_frames, PRESENCE_PROMPT, timeout, where=where)
        if before_r["status"] != "ok":
            return {"status": "error", "error": before_r.get("error"), "event": None, "object": "", "note": "",
                    "n_requests": 1}
        after_r = ask_yesno(api_url, model, after_frames, PRESENCE_PROMPT, timeout, where=where)
        if after_r["status"] != "ok":
            return {"status": "error", "error": after_r.get("error"), "event": None, "object": "", "note": "",
                    "n_requests": 2}
        b, af = before_r["answer"], after_r["answer"]
        note = "; ".join(x for x in (f"before={b}, after={af}", before_r.get("note"), after_r.get("note")) if x)
        if "unclear" in (b, af):
            out_event = "unclear"
        elif b == "yes" and af == "no":
            out_event = "pick_up"
        elif b == "no" and af == "yes":
            out_event = "put_down"
        else:
            out_event = "none"
        return {"status": "ok", "event": out_event, "object": "", "note": note, "n_requests": 2}

    raise ValueError(f"неизвестный --mode: {mode!r}")


def record_key(r: dict) -> tuple:
    return (r["events_file"], r["clip"], r["clip_size"], r["model"], r["n_frames"], r["max_width"],
            r.get("mode", "direct"))


def read_raw(path) -> dict:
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
    p.parent.mkdir(parents=True, exist_ok=True)
    broken = p.is_file() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
    with open(p, "a", encoding="utf-8") as f:
        f.write(("\n" if broken else "") + json.dumps(record, ensure_ascii=False) + "\n")


def confirm(a) -> int:
    t0 = time.perf_counter()
    base_url = check_url(a.api_url)
    if a.frames < 1 or a.max_width < 64 or (a.limit is not None and a.limit < 1):
        raise ConfirmError("--frames не меньше 1, --max-width не меньше 64, --limit не меньше 1")
    if a.mode not in MODES:
        raise ConfirmError(f"--mode {a.mode!r}: допустимо {', '.join(MODES)}")
    events_path = Path(a.events)
    if not events_path.is_file():
        raise ConfirmError(f"нет файла: {events_path}")
    clips_dir = Path(a.clips_dir)
    require_ffmpeg()
    check_model(base_url, a.model)

    zones_data = None
    if a.zones:
        zp = Path(a.zones)
        if zp.is_file():
            zones_data = json.loads(zp.read_text(encoding="utf-8"))
        elif a.mode == "before_after":
            print(f"предупреждение: --zones {zp} не найден, кадры не будут обрезаны по зоне", file=sys.stderr)

    data = json.loads(events_path.read_text(encoding="utf-8"))
    events = data["events"]
    todo_idx = [i for i, e in enumerate(events) if e.get("needs_vlm")]
    if a.limit is not None:
        todo_idx = todo_idx[:a.limit]

    out_path = Path(a.out)
    raw_path = out_path.with_suffix(out_path.suffix + ".raw.jsonl") if out_path.suffix else Path(str(out_path) + ".raw.jsonl")
    records = read_raw(raw_path)

    frames_root = out_path.parent / "frames" / out_path.stem
    n_ok = n_err = 0
    errors = []
    for n, i in enumerate(todo_idx, 1):
        e = events[i]
        clip_name = Path(e["clip_path"].replace("\\", "/")).name
        clip_path = clips_dir / clip_name
        label = f"[{n}/{len(todo_idx)}] {e.get('event_id')} ({clip_name})"
        if not clip_path.is_file():
            print(f"{label}: MISSING {clip_path}", file=sys.stderr)
            e["vlm_event_type"] = "unclear"
            e["vlm_description"] = f"клип не найден: {clip_path}"
            e["prompt_variant"] = "local-qwen3.5-9b"
            e["vlm_status"] = "not_checked"
            errors.append(e.get("event_id"))
            n_err += 1
            continue
        rec = {"events_file": str(events_path), "clip": clip_name, "clip_size": clip_path.stat().st_size,
               "model": a.model, "n_frames": a.frames, "max_width": a.max_width, "mode": a.mode}
        old = records.get(record_key(rec))
        if old and old.get("status") == "ok":
            print(f"{label}: уже готово, пропуск")
            res = old
        else:
            t1 = time.perf_counter()
            try:
                res = run_mode(a.mode, a.api_url, a.model, clip_path, frames_root / clip_path.stem, e,
                                zones_data, a.frames, a.max_width, a.timeout)
            except Exception as ex:  # noqa: BLE001
                res = {"status": "error", "error": str(ex), "event": None, "object": "", "note": ""}
            rec.update(res, seconds=round(time.perf_counter() - t1, 2))
            append_raw(raw_path, rec)
            records[record_key(rec)] = rec
            res = rec
        if res["status"] == "ok":
            event = res["event"]
            e["vlm_event_type"] = event
            e["vlm_description"] = res.get("object") or res.get("note") or None
            e["prompt_variant"] = "local-qwen3.5-9b"
            e["vlm_status"] = STATUS_BY_ANSWER[event]
            n_ok += 1
            print(f"{label}: {event} ({res.get('seconds', '-')} с)", flush=True)
        else:
            e["vlm_event_type"] = "unclear"
            e["vlm_description"] = res.get("error")
            e["prompt_variant"] = "local-qwen3.5-9b"
            e["vlm_status"] = "not_checked"
            errors.append(e.get("event_id"))
            n_err += 1
            print(f"{label}: ОШИБКА {res.get('error')}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nсобытий needs_vlm обработано: {len(todo_idx)} (ok: {n_ok}, ошибок: {n_err})")
    if errors:
        print(f"с ошибкой: {', '.join(str(x) for x in errors)}")
    print(f"записано: {out_path}")
    print(f"всего секунд: {time.perf_counter() - t0:.1f}")
    return 1 if n_err else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--frames", type=int, default=10, help="кадров на событие (8-12)")
    ap.add_argument("--mode", choices=MODES, default="direct", help="direct (по умолчанию) | before_after | two_step")
    ap.add_argument("--zones", default=None, help="zones_kbtu.json для обрезки по зоне в --mode before_after")
    ap.add_argument("--max-width", type=int, default=896)
    ap.add_argument("--api-url", default=DEFAULT_URL)
    ap.add_argument("--limit", type=int, default=None, help="только первые N событий needs_vlm")
    ap.add_argument("--timeout", type=float, default=300, help="секунд на один запрос")
    a = ap.parse_args(argv)
    try:
        return confirm(a)
    except ConfirmError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nпрервано; готовые события сохранены в *.raw.jsonl, запустите снова той же командой", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
