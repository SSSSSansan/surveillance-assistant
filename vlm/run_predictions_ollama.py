"""Прогон локальной модели Ollama по кропам (КБТУ или любым другим по индексу кропов).

Формат результатов (raw и flat) такой же, как у vlm.run_predictions crops, поэтому eval/bench_clothing.py,
eval/score_methods.py и eval/cascade.py читают его без изменений. Логика кропов, парсинга и словаря та же, что
в vlm.run_predictions (vlm.describers.vlm_api.VlmApiDescriber, vlm.prompts): меняется только транспорт — нативный
http://localhost:11434/api/chat вместо OpenAI-совместимого /v1 (vLLM). Проверка адреса (только localhost) и
capability vision — та же, что в vlm.scan_video.

    python -m vlm.run_predictions_ollama --crops-index data/kbtu/kbtu_crops_index.json --crops-root data/kbtu \
        --model qwen3.5:9b-q4_K_M --variant E --out kbtu_local/vlm_local/qwen3.5_E.jsonl [--limit 3]

Запрос: images как base64 (без префикса data:...;base64,), think:false, stream:false,
options {num_ctx:8192, temperature:0, presence_penalty:0, top_k:20, num_predict:512}. Если модель всё равно
оставила текст размышления, он вырезается до разбора JSON (vlm.describers.vlm_api.strip_thinking).
Только kept=true кропы индекса, ключ (video_id, snapshot_id, person_idx). Возобновление: --out перечитывается
(если уже есть), кропы со status=ok пропускаются, остальные (error/новые) запрашиваются заново; после каждого
кропа --out и flat-файл перезаписываются целиком (без дублей по ключу, несколько прогонов не плодят копии строк).
Результаты пишутся только внутри kbtu_*/ (--out проверяется, как в vlm.scan_video); сама модель отвечает по
localhost без прокси и без переадресаций (та же защита, что и там).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from vlm.describers.vlm_api import VlmApiDescriber, strip_thinking  # noqa: E402
from vlm.run_predictions import (KEY_FIELDS, answer_fields, append_run, build_items_index,  # noqa: E402
                                  flat_path, flat_row, load_crops_index, run_lines, write_jsonl)
from vlm.scan_video import ScanError, check_in_repo, check_model, check_url, post_json  # noqa: E402

ROOT_RPO = ROOT
OPTIONS = {"num_ctx": 8192, "temperature": 0, "presence_penalty": 0, "top_k": 20, "num_predict": 512}
DEFAULT_URL = "http://localhost:11434/api/chat"


class OllamaDescriber(VlmApiDescriber):
    """VlmApiDescriber с транспортом нативного /api/chat Ollama вместо OpenAI-совместимого /v1 (vLLM).
    Промпты, варианты (A..E), парсинг ответа и словарь — те же самые (унаследованы без изменений)."""

    def _chat(self, messages: list, max_tokens: int) -> tuple:
        omsgs = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):  # few-shot: ответ-ассистент уже текст (JSON)
                omsgs.append({"role": m["role"], "content": content})
                continue
            texts, images = [], []
            for part in content:
                if part.get("type") == "text":
                    texts.append(part["text"])
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    images.append(url.split(",", 1)[1] if url.startswith("data:") else url)
            om = {"role": m["role"], "content": "\n".join(texts)}
            if images:
                om["images"] = images
            omsgs.append(om)
        payload = {"model": self.model, "stream": False, "think": False, "options": dict(OPTIONS),
                   "messages": omsgs}
        result = post_json(self.api_url, payload, self.timeout)
        content = (result.get("message") or {}).get("content") or ""
        done = result.get("done_reason")
        return strip_thinking(content), {"prompt_tokens": result.get("prompt_eval_count"),
                                         "completion_tokens": result.get("eval_count"),
                                         "finish_reason": "length" if done == "length" else "stop", "raw": content}


def read_existing(path) -> dict:
    """--out с прошлого запуска -> (video_id, snapshot_id, person_idx) -> последняя строка. Битые строки пропускаются."""
    out = {}
    p = Path(path)
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                import json
                r = json.loads(line)
                out[(r["video_id"], r["snapshot_id"], int(r["person_idx"]))] = r
            except (ValueError, KeyError, TypeError):
                continue
    return out


def checkpoint(out, method, variant, rows: dict):
    """Перезаписывает --out и flat-файл целиком (без дублей), отсортировано по ключу."""
    ordered = [rows[k] for k in sorted(rows)]
    write_jsonl(out, ordered)
    write_jsonl(flat_path_for(out), [flat_row(r, method, variant) for r in ordered])


class _A:  # заглушка для flat_path() из run_predictions.py: ей нужны поля a.out_flat и a.out
    def __init__(self, out):
        self.out, self.out_flat = out, None


def flat_path_for(out):
    return flat_path(_A(out), out)


def run(a) -> int:
    t0 = time.perf_counter()
    base_url = check_url(a.api_url)
    if a.limit is not None and a.limit < 1:
        raise ScanError("--limit не меньше 1")
    check_in_repo(a.out, "--out")
    check_model(base_url, a.model)

    entries = load_crops_index(a.crops_index, a.crops_root)
    if not any(c.get("kept") for c in entries):
        raise ScanError("no kept=true crops in --crops-index")
    items, fails = build_items_index(entries, a.min_crop_side, a.min_box_height)
    videos = sorted({c["video_id"] for c in entries if c.get("kept")})
    if a.limit is not None:
        items = items[:a.limit]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = read_existing(out)
    for r in fails:  # не зависят от модели: пересчитываются каждый раз теми же значениями
        rows[(r["video_id"], r["snapshot_id"], r["person_idx"])] = r

    # без повторов: одна ошибка = один запрос. Если нужно повторить, перезапустите скрипт (возобновление пропустит ok)
    d = OllamaDescriber(a.model, a.api_url, "R1", a.variant, timeout=a.timeout, retries=0, method_name=a.method_name)
    todo, skipped = [], 0
    for it in items:
        key = (it["video_id"], it["snapshot_id"], it["person_idx"])
        old = rows.get(key)
        if old and old.get("status") == "ok":
            skipped += 1
        else:
            todo.append(it)
    print(f"кропов всего: {len(items)} + {len(fails)} пропущенных заранее; к запросу: {len(todo)} "
          f"(уже готово: {skipped})", flush=True)
    checkpoint(out, d.method, a.variant, rows)

    times_spent, errors = [], 0
    for n, it in enumerate(todo, 1):
        key = (it["video_id"], it["snapshot_id"], it["person_idx"])
        w0 = time.perf_counter()
        r = d.describe_crop(it["url"], it["person_idx"], label=it["crop_id"])
        sec = round(time.perf_counter() - w0, 2)
        times_spent.append(sec)
        row = {**{k: it[k] for k in KEY_FIELDS}, "record": r["record"], "seconds": r["seconds"],
               "status": r["status"], "error": r["error"], **answer_fields(r), "suspicious": False}
        rows[key] = row
        checkpoint(out, d.method, a.variant, rows)
        if row["status"] == "ok":
            print(f"  [{n}/{len(todo)}] {it['crop_id']}: ok, {sec:g} с", flush=True)
        else:
            errors += 1
            print(f"  [{n}/{len(todo)}] {it['crop_id']}: ОШИБКА {row['error']}, {sec:g} с", flush=True)

    n_ok = sum(1 for r in rows.values() if r.get("status") == "ok")
    params = {"kind": "clothing_predictions", "source": "crops_index_ollama", "api_url": a.api_url,
              "num_ctx": OPTIONS["num_ctx"], "num_predict": OPTIONS["num_predict"], "out": str(out),
              "out_flat": str(flat_path_for(out)), "limit": a.limit}
    for run_ in run_lines(f"ollama_{time.strftime('%Y%m%d_%H%M%S')}", time.strftime("%Y-%m-%dT%H:%M:%S"), t0,
                          d.method, a.model, "crop", a.variant, videos, params):
        append_run(out, run_)

    print(f"\nкропов: {len(items)} (запрошено в этом прогоне: {len(todo)}, пропущено заранее: {len(fails)})")
    print(f"ok: {n_ok}, error: {sum(1 for r in rows.values() if r.get('status') not in ('ok', 'skipped'))}, "
          f"из них в этом прогоне: {errors}")
    if times_spent:
        avg = sum(times_spent) / len(times_spent)
        left = len(items) - len(todo) - len(fails)
        print(f"секунд на кроп: среднее {avg:.1f} (первый в прогоне мог включать загрузку модели: "
              f"{times_spent[0]:.1f} с)")
        rest = times_spent[1:] or times_spent
        print(f"оценка на все {len(items)} кропов (без уже готовых): около "
              f"{sum(rest) / len(rest) * max(left, 0) / 60:.1f} мин сверх уже потраченного")
    print(f"всего секунд: {time.perf_counter() - t0:.1f}")
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops-index", nargs="+", required=True)
    ap.add_argument("--crops-root", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="A", choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", default=DEFAULT_URL)
    ap.add_argument("--limit", type=int, default=None, help="только первые N кропов (пробный прогон)")
    ap.add_argument("--timeout", type=float, default=300, help="секунд на один запрос")
    ap.add_argument("--min-crop-side", type=int, default=336)
    ap.add_argument("--min-box-height", type=float, default=0)
    ap.add_argument("--method-name", default=None, help="по умолчанию vlm:<model>")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except ScanError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
