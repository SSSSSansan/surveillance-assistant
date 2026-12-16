"""Тесты vlm/run_predictions_ollama.py: поддельный сервер вместо Ollama (eval.test_scan_video.FakeOllama),
настоящая модель не вызывается. Запуск из корня проекта: python -m eval.test_run_predictions_ollama"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

from eval.test_scan_video import FakeOllama
from vlm import run_predictions_ollama as rpo

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rpo.main(argv)
    return code, out.getvalue() + err.getvalue()


def make_crop(path, color=(200, 30, 30), size=(60, 90)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")


def make_index(tmp, entries):
    idx = tmp / "idx.json"
    idx.write_text(json.dumps(entries), encoding="utf-8")
    return idx


def entry(vid, sn, idx, crop_id, kept=True, box=(0, 0, 60, 90)):
    return {"video_id": vid, "snapshot_id": sn, "person_idx": idx, "crop_id": crop_id, "box": list(box),
            "kept": kept}


def ans(color="red", ctype="hoodie", desc="person in a red hoodie"):
    return json.dumps({"clothing_color": color, "clothing_type": ctype, "description": desc})


def test_transport():
    print("== транспорт: openai-сообщения -> нативный /api/chat ==")
    d = rpo.OllamaDescriber("fake", "http://localhost:11434/api/chat")
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
                                              {"type": "text", "text": "опиши"}]}]
    captured = {}

    def fake_post(url, payload, timeout):
        captured.update(payload=payload, url=url)
        return {"message": {"content": '{"clothing_color": "red", "clothing_type": "hoodie", "description": "x"}'},
                "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5}

    orig = rpo.post_json
    rpo.post_json = fake_post
    try:
        text, meta = d._chat(messages, 256)
    finally:
        rpo.post_json = orig
    p = captured["payload"]
    check("картинка ушла в images без data:-префикса, думание и поток выключены",
          p["messages"][0]["images"] == ["AAAA"] and p["think"] is False and p["stream"] is False, p)
    check("текст собран в content, options фиксированы", p["messages"][0]["content"] == "опиши"
          and p["options"] == rpo.OPTIONS, p["options"])
    check("meta из ответа, finish_reason=stop", meta == {"prompt_tokens": 10, "completion_tokens": 5,
          "finish_reason": "stop", "raw": text} and "clothing_color" in text, meta)

    captured2 = {}
    rpo.post_json = lambda url, payload, timeout: (captured2.update(payload=payload) or
                                                    {"message": {"content": "<think>долго думаю</think>" + ans()},
                                                     "done_reason": "length"})
    try:
        text2, meta2 = d._chat(messages, 256)
    finally:
        rpo.post_json = orig
    check("обрезанный ответ -> finish_reason=length", meta2["finish_reason"] == "length")
    check("размышление вырезано из текста", "думаю" not in text2 and "clothing_color" in text2, text2)

    fewshot_msgs = [{"role": "user", "content": [{"type": "text", "text": "пример"}]},
                    {"role": "assistant", "content": ans("blue", "coat")}]
    rpo.post_json = lambda url, payload, timeout: (captured.update(fs=payload) or
                                                    {"message": {"content": ans()}, "done_reason": "stop"})
    try:
        d._chat(fewshot_msgs, 256)
    finally:
        rpo.post_json = orig
    check("ассистент few-shot передан текстом, без images",
          captured["fs"]["messages"][1] == {"role": "assistant", "content": ans("blue", "coat")}
          and "images" not in captured["fs"]["messages"][0], captured["fs"]["messages"])


def test_run(tmp):
    print("== прогон на синтетических кропах ==")
    root = tmp / "root"
    make_crop(root / "full" / "sn_0000_p00.jpg")
    make_crop(root / "full" / "sn_0000_p01.jpg")
    make_crop(root / "full" / "sn_0001_p00.jpg")
    entries = [entry("v1", "sn_0000", 0, "sn_0000_p00"), entry("v1", "sn_0000", 1, "sn_0000_p01"),
               entry("v1", "sn_0001", 0, "sn_0001_p00"), entry("v1", "sn_0001", 1, "sn_0001_p01", kept=False),
               entry("v1", "sn_0002", 0, "sn_0002_p00")]  # sn_0002_p00: kept, но файла нет -> fail
    idx = make_index(tmp, entries)
    out = tmp / "kbtu_local" / "vlm_local" / "out.jsonl"

    def base_argv(out_path):
        return ["--crops-index", str(idx), "--crops-root", str(root), "--model", "fake-model",
                "--out", str(out_path), "--min-crop-side", "32"]

    with FakeOllama(lambda p: ans(), capabilities=("completion",)) as srv:
        code, text = run(base_argv(out) + ["--api-url", srv.url])
        check("без vision: остановка до запросов", code == 2 and "vision" in text and not srv.requests, text)

    bad = rpo.ROOT_RPO / "results" / "test_rpo_bad_out.jsonl"  # внутри репозитория, но не kbtu_*/
    try:
        with FakeOllama(lambda p: ans()) as srv:
            code, text = run(base_argv(bad) + ["--api-url", srv.url])
            check("--out вне kbtu_*/ отклонён", code == 2 and "kbtu_" in text, text)
    finally:
        bad.unlink(missing_ok=True)

    replies = [ans("red", "hoodie"), "мусор без JSON", ans("blue", "coat")]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code, text = run(base_argv(out) + ["--api-url", srv.url])
        check("3 запрошенных (не kept и файл-не-найден не запрашивались), 1 ошибка",
              code == 1 and len(srv.requests) == 3 and "ok: 2" in text, text)
    rows = {(json.loads(l)["video_id"], json.loads(l)["snapshot_id"], json.loads(l)["person_idx"]): json.loads(l)
            for l in out.read_text(encoding="utf-8").splitlines()}
    check("не kept кроп не попал в вывод", ("v1", "sn_0001", 1) not in rows, rows.keys())
    check("отсутствующий файл помечен как skipped, без запроса к модели",
          rows[("v1", "sn_0002", 0)]["status"] == "skipped" and "not found" in rows[("v1", "sn_0002", 0)]["error"], rows)
    check("успешные записи содержат разобранный цвет", rows[("v1", "sn_0000", 0)]["record"]["color"] == "red"
          and rows[("v1", "sn_0001", 0)]["record"]["color"] == "blue", rows)
    flat = rpo.flat_path_for(out)
    check("flat-файл создан рядом, с теми же ключами", flat.is_file()
          and len(flat.read_text(encoding="utf-8").splitlines()) == len(rows), flat)

    with FakeOllama(lambda p: ans("green", "coat")) as srv:
        code, text = run(base_argv(out) + ["--api-url", srv.url])
        check("возобновление: запрошен только ранее ошибочный кроп", code == 0 and len(srv.requests) == 1
              and "уже готово: 2" in text, text)
    rows2 = {(json.loads(l)["video_id"], json.loads(l)["snapshot_id"], json.loads(l)["person_idx"]): json.loads(l)
             for l in out.read_text(encoding="utf-8").splitlines()}
    check("нет дублей строк после повторного прогона", len(rows2) == 4, rows2)
    check("исправленный кроп теперь ok", rows2[("v1", "sn_0000", 1)]["status"] == "ok"
          and rows2[("v1", "sn_0000", 1)]["record"]["color"] == "green", rows2)

    with FakeOllama(lambda p: ans()) as srv:
        code, text = run(base_argv(tmp / "kbtu_local" / "lim.jsonl") + ["--api-url", srv.url, "--limit", "1"])
        check("--limit 1: только один запрос", code == 0 and len(srv.requests) == 1, text)


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_transport()
        test_run(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
