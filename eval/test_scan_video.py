"""Тесты vlm/scan_video.py на синтетическом видео (ffmpeg lavfi) и поддельном сервере вместо Ollama.
Настоящая модель не вызывается. Запуск из корня проекта: python -m eval.test_scan_video"""
import base64
import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from eval.fake_vlm_server import FakeVlmServer
from vlm import scan_video as sv

FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


class FakeOllama(FakeVlmServer):
    """Тот же FakeVlmServer, но отвечает в нативном формате Ollama: /api/show и /api/chat."""

    def __init__(self, handler, capabilities=("completion", "vision")):
        super().__init__(handler)
        outer = self

        class H(self._srv.RequestHandlerClass):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/api/show":
                    body = {"capabilities": list(capabilities)}
                else:
                    outer.requests.append(payload)
                    text = outer.handler(payload)
                    if text is None:
                        self.send_response(500)
                        self.end_headers()
                        return
                    done = "stop"
                    if isinstance(text, dict):
                        text, done = text["content"], text["finish_reason"]
                    body = {"message": {"role": "assistant", "content": text}, "done_reason": done,
                            "prompt_eval_count": 1000, "eval_count": 50}
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._srv.RequestHandlerClass = H
        self.url = f"http://127.0.0.1:{self._srv.server_port}/api/chat"


def ev(t, etype="enter", desc="person in a red hoodie", color="red", ctype="hoodie", **kw):
    return {"t": t, "event_type": etype, "actor_desc": desc, "clothing_color": color, "clothing_type": ctype,
            "object_desc": "", "note": "", **kw}


def answer(*events):
    return json.dumps({"events": list(events)})


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = sv.main(argv)
    return code, out.getvalue() + err.getvalue()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def test_parse():
    print("== разбор ответа ==")
    good, err = sv.parse_answer('вот ответ {не json} ```json\n' + answer(ev(1)) + '\n``` конец', 20)
    check("текст и мусор вокруг JSON не мешают", err is None and len(good) == 1, err)
    check("мусор без JSON -> ошибка", sv.parse_answer("sorry, I cannot", 20)[0] is None)
    check("обрезанный JSON -> ошибка, внутренний объект не берётся",
          sv.parse_answer('{"events": [' + json.dumps(ev(1)) + ', {"t":', 20)[0] is None)
    check("пустой список событий это ok", sv.parse_answer('{"events": []}', 20) == ([], None))
    th, err = sv.parse_answer('<think>{"events": []}</think>' + answer(ev(2)), 20)
    check("размышление вырезается до разбора", err is None and len(th) == 1, th)
    check("незакрытое размышление не разбирается", sv.parse_answer("<think>" + answer(ev(2)), 20)[0] is None)
    odd, _ = sv.parse_answer(answer(ev(99, etype="dance", color="navy", ctype="blazer")), 20)
    check("словарь и границы окна", odd[0]["event_type"] == "other" and odd[0]["clothing_color"] == "blue"
          and odd[0]["clothing_type"] == "jacket" and odd[0]["t"] == 20 and "вне окна" in odd[0]["note"], odd)
    check("только негодные события -> ошибка", sv.parse_answer('{"events": [{"event_type": "enter"}]}', 20)[0] is None)


def row(t, clip="c1", **kw):
    base = {"clip": clip, "t_start": t, "t_end": t, "event_type": "enter", "actor_desc": "person in a red hoodie",
            "clothing_color": "red", "clothing_type": "hoodie", "object_desc": "", "vlm_note": ""}
    base.update(kw)
    return base


def test_merge():
    print("== склейка дублей ==")
    m = sv.merge_events([row(19), row(21, actor_desc="man wearing red hoodie")])
    check("дубль через границу окна слит", len(m) == 1 and (m[0]["t_start"], m[0]["t_end"]) == (19, 21), m)
    check("дальше 3 секунд не сливается", len(sv.merge_events([row(1), row(4.5)])) == 2)
    check("другой цвет не сливается",
          len(sv.merge_events([row(1), row(2, actor_desc="person in a blue hoodie", clothing_color="blue")])) == 2)
    check("другой тип события не сливается", len(sv.merge_events([row(1), row(2, event_type="exit")])) == 2)
    check("другой клип не сливается", len(sv.merge_events([row(1), row(2, clip="c2")])) == 2)
    check("разные предметы не сливаются",
          len(sv.merge_events([row(1, object_desc="phone"), row(2, object_desc="bag")])) == 2)


def test_guards(tmp):
    print("== защита: адрес, папки, ffmpeg ==")
    for url in ("http://example.com:11434/api/chat", "https://localhost/api/chat", "http://localhost:11434/v1/chat/completions"):
        code, out = run(["--clip", "x.mp4", "--out-dir", str(tmp / "o"), "--api-url", url])
        check(f"адрес отклонён: {url}", code == 2, out)
    code, out = run(["--clip", "x.mp4", "--out-dir", str(sv.ROOT / "results" / "scan")])
    check("--out-dir в репозитории вне kbtu_*/ отклонён", code == 2 and "kbtu_" in out, out)
    which = sv.shutil.which
    sv.shutil.which = lambda name: None
    try:
        clip = tmp / "stub.mp4"
        clip.write_bytes(b"x")
        code, out = run(["--clip", str(clip), "--out-dir", str(tmp / "o")])
    finally:
        sv.shutil.which = which
    check("без ffmpeg понятная ошибка", code == 2 and "brew install ffmpeg" in out, out)


def test_run(tmp):
    print("== прогон на синтетическом видео ==")
    clip = tmp / "clip1.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=10:duration=7",
                    "-pix_fmt", "yuv420p", "-y", str(clip)], check=True)
    check("окна: 7 с по 3 с -> 3 окна, в последнем 1 кадр",
          [w[3] for w in sv.plan_windows(sv.video_duration(clip), 3, 1)] == [3, 3, 1])
    out_dir = tmp / "scan"
    argv = ["--clip", str(clip), "--out-dir", str(out_dir), "--window", "3", "--fps", "1", "--max-width", "320",
            "--model", "fake-model"]

    with FakeOllama(lambda p: answer(), capabilities=("completion",)) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("модель без vision: остановка до запросов", code == 2 and "vision" in out and not srv.requests, out)

    replies = [answer(ev(2)), "Sure! " + answer(ev(0)) + " hope it helps", "~~~ garbage ~~~"]
    with FakeOllama(lambda p: replies.pop(0)) as srv:
        code, out = run(argv + ["--api-url", srv.url, "--limit-windows", "1"])
        check("--limit-windows 1: один запрос и время на окно", code == 0 and len(srv.requests) == 1
              and "на одно окно" in out, out)
        code, out = run(argv + ["--api-url", srv.url])
        check("плохой ответ не роняет прогон", code == 1 and len(srv.requests) == 3 and "окон с ошибкой: 1" in out, out)
        p = srv.requests[0]
        imgs = p["messages"][0]["images"]
        check("запрос: 3 картинки JPEG, num_ctx и параметры, think и stream выключены",
              len(imgs) == 3 and base64.b64decode(imgs[0])[:2] == b"\xff\xd8" and p["think"] is False
              and p["stream"] is False and p["options"]["num_ctx"] == 16384 and p["options"]["temperature"] == 0
              and p["options"]["presence_penalty"] == 0 and p["options"]["top_k"] == 20, p["options"])
    frames = sorted((out_dir / "frames" / "clip1" / "w000").glob("*.jpg"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0",
                            str(frames[0])], capture_output=True, text=True).stdout.strip()
    check("кадры лежат по клипам и окнам, ширина уменьшена", len(frames) == 3 and probe.startswith("320"), probe)
    recs = [json.loads(x) for x in (out_dir / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    check("raw.jsonl: по строке на окно, ошибочное помечено", [r["status"] for r in recs] == ["ok", "ok", "error"]
          and recs[2]["raw_response"] == "~~~ garbage ~~~", [r["status"] for r in recs])
    cols, rows = read_csv(out_dir / "events_draft.csv")
    check("колонки CSV и BOM", cols == sv.CSV_COLUMNS
          and (out_dir / "events_draft.csv").read_bytes().startswith(b"\xef\xbb\xbf"), cols)
    check("время = начало окна + t, дубль соседних окон слит", len(rows) == 1 and rows[0]["event_id"] == "ev_001"
          and (rows[0]["t_start"], rows[0]["t_end"], rows[0]["clip"]) == ("2.0", "3.0", "clip1")
          and rows[0]["verdict"] == "" and rows[0]["zone_id"] == "", rows)

    with (out_dir / "raw.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"обрыв записи')
    with FakeOllama(lambda p: answer(ev(0, etype="exit"))) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("возобновление: запрошено только окно с ошибкой", code == 0 and len(srv.requests) == 1, out)
    _, rows = read_csv(out_dir / "events_draft.csv")
    check("черновик дополнен", [r["event_type"] for r in rows] == ["enter", "exit"] and rows[1]["t_start"] == "6.0", rows)

    draft = out_dir / "events_draft.csv"
    cols, rows = read_csv(draft)
    rows[0]["verdict"] = "ok"
    with draft.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    before = draft.read_bytes()
    with FakeOllama(lambda p: answer()) as srv:
        code, out = run(argv + ["--api-url", srv.url])
        check("проверенная таблица не перезаписывается", draft.read_bytes() == before and not srv.requests
              and (out_dir / "events_draft.new.csv").is_file(), out)

    with FakeOllama(lambda p: {"content": answer(ev(0)), "finish_reason": "length"}) as srv:
        code, out = run(["--clip", str(clip), "--out-dir", str(tmp / "cut"), "--window", "10", "--model", "fake-model",
                         "--api-url", srv.url])
        check("обрезанный ответ -> status=error", code == 1 and "обрезан" in out, out)
    with FakeOllama(lambda p: None) as srv:
        code, out = run(["--clip", str(clip), "--out-dir", str(tmp / "http"), "--window", "10", "--model", "fake-model",
                         "--api-url", srv.url])
        check("HTTP 500 не роняет прогон", code == 1 and "HTTP 500" in out, out)


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        test_parse()
        test_merge()
        test_guards(tmp)
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            test_run(tmp)
        else:
            print("ПРОПУСК прогона на видео: нет ffmpeg (brew install ffmpeg)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"ИТОГО провалов: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
