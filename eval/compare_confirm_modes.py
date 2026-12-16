"""Сравнение режимов vlm/confirm_events_ollama.py (direct / before_after / two_step) на эталонных клипах.

    python -m eval.compare_confirm_modes --test-clips kbtu_local/test_clips \
        --modes direct before_after two_step --model qwen3.5:9b-q4_K_M \
        --zones kbtu_local/aray/zones_kbtu.json --out-dir kbtu_local/events_eval/compare_modes

Берёт kbtu_local/test_clips/labels.csv (колонки event_id, event_type=pick_up|put_down, clip, zone_id; клипы
нарезаны ffmpeg ±3 с вокруг событий из gold_events_merged.json), собирает из них один events.json (каждая
строка = событие с needs_vlm=true), и для каждого режима запускает vlm/confirm_events_ollama.py подпроцессом
(тот же Python, отдельный процесс — свежий --out и свой *.raw.jsonl на каждый режим). После прогона сравнивает
vlm_event_type с event_type из labels.csv: точность (pick_up/put_down засчитываются верно только при полном
совпадении; none и unclear — всегда неверно, т.к. все клипы test_clips вырезаны вокруг настоящих pick_up/
put_down) и матрица ошибок (строки — истина, столбцы — pick_up/put_down/none/unclear).

Отчёт (markdown + CSV матрицы по каждому режиму) в --out-dir. Это НЕ запускает Ollama само по себе —
--dry-run печатает команды и оценку времени и останавливается (по умолчанию для before_after/two_step,
которые дороже direct по числу запросов)."""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LABELS = ("pick_up", "put_down")
PRED_COLS = ("pick_up", "put_down", "none", "unclear")
REQUESTS_PER_EVENT = {"direct": 1, "before_after": 2, "two_step": "1-2 (2, если есть контакт)"}


class CompareError(Exception):
    pass


def read_labels(test_clips_dir) -> list:
    """labels.csv -> [{event_id, event_type, clip, zone_id}], только pick_up/put_down."""
    path = Path(test_clips_dir) / "labels.csv"
    if not path.is_file():
        raise CompareError(f"нет файла: {path}")
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("event_type") not in LABELS:
                continue
            rows.append({"event_id": r["event_id"], "event_type": r["event_type"], "clip": r["clip"],
                        "zone_id": (r.get("zone_id") or "").strip() or None})
    if not rows:
        raise CompareError(f"{path}: нет строк pick_up/put_down")
    return rows


def build_synthetic_events(rows: list, video_id: str = "test_clips") -> dict:
    """labels -> документ events.json, который понимает vlm/confirm_events_ollama.py."""
    events = [{"event_id": r["event_id"], "event_type": "pickup_or_put_candidate", "track_id": None,
              "zone_id": r["zone_id"], "t_start": 0.0, "t_end": None, "trigger_score": None, "needs_vlm": True,
              "clip_path": r["clip"], "detected_by": "gold", "vlm_status": "not_checked", "vlm_event_type": None,
              "vlm_description": None, "prompt_variant": None} for r in rows]
    return {"video_id": video_id, "camera_id": "test", "source": "gold", "fps": None, "events": events}


def run_mode(mode: str, events_path, clips_dir, out_path, model: str, frames: int, max_width: int,
             api_url: str, zones, timeout: float) -> dict:
    """Подпроцесс vlm/confirm_events_ollama.py --mode <mode>. -> {returncode, seconds, stdout}."""
    cmd = [sys.executable, "-m", "vlm.confirm_events_ollama", "--events", str(events_path),
           "--clips-dir", str(clips_dir), "--out", str(out_path), "--model", model, "--frames", str(frames),
           "--max-width", str(max_width), "--api-url", api_url, "--mode", mode, "--timeout", str(timeout)]
    if mode == "before_after" and zones:
        cmd += ["--zones", str(zones)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    return {"returncode": r.returncode, "seconds": round(time.perf_counter() - t0, 1),
            "stdout": r.stdout, "stderr": r.stderr}


def load_predictions(out_path) -> dict:
    """{event_id: vlm_event_type (или 'unclear', если not_checked без типа)}."""
    data = json.loads(Path(out_path).read_text(encoding="utf-8"))
    out = {}
    for e in data["events"]:
        out[e["event_id"]] = e.get("vlm_event_type") or "unclear"
    return out


def confusion(rows: list, preds: dict) -> dict:
    """-> {"matrix": {true_label: {pred_col: n}}, "accuracy": float, "n": int, "missing": [event_id]}."""
    matrix = {t: {p: 0 for p in PRED_COLS} for t in LABELS}
    correct = 0
    missing = []
    for r in rows:
        pred = preds.get(r["event_id"])
        if pred is None:
            missing.append(r["event_id"])
            continue
        pred = pred if pred in PRED_COLS else "unclear"
        matrix[r["event_type"]][pred] += 1
        correct += pred == r["event_type"]
    n = len(rows) - len(missing)
    return {"matrix": matrix, "accuracy": (correct / n) if n else None, "n": n, "missing": missing}


def write_report(out_dir: Path, results: dict) -> None:
    """results: {mode: {"confusion": ..., "run": ...}}"""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Сравнение режимов confirm_events_ollama.py на test_clips", ""]
    for mode, res in results.items():
        c = res["confusion"]
        lines.append(f"## {mode}")
        lines.append("")
        if res.get("run"):
            lines.append(f"запросов на событие: {REQUESTS_PER_EVENT.get(mode, '?')}; "
                         f"время прогона: {res['run']['seconds']} с")
            lines.append("")
        lines.append(f"точность (pick_up/put_down верно угаданы): "
                     f"{c['accuracy']*100:.0f}% ({c['n']} клипов)" if c["accuracy"] is not None else "нет данных")
        if c["missing"]:
            lines.append(f"не нашлось в предсказаниях: {', '.join(c['missing'])}")
        lines.append("")
        lines.append("| истина \\ модель | " + " | ".join(PRED_COLS) + " |")
        lines.append("|---" * (len(PRED_COLS) + 1) + "|")
        for t in LABELS:
            lines.append(f"| {t} | " + " | ".join(str(c["matrix"][t][p]) for p in PRED_COLS) + " |")
        lines.append("")
        with open(out_dir / f"confusion_{mode}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["истина"] + list(PRED_COLS))
            for t in LABELS:
                w.writerow([t] + [c["matrix"][t][p] for p in PRED_COLS])
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def estimate_seconds(mode: str, n_clips: int, seconds_per_request: float = 38.0) -> float:
    per_event = {"direct": 1, "before_after": 2, "two_step": 1.5}[mode]  # two_step: половина клипов без контакта
    return n_clips * per_event * seconds_per_request


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-clips", required=True)
    ap.add_argument("--modes", nargs="+", default=list(REQUESTS_PER_EVENT), choices=list(REQUESTS_PER_EVENT))
    ap.add_argument("--model", default="qwen3.5:9b-q4_K_M")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--max-width", type=int, default=896)
    ap.add_argument("--api-url", default="http://localhost:11434/api/chat")
    ap.add_argument("--zones", default=None)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true", help="только команды и оценка времени, Ollama не вызывать")
    a = ap.parse_args(argv)

    try:
        rows = read_labels(a.test_clips)
    except CompareError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "synthetic_events.json"
    events_path.write_text(json.dumps(build_synthetic_events(rows), ensure_ascii=False, indent=2), encoding="utf-8")
    clips_dir = Path(a.test_clips)

    print(f"клипов: {len(rows)} (pick_up: {sum(r['event_type']=='pick_up' for r in rows)}, "
         f"put_down: {sum(r['event_type']=='put_down' for r in rows)})")
    results = {}
    for mode in a.modes:
        out_path = out_dir / f"events_vlm_{mode}.json"
        printable = (f"python -m vlm.confirm_events_ollama --events {events_path} --clips-dir {clips_dir} "
                    f"--out {out_path} --model {a.model} --frames {a.frames} --max-width {a.max_width} "
                    f"--mode {mode}" + (f" --zones {a.zones}" if mode == "before_after" and a.zones else ""))
        est = estimate_seconds(mode, len(rows))
        print(f"\n[{mode}] команда:\n  {printable}\n  оценка времени: ~{est/60:.1f} мин "
             f"({REQUESTS_PER_EVENT[mode]} запрос(ов)/событие)")
        if a.dry_run:
            continue
        run_res = run_mode(mode, events_path, clips_dir, out_path, a.model, a.frames, a.max_width, a.api_url,
                           a.zones, a.timeout)
        if run_res["returncode"] not in (0, 1):
            print(f"[{mode}] ОШИБКА запуска: {run_res['stderr'][-500:]}", file=sys.stderr)
            continue
        preds = load_predictions(out_path)
        results[mode] = {"confusion": confusion(rows, preds), "run": run_res}

    if a.dry_run:
        print("\n--dry-run: Ollama не вызывался, отчёт не пишется")
        return 0
    if not results:
        print("ни один режим не прогнан", file=sys.stderr)
        return 1
    write_report(out_dir, results)
    print(f"\nотчёт: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
