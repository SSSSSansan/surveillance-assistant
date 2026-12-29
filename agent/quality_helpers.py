"""Расчёты для «Quality» и «Method comparison» (T29 п.7-8 и T26). Без Streamlit и без базы: читает эталон и
результаты прогонов из файлов репозитория и считает метрики теми же правилами, что eval/score_methods.py
(большинство голосов, ничья = поле не оценивается, кропы few-shot исключены, «не видно» пропускается).

Откуда что берётся (всё относительно корня проекта):
    эталон людей     eval/gold_real/gold_people_*.csv          (по файлу на разметчика)
    эталон кадров    eval/gold/gold_frames_*.csv
    одежда, методы   server_runs2/flat/pred_clothing_*.jsonl и results/*.jsonl (CV-методы Арай)
    счёт людей, VLM  server_runs2/count_*.jsonl
Чего тут нет: YOLO-строки счёта (нужен frames_index.json, его нет в репозитории) и ничего «выдуманного»:
нет файлов - пустой результат, страница пишет «no data».
Метрики считает eval/metrics.py (чистый Python, без sklearn)."""
from __future__ import annotations

import glob
import html
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from eval import metrics
from eval import score_methods as sm

ROOT = Path(__file__).resolve().parents[1]
GOLD_PEOPLE = "eval/gold_real/gold_people_*.csv"
GOLD_FRAMES = "eval/gold/gold_frames_*.csv"
FEWSHOT = "eval/gold_real/fewshot_examples.json"
CLOTHING_PRED = ["server_runs2/flat/pred_clothing_*.jsonl", "results/*.jsonl"]
COUNT_PRED = "server_runs2/count_*.jsonl"
VLM_META = "vlm/snapshots_vlm.json"

_NAME = re.compile(r"^(?:pred_clothing_)?(?P<model>.+?)_(?P<mode>R\d)_(?P<variant>[A-Z])(?P<rep>_repeat\d+)?$")
_CV_NAME = re.compile(r"^(?P<model>[a-z0-9]+)__(?P<mode>crop)__(?P<variant>[A-Z])$")


def _p(root, pattern):
    return str(Path(root) / pattern)


def parse_name(stem):
    """'pred_clothing_qwen3-vl-8b-awq_R1_A' -> (model, mode, variant, is_repeat); None if it is not a run file."""
    m = _NAME.match(stem) or _CV_NAME.match(stem)
    if not m:
        return None
    d = m.groupdict()
    return d["model"], d["mode"], d["variant"], bool(d.get("rep"))


def macro_f1_gold(gold, pred):
    """Macro-F1 over the classes present in the gold labels only: the same as sklearn f1_score(labels=sorted(set(gold)))
    that eval/score_methods.py uses (a class that only the model invents does not enter the average)."""
    f = metrics.f1_per_class(gold, pred)
    keep = [f[c] for c in set(gold) if c in f]
    return sum(keep) / len(keep) if keep else float("nan")


def _ci(acc, n):
    """Half-width of the 95% interval for a share (normal approximation)."""
    return 1.96 * math.sqrt(acc * (1 - acc) / n) if n else float("nan")


def chat_method(root=ROOT):
    """Which method the chat uses now. This is an inference, not a stored fact: the model name from
    vlm/snapshots_vlm.json (the file loaded into the database) and the default prompt variant of agent.tools."""
    model, variant = None, "A"
    try:
        model = json.loads(Path(_p(root, VLM_META)).read_text(encoding="utf-8")).get("vlm_model")
    except (OSError, ValueError):
        pass
    try:
        from agent.tools import DEFAULT_VLM_VARIANT
        variant = DEFAULT_VLM_VARIANT
    except Exception:  # noqa: BLE001
        pass
    return {"model": model, "mode": "R1", "variant": variant}


def is_chat(row, chat):
    return bool(chat.get("model")) and row["mode"] == chat["mode"] and row["variant"] == chat["variant"] \
        and row["model"].startswith(str(chat["model"]))


def load_gold(root=ROOT, video_id=None):
    if not glob.glob(_p(root, GOLD_PEOPLE)):
        return {}, 0, 0, set()  # no gold files: «no data», not a crash
    gold, conflicts, n_obj = sm.load_gold_people(_p(root, GOLD_PEOPLE))
    fs = Path(_p(root, FEWSHOT))
    excl = sm.load_exclude(str(fs)) if fs.exists() else set()
    gold = {k: v for k, v in gold.items() if k not in excl and (video_id is None or k[0] == video_id)}
    return gold, conflicts, n_obj, excl


def clothing_rows(root=ROOT, video_id=None):
    """-> (rows, info). Одна строка на метод (повторные прогоны _repeat не считаются)."""
    gold, conflicts, n_obj, excl = load_gold(root, video_id)
    info = {"objects": n_obj, "usable": len(gold), "conflicts": conflicts, "excluded_fewshot": len(excl)}
    rows = []
    files = sorted({f for pat in CLOTHING_PRED for f in glob.glob(_p(root, pat))})
    for pth in files:
        stem = Path(pth).stem
        if stem.endswith(".runs"):
            continue
        parsed = parse_name(stem)
        if not parsed or parsed[3]:
            continue
        model, mode, variant, _ = parsed
        preds = sm.load_preds(pth)
        pairs = [(g, {**preds[k], "color": preds[k].get("color") or "unknown", "type": preds[k].get("type") or "unknown"})
                 for k, g in gold.items() if k in preds]
        if not pairs:
            continue
        gc = [g["color"] for g, _ in pairs]
        pc = [p["color"] for _, p in pairs]
        n = len(pairs)
        acc = metrics.accuracy(gc, pc)
        row = {"method": stem.replace("pred_clothing_", ""), "model": model, "mode": mode, "variant": variant, "n": n,
               "accuracy": acc, "ci": _ci(acc, n), "macro_f1": macro_f1_gold(gc, pc),
               "top2": sum(g["color"] in (p["color"], p.get("color_2")) for g, p in pairs) / n,
               "unknown": sum(c == "unknown" for c in pc) / n,
               "black_pred": sum(c == "black" for c in pc) / n, "black_gold": sum(c == "black" for c in gc) / n}
        tg = [(g["type"], p["type"]) for g, p in pairs if g.get("type")]
        if tg and not set(t for _, t in tg) <= {"unknown"}:
            row["type_accuracy"] = metrics.accuracy([a for a, _ in tg], [b for _, b in tg])
            row["type_macro_f1"] = macro_f1_gold([a for a, _ in tg], [b for _, b in tg])
        secs = [p["sec"] for _, p in pairs if p.get("sec") is not None]
        row["sec"] = sum(secs) / len(secs) if secs else None
        for bname, _, _ in sm.BUCKETS:
            sub = [(g, p) for g, p in pairs if sm.bucket(p.get("box_h")) == bname]
            row["h_" + bname] = (sum(g["color"] == p["color"] for g, p in sub) / len(sub), len(sub)) if sub else None
        rows.append(row)
    rows.sort(key=lambda r: -r["accuracy"])
    return rows, info


def agreement_rows(root=ROOT):
    excl = sm.load_exclude(_p(root, FEWSHOT)) if Path(_p(root, FEWSHOT)).exists() else set()
    try:
        return sm.labeler_agreement(_p(root, GOLD_PEOPLE), excl)
    except (OSError, KeyError, ValueError):
        return []


def frame_gold(root=ROOT, video_id=None):
    """{(video_id, snapshot_id): lower median of labelers' counts} - the same rule as score_methods count."""
    raw = defaultdict(list)
    for f in sorted(glob.glob(_p(root, GOLD_FRAMES))):
        for r in sm.csv.DictReader(open(f, newline="", encoding="utf-8-sig")):
            if str(r.get("true_people_count", "")).strip() == "":
                continue
            if video_id is None or r["video_id"] == video_id:
                raw[(r["video_id"], str(r["snapshot_id"]).strip())].append(int(r["true_people_count"]))
    return {k: sorted(v)[(len(v) - 1) // 2] for k, v in raw.items()}, {k: len(v) for k, v in raw.items()}


def count_rows(root=ROOT, video_id=None):
    truth, nlab = frame_gold(root, video_id)
    rows = []
    for pth in sorted(glob.glob(_p(root, COUNT_PRED))):
        stem = Path(pth).stem
        parsed = parse_name(stem.replace("count_", "", 1) + "_A")  # count files have no prompt variant
        if not parsed or "_rep" in stem:
            continue
        used, skipped = {}, 0
        for line in open(pth, encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") != "ok" or r.get("suspicious") or r.get("people_count") is None:
                skipped += 1
                continue
            used[(r["video_id"], str(r["snapshot_id"]).strip())] = int(r["people_count"])
        ks = [k for k in truth if k in used]
        if not ks:
            continue
        m = metrics.count_metrics([truth[k] for k in ks], [used[k] for k in ks])
        rows.append({"method": stem.replace("count_", "", 1), "model": parsed[0], "mode": parsed[1], "n": len(ks),
                     "skipped": skipped, "mae": m["mae"], "exact": m["exact"], "under": m["under"], "over": m["over"],
                     "bias": m["bias"]})
    rows.sort(key=lambda r: r["mae"])
    return rows, {"frames": len(truth), "two_labelers_only": sum(1 for v in nlab.values() if v < 3)}


# ---------- итоговая таблица (results/final_table.md) ----------
_FINAL_NUM = re.compile(r"([\d.]+) % \[([\d.]+); ([\d.]+)\]")
QUICK_NAME, DEEP_NAME = "SigLIP separate", "Qwen3.5-9B"       # методы режимов Quick и Deep по умолчанию (agent/config.py)


def final_rows(root=ROOT):
    """Строки раздела «MEVA test» итоговой таблицы: точность по цвету и типу с интервалами, проценты. Нет файла: []."""
    path = Path(root) / "results" / "final_table.md"
    if not path.exists():
        return []
    part = path.read_text(encoding="utf-8").partition("## MEVA test")[2].partition("\n## ")[0]
    out = []
    for line in part.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        color, typ = (_FINAL_NUM.fullmatch(cells[i]) if len(cells) >= 5 else None for i in (1, 3))
        if not color or not typ:
            continue
        name = cells[0].replace("каскад 20 %: ", "Cascade 20%: ")
        if name.startswith(DEEP_NAME):
            name = DEEP_NAME
        out.append({"method": name, "color": tuple(map(float, color.groups())), "n_color": int(cells[2]),
                    "type": tuple(map(float, typ.groups())), "n_type": int(cells[4]),
                    "mode": {QUICK_NAME: "Quick", DEEP_NAME: "Deep"}.get(name)})
    return sorted(out, key=lambda r: -r["color"][0])


def final_bars_html(rows, key):
    """Горизонтальные полосы 0–100 % с интервалом. Методы, которые работают в чате, выделены цветом и подписаны."""
    out = []
    for r in rows:
        v, lo, hi = r[key]
        tag = f' <span class="chatmark">{r["mode"]}</span>' if r["mode"] else ""
        out.append(f'<div class="fb{" on" if r["mode"] else ""}" title="{html.escape(r["method"])}: {v:g}% '
                   f'(95% interval {lo:g}–{hi:g}%), n={r["n_" + key]}"><span class="fb-n">{html.escape(r["method"])}{tag}</span>'
                   f'<span class="fb-t"><i style="width:{v:g}%"></i><s style="left:{lo:g}%;width:{hi - lo:g}%"></s></span>'
                   f'<b>{v:.1f}%</b></div>')
    return "".join(out)


_FAMILY = {"qwen3.5-4b-awq": "Qwen3.5-4B", "qwen3-vl-8b-awq": "Qwen3-VL-8B", "qwen3-vl-4b-awq": "Qwen3-VL-4B",
           "gemma3-4b-w4a16": "Gemma 3 4B", "siglip": "SigLIP without training", "hist": "Color histogram"}


def nice_method(name):
    """qwen3.5-4b-awq_R1_A -> «Qwen3.5-4B · prompt A», ..._R2 -> «Qwen3-VL-8B · mode R2». Незнакомое имя без изменений."""
    for raw, nice in _FAMILY.items():
        if name.startswith(raw + "_"):
            tail = [x for x in name[len(raw):].split("_") if x and x not in ("R1", "crop")]
            if not tail:
                return nice
            word = "mode" if tail[0].startswith("R") else "prompt" if raw not in ("siglip", "hist") else "variant"
            return f"{nice} · {word} {' '.join(tail)}"
    return name


# ---------- отображение ----------
CLOTHING_COLS = [  # (key, header, kind, fmt)  kind: max / min / target / None
    ("accuracy", "Color acc.", "max", "{:.3f}"), ("ci", "±95%", None, "{:.3f}"), ("macro_f1", "Macro-F1", "max", "{:.3f}"),
    ("top2", "Top-2", "max", "{:.3f}"), ("unknown", "Unknown", "min", "{:.3f}"),
    ("type_accuracy", "Type acc.", "max", "{:.3f}"), ("sec", "s/crop", "min", "{:.2f}"),
    ("h_<80", "<80 px", "max", None), ("h_80-150", "80-150 px", "max", None), ("h_>150", ">150 px", "max", None)]
COUNT_COLS = [("mae", "MAE", "min", "{:.2f}"), ("exact", "Exact", "max", "{:.0%}"), ("under", "Under", None, "{:.0%}"),
              ("over", "Over", None, "{:.0%}"), ("bias", "Bias", "abs", "{:+.2f}"), ("n", "Frames", None, "{:d}"),
              ("skipped", "Skipped", None, "{:d}")]


def _val(row, key):
    v = row.get(key)
    return v[0] if isinstance(v, tuple) else v


def _cell(row, key, fmt):
    v = row.get(key)
    if v is None:
        return "-"
    if isinstance(v, tuple):
        return f"{v[0]:.3f} (n={v[1]})"
    return fmt.format(v) if fmt else str(v)


def best_values(rows, cols):
    """{key: best value among rows} for the columns that have a direction. Ties give several 'best' rows."""
    out = {}
    for key, _, kind, _f in cols:
        vals = [x for x in (_val(r, key) for r in rows) if isinstance(x, (int, float)) and x == x]
        if vals and kind:
            out[key] = max(vals) if kind == "max" else min(abs(v) if kind == "abs" else v for v in vals)
    return out


def table_html(rows, cols, chat=None, chat_pred=None):
    """Plain HTML table; the best value in each column is bold and green; the chat's current method has a mark."""
    best = best_values(rows, cols)
    kinds = {k: kind for k, _, kind, _f in cols}
    head = "".join(f"<th>{html.escape(h)}</th>" for _, h, _, _f in cols)
    body = []
    for r in rows:
        tds = []
        for key, _, _, fmt in cols:
            v = _val(r, key)
            good = key in best and isinstance(v, (int, float)) and v == v and \
                (abs(v) if kinds[key] == "abs" else v) == best[key]
            tds.append(f'<td class="{"best" if good else ""}">{html.escape(_cell(r, key, fmt))}</td>')
        mark = ' <span class="chatmark">snapshots</span>' if chat_pred and chat_pred(r) else ""
        body.append(f'<tr><td class="mname">{html.escape(nice_method(r["method"]))}{mark}</td>{"".join(tds)}</tr>')
    return (f'<table class="qtable"><thead><tr><th>Method</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>')


QUALITY_CSS = """<style>
.qtable{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
.qtable th,.qtable td{padding:.5rem .7rem;border:0;border-bottom:1px solid var(--border);text-align:right}
.qtable th{color:var(--muted);font-weight:500}
.qtable th:first-child,.qtable td.mname{text-align:left}
.qtable td.best{font-weight:700;color:#1b7f3b;background:rgba(27,127,59,.10)}
.chatmark{background:var(--primary);color:#fff;border-radius:999px;padding:1px 9px;font-size:.72rem;font-weight:600;margin-left:.3rem}
.fb{display:grid;grid-template-columns:1fr auto;align-items:center;gap:5px 14px;padding:7px 0;font-size:.9rem}
.fb-n{color:var(--muted)}.fb.on .fb-n{color:var(--text);font-weight:600}.fb b{text-align:right;font-weight:600}
.fb-t{grid-column:1/-1;grid-row:2;position:relative;height:12px;border-radius:0 4px 4px 0;background:var(--soft)}
.fb-t i{position:absolute;inset:0 auto 0 0;border-radius:0 4px 4px 0;background:#A9C6F5}.fb.on .fb-t i{background:var(--primary)}
.fb-t s{position:absolute;top:5px;height:2px;background:var(--text);opacity:.55}
@media (prefers-color-scheme: dark){.qtable td.best{color:#4cc27a;background:rgba(76,194,122,.12)}}
</style>"""

NO_WINNER_NOTE = ("Green = best value in the column. This is not a verdict: with n≈300 crops the 95% interval of "
                  "accuracy is about ±4-5 points and the top rows differ by less (see docs/stage3_vlm_results.md, 6.4).")


def quality_markdown(clothing, info, agree, counts, chat=None):
    """Markdown for the report export (items 7-8)."""
    L = ["## Quality", ""]
    if not clothing and not counts:
        return "\n".join(L + ["no data (gold labels or benchmark files not found)", ""])
    L.append(f"Gold: {info.get('usable', 0)} usable crops of {info.get('objects', 0)}, "
             f"{info.get('conflicts', 0)} disputed colours, {info.get('excluded_fewshot', 0)} few-shot crops excluded.")
    L.append("")
    if clothing:
        L += ["| Method | n | Color acc. | ±95% | Macro-F1 | Top-2 | Unknown | Type acc. | s/crop |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in clothing:
            tag = " (chat)" if chat and is_chat(r, chat) else ""
            L.append(f"| {r['method']}{tag} | {r['n']} | {r['accuracy']:.3f} | {r['ci']:.3f} | {r['macro_f1']:.3f} | "
                     f"{r['top2']:.3f} | {r['unknown']:.3f} | {_cell(r, 'type_accuracy', '{:.3f}')} | "
                     f"{_cell(r, 'sec', '{:.2f}')} |")
        L.append("")
    if counts:
        L += ["People count against the human count:", "", "| Method | Frames | MAE | Exact | Under | Over | Bias |",
              "|---|---|---|---|---|---|---|"]
        for r in counts:
            L.append(f"| {r['method']} | {r['n']} | {r['mae']:.2f} | {r['exact']:.0%} | {r['under']:.0%} | "
                     f"{r['over']:.0%} | {r['bias']:+.2f} |")
        L.append("")
    if agree:
        L += ["Labeler agreement (shared objects):", "", "| Pair | Field | n | Agree | Cohen's kappa |", "|---|---|---|---|---|"]
        L += [f"| {x['pair']} | {x['field']} | {x['n']} | {x['agree']:.1%} | {x['kappa']:.3f} |" for x in agree]
        L.append("")
    L.append(NO_WINNER_NOTE)
    return "\n".join(L) + "\n"
