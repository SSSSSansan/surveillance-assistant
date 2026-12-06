"""T55. Каскад «простое — классификатору, сложное — VLM» и кривая «доля в VLM — точность — секунды».

    python -m eval.cascade --preds <classifier_preds.csv> --vlm-preds <flat VLM jsonl> \
        --gold eval/results/consensus/people_consensus.csv --dataset meva --out-dir eval/results/cascade_meva \
        [--thresholds 0.5,0.7,0.8,0.9,0.95] [--exclude-file eval/gold_real/fewshot_examples.json] [--dry-run]

ВХОД 1. Предсказания классификатора, CSV-контракт (колонки; если у Арай другое, переименуй через --rename):
  crop_id, video_id, dataset, color_pred, color_conf, type_pred, type_conf, gender_pred, gender_conf,
  ms_per_crop, flags_edge, flags_overlap, flags_small
  crop_id вида sn_0000_p00 (snapshot и номер человека берутся из него; колонки snapshot_id, person_idx главнее, если есть).
  conf в 0..1, флаги 0/1 (край кадра / перекрыт рамкой с IoU > 0.3 / низкий box_h). ms_per_crop = мс на один кроп.
  Нужны: crop_id, video_id, color_pred, color_conf, type_pred, type_conf, ms_per_crop, флаги (или --no-flags).
  --rename 'color_pred=pred_color,ms_per_crop=ms' — «наше_имя=имя_в_файле_Арай».
ВХОД 2. Предсказания VLM победителя: плоский jsonl vlm/run_predictions.py (color, type, sec, status).
ВХОД 3. Эталон: people_consensus.csv из eval.consensus (--dataset meva|kbtu), few-shot кропы можно убрать --exclude-file.
Считаем только на кропах, которые есть сразу в эталоне, у классификатора и у VLM (сколько выпало — в отчёте).
Классификатор ходит по ВСЕМ кропам (уверенность нужна для маршрутизации), VLM — только по маршрутизированным.

Маршрутизатор: кроп идёт в VLM, если уверенность ниже порога ИЛИ стоит любой из выбранных флагов (--flags edge,overlap,small).
Уверенность кропа = min(color_conf, type_conf) (--conf-mode color|type|mean меняет правило).
Для каждого из порогов (по умолчанию 5) и для границ считаем: долю в VLM, accuracy и macro-F1 цвета и типа
(интервал Уилсона), секунды на кроп и часы на 48 ч видео. Границы: «всё в VLM», «всё классификатору»,
«случайные N % в VLM» (N = доля каскада на том же пороге; усреднение по --seeds случайных выборок, чтобы было видно,
лучше ли маршрутизатор случайного выбора). Отдельно: «только флаги» (порог 0) и «только уверенность» (без флагов).
Секунды: t_cls = среднее ms_per_crop, t_vlm = среднее sec VLM на тех же кропах (замер при --parallel запросах сразу).
Кроп стоит t_cls + доля × t_vlm; нижняя граница делит t_vlm на --parallel, верхняя — нет (как диапазон 2.8–5.5 ч плана).
Часы на 48 ч = секунды × --crops-48h (по умолчанию 11500: оценка из плана v1, НЕ замер).
Выход в --out-dir: cascade_curve.csv, cascade_report.md, cascade_curve.png (только кривые, без кадров и лиц).
--dry-run: проверяет вход и печатает размеры, ничего не пишет. Код не знает внутренностей классификатора: только файл-контракт.
"""
import argparse
import csv
import json
import random
import re
import statistics
from pathlib import Path

from eval import metrics as M
from eval.bench_common import md_table
from eval.score_consensus import load_gold
from eval.score_methods import load_exclude, load_preds

REQUIRED = ("crop_id", "video_id", "color_pred", "color_conf", "type_pred", "type_conf", "ms_per_crop")
FLAG_COLS = {"edge": "flags_edge", "overlap": "flags_overlap", "small": "flags_small"}
# в индексе кропов Арай (cv/crop_people.py, T58) флаги называются flag_edge / flag_overlap / flag_small
FLAG_ALIASES = {"flags_edge": "flag_edge", "flags_overlap": "flag_overlap", "flags_small": "flag_small"}
CROP_RE = re.compile(r"^(sn_\d+)_p(\d+)$")


class InputError(Exception):
    pass


def parse_rename(spec: str) -> dict:
    out = {}
    for part in (spec or "").split(","):
        if part.strip():
            ours, _, theirs = part.partition("=")
            if not theirs:
                raise InputError(f"--rename: ждал наше=чужое, получил {part!r}")
            out[ours.strip()] = theirs.strip()
    return out


def _f(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_index_flags(paths) -> dict:
    """Индексы кропов Арай (train_crops_index.json, kbtu_crops_index.json, video*_crops_index.json) -> {ключ: {edge, overlap, small}}.
    Нужны, если в CSV классификатора флагов нет: флаги T58 лежат в индексе (flag_edge, flag_overlap, flag_small)."""
    import glob
    import json
    out = {}
    files = [q for pat in ([paths] if isinstance(paths, str) else paths) for q in sorted(glob.glob(pat))]
    if not files:
        raise InputError(f"--flags-index: нет файлов по {paths}")
    for fp in files:
        data = json.loads(Path(fp).read_text(encoding="utf-8"))
        for it in (data.get("crops", []) if isinstance(data, dict) else data):
            if "snapshot_id" not in it or "person_idx" not in it:
                continue
            out[(it.get("video_id", ""), it["snapshot_id"], int(it["person_idx"]))] = {
                k: bool(it.get(c)) for k, c in (("edge", "flag_edge"), ("overlap", "flag_overlap"), ("small", "flag_small"))}
    return out


def load_classifier(path, rename=None, dataset=None, need_flags=True, flags_index=None) -> dict:
    """CSV-контракт -> {(video_id, snapshot_id, person_idx): row}. Понятные ошибки вместо KeyError."""
    rename = rename or {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames or []
        pick = lambda ours: rename.get(ours, ours)  # noqa: E731
        # флаги: свои имена flags_*, запасные имена flag_* (как в индексе Арай); либо берём из индекса (flags_index)
        fcol = {k: next((c for c in (pick(FLAG_COLS[k]), FLAG_ALIASES[FLAG_COLS[k]]) if c in cols), None) for k in FLAG_COLS}
        need = list(REQUIRED)
        missing = [c for c in need if pick(c) not in cols and not (c == "crop_id" and "snapshot_id" in cols)]
        if need_flags and not flags_index:
            missing += [FLAG_COLS[k] for k in FLAG_COLS if fcol[k] is None]
        if missing:
            raise InputError(f"в {path} нет колонок: {', '.join(pick(c) for c in missing)}. Есть: {', '.join(cols)}. "
                             "Нужное имя можно подсказать через --rename 'наше=чужое' или отключить флаги через --no-flags.")
        out, dup = {}, 0
        for r in rd:
            g = lambda ours, d="": r.get(pick(ours), d)  # noqa: E731
            if dataset and g("dataset") and g("dataset") != dataset:
                continue
            if g("snapshot_id") != "" and g("person_idx") != "":
                sid, idx = str(g("snapshot_id")).strip(), int(g("person_idx"))
            else:
                m = CROP_RE.match(str(g("crop_id")).strip())
                if not m:
                    raise InputError(f"crop_id {g('crop_id')!r} не вида sn_0000_p00: добавь колонки snapshot_id и person_idx")
                sid, idx = m.group(1), int(m.group(2))
            key = (g("video_id"), sid, idx)
            dup += key in out
            out[key] = {"color": g("color_pred"), "color_conf": _f(g("color_conf")), "type": g("type_pred"),
                        "type_conf": _f(g("type_conf")), "ms": _f(g("ms_per_crop")),
                        "flags": ({k: bool(int(_f(r.get(fcol[k]), 0) or 0)) if fcol[k] else False for k in FLAG_COLS}
                                  if need_flags else {})}
    if dup:
        raise InputError(f"в {path} {dup} кропов встречаются дважды (по video_id, snapshot_id, person_idx)")
    if need_flags and flags_index:
        lost = [k for k in out if k not in flags_index]
        if lost:
            raise InputError(f"в индексе флагов нет {len(lost)} кропов из {path} (например {lost[0]}): проверь, тот ли индекс")
        for k, v in out.items():
            v["flags"] = {**v["flags"], **flags_index[k]}
    bad = [k for k, v in out.items() if v["color_conf"] is None or v["type_conf"] is None or v["ms"] is None]
    if bad:
        raise InputError(f"в {path} у {len(bad)} кропов нет числа в color_conf / type_conf / ms_per_crop (например {bad[0]})")
    return out


def confidence(row: dict, mode: str) -> float:
    c, t = row["color_conf"], row["type_conf"]
    return {"min": min(c, t), "color": c, "type": t, "mean": (c + t) / 2}[mode]


def route(rows: list, tau: float, mode: str, flags: tuple) -> list:
    """rows -> список bool «идёт в VLM». tau=None: только флаги; flags=(): только уверенность."""
    out = []
    for r in rows:
        low = tau is not None and confidence(r, mode) < tau
        out.append(low or any(r["flags"].get(f, False) for f in flags))
    return out


def eval_route(gold_c, gold_t, tk, cls_c, cls_t, vlm_c, vlm_t, to_vlm: list) -> dict:
    pc = [v if r else c for c, v, r in zip(cls_c, vlm_c, to_vlm)]
    pt_all = [v if r else c for c, v, r in zip(cls_t, vlm_t, to_vlm)]
    pt = [pt_all[i] for i in tk]
    kc = sum(1 for g, p in zip(gold_c, pc) if g == p)
    kt = sum(1 for g, p in zip(gold_t, pt) if g == p)
    clo, chi = M.wilson_interval(kc, len(gold_c))
    tlo, thi = M.wilson_interval(kt, len(gold_t))
    return {"share_vlm": sum(to_vlm) / len(to_vlm) if to_vlm else float("nan"),
            "color_acc": kc / len(gold_c), "color_lo": clo, "color_hi": chi, "color_f1": M.macro_f1_gold(gold_c, pc),
            "type_acc": kt / len(gold_t) if gold_t else float("nan"), "type_lo": tlo, "type_hi": thi,
            "type_f1": M.macro_f1_gold(gold_t, pt) if gold_t else float("nan")}


def seconds(share: float, t_cls: float, t_vlm: float, parallel: int, crops_48h: int) -> dict:
    lo, hi = t_cls + share * t_vlm / parallel, t_cls + share * t_vlm
    return {"sec_low": lo, "sec_high": hi, "hours48_low": lo * crops_48h / 3600, "hours48_high": hi * crops_48h / 3600}


def random_baseline(data: dict, share: float, seeds: int, rng_seed: int = 0) -> dict:
    """Случайные share×n кропов в VLM: среднее и sd accuracy цвета и типа по `seeds` выборкам."""
    n = len(data["gold_c"])
    k = round(share * n)
    rng = random.Random(rng_seed)
    ac, at = [], []
    for _ in range(seeds):
        chosen = set(rng.sample(range(n), k))
        res = eval_route(**data["args"], to_vlm=[i in chosen for i in range(n)])
        ac.append(res["color_acc"])
        at.append(res["type_acc"])
    sd = lambda xs: statistics.pstdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
    return {"rand_color_acc": statistics.mean(ac), "rand_color_sd": sd(ac),
            "rand_type_acc": statistics.mean(at) if at else float("nan"), "rand_type_sd": sd(at)}


def prepare(cls: dict, vlm: dict, gold: dict) -> tuple:
    """Общие кропы эталона, классификатора и VLM (VLM не ok -> ответ unknown: промах, но кроп остаётся)."""
    keys = sorted(k for k in gold if k in cls)
    no_vlm = [k for k in keys if k not in vlm]
    keys = [k for k in keys if k in vlm]
    rows = [cls[k] for k in keys]
    tk = [i for i, k in enumerate(keys) if gold[k]["type"]]
    data = {"keys": keys, "rows": rows,
            "gold_c": [gold[k]["color"] for k in keys], "gold_t": [gold[k]["type"] for k in keys if gold[k]["type"]],
            "tk": tk, "cls_c": [r["color"] for r in rows], "cls_t": [r["type"] for r in rows],
            "vlm_c": [vlm[k].get("color") if vlm[k].get("status", "ok") == "ok" else None for k in keys],
            "vlm_t": [vlm[k].get("type") if vlm[k].get("status", "ok") == "ok" else None for k in keys]}
    data["args"] = {k: data[k] for k in ("gold_c", "tk", "cls_c", "cls_t", "vlm_c", "vlm_t")}
    data["args"]["gold_t"] = data["gold_t"]
    secs = [vlm[k]["sec"] for k in keys if vlm[k].get("sec") is not None]
    data["t_vlm"] = statistics.mean(secs) if secs else float("nan")
    data["t_cls"] = statistics.mean(r["ms"] for r in rows) / 1000 if rows else float("nan")
    info = {"n_gold": len(gold), "n_no_classifier": sum(1 for k in gold if k not in cls),
            "n_no_vlm": len(no_vlm), "n_used": len(keys), "n_type": len(tk)}
    return data, info


def build_curve(data: dict, thresholds: list, mode: str, flags: tuple, parallel: int, crops_48h: int, seeds: int) -> list:
    rows, n = data["rows"], len(data["rows"])
    out = []

    def add(name, kind, to_vlm, tau=None):
        res = eval_route(**data["args"], to_vlm=to_vlm)
        res.update(seconds(res["share_vlm"], data["t_cls"] if kind != "all_vlm" else 0.0, data["t_vlm"], parallel, crops_48h))
        out.append({"name": name, "kind": kind, "tau": tau, **res})

    add("всё классификатору", "all_cls", [False] * n)
    for tau in thresholds:
        add(f"каскад τ={tau:g}", "cascade", route(rows, tau, mode, flags), tau)
    if flags:
        add("только флаги", "flags_only", route(rows, None, mode, flags), 0.0)
        for tau in thresholds:
            add(f"только уверенность τ={tau:g}", "conf_only", route(rows, tau, mode, ()), tau)
    add("всё в VLM", "all_vlm", [True] * n)
    for r in list(out):
        if r["kind"] == "cascade":
            r.update(random_baseline(data, r["share_vlm"], seeds))
    return out


def smallest_share(curve: list, field: str) -> dict:
    """Самая малая доля в VLM среди каскадов, у которых accuracy не ниже «всё VLM» минус полуширина его интервала."""
    allv = next(r for r in curve if r["kind"] == "all_vlm")
    half = (allv[f"{field}_hi"] - allv[f"{field}_lo"]) / 2
    ok = [r for r in curve if r["kind"] == "cascade" and allv[f"{field}_acc"] - r[f"{field}_acc"] <= half]
    best = min(ok, key=lambda r: r["share_vlm"]) if ok else None
    return {"half": half, "row": best}


def report_md(curve, info, meta, t_cls, t_vlm, synthetic_note="") -> str:
    pct = lambda v: "n/a" if v != v else f"{v * 100:.1f}"  # noqa: E731
    parts = [f"# Каскад: {meta['dataset']}", "", synthetic_note,
             f"Кропов в оценке: {info['n_used']} (эталон {info['n_gold']}, нет у классификатора {info['n_no_classifier']}, "
             f"нет у VLM {info['n_no_vlm']}); по типу {info['n_type']}. Уверенность = {meta['conf_mode']}; флаги: "
             f"{', '.join(meta['flags']) or 'нет'}. Интервалы 95 %, Уилсон; macro-F1 по классам эталона.", "",
             f"Секунды: классификатор {t_cls * 1000:.1f} мс/кроп, VLM {t_vlm:.2f} с/запрос (замер при {meta['parallel']} "
             f"параллельных запросах). Часы на 48 ч считаны для {meta['crops_48h']} кропов (оценка плана, не замер).", ""]
    rows = []
    for r in curve:
        rnd = (f"{pct(r['rand_color_acc'])} ± {r['rand_color_sd'] * 100:.1f}" if "rand_color_acc" in r else "—")
        better = ("да" if r["color_acc"] > r["rand_color_acc"] + 1.96 * r["rand_color_sd"] else "нет") if "rand_color_acc" in r else "—"
        rows.append([r["name"], pct(r["share_vlm"]), f"{pct(r['color_acc'])} [{pct(r['color_lo'])}; {pct(r['color_hi'])}]",
                     f"{r['color_f1']:.3f}", f"{pct(r['type_acc'])} [{pct(r['type_lo'])}; {pct(r['type_hi'])}]", f"{r['type_f1']:.3f}",
                     rnd, better, f"{r['sec_low']:.3f}–{r['sec_high']:.3f}", f"{r['hours48_low']:.1f}–{r['hours48_high']:.1f}"])
    parts += [md_table(["вариант", "доля в VLM, %", "accuracy цвета, % [интервал]", "macro-F1 цвета", "accuracy типа, % [интервал]",
                        "macro-F1 типа", "случайные N %: цвет", "маршрутизатор лучше случайного (цвет)", "сек/кроп", "часы на 48 ч"], rows), ""]
    for fld, label in (("color", "цвета"), ("type", "типа")):
        s = smallest_share(curve, fld)
        if s["row"]:
            parts.append(f"- Доля в VLM, при которой accuracy {label} не ниже «всё VLM» минус ±{s['half'] * 100:.1f} п.п.: "
                         f"{pct(s['row']['share_vlm'])} % ({s['row']['name']}).")
        else:
            parts.append(f"- Ни один из порогов не удерживает accuracy {label} в пределах ±{s['half'] * 100:.1f} п.п. от «всё VLM».")
    parts += ["", "Вывод по этим числам нужно писать вручную после реального прогона; скрипт сам выводов о победителе не делает."]
    return "\n".join(parts) + "\n"


def plot(curve: list, path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    casc = [r for r in curve if r["kind"] == "cascade"]
    ends = [r for r in curve if r["kind"] in ("all_cls", "all_vlm")]
    for fld, col, lab in (("color", "tab:blue", "цвет"), ("type", "tab:orange", "тип")):
        pts = sorted(casc + ends, key=lambda r: r["share_vlm"])
        a1.plot([r["share_vlm"] * 100 for r in pts], [r[f"{fld}_acc"] * 100 for r in pts], "o-", color=col, label=f"каскад, {lab}")
        rp = sorted(casc, key=lambda r: r["share_vlm"])
        a1.plot([r["share_vlm"] * 100 for r in rp], [r[f"rand_{fld}_acc"] * 100 for r in rp], "x--", color=col, alpha=.55,
                label=f"случайные N %, {lab}")
        allv = next(r for r in curve if r["kind"] == "all_vlm")
        half = (allv[f"{fld}_hi"] - allv[f"{fld}_lo"]) / 2
        a1.axhspan((allv[f"{fld}_acc"] - half) * 100, allv[f"{fld}_acc"] * 100, color=col, alpha=.08)
    a1.set_xlabel("доля кропов, ушедших в VLM, %")
    a1.set_ylabel("accuracy, %")
    a1.set_title("Доля в VLM и точность (полоса = «всё VLM» минус интервал)")
    a1.grid(alpha=.3)
    a1.legend(fontsize=8)
    pts = sorted(casc + ends, key=lambda r: r["share_vlm"])
    mid = [(r["sec_low"] + r["sec_high"]) / 2 for r in pts]
    err = [[m - r["sec_low"] for m, r in zip(mid, pts)], [r["sec_high"] - m for m, r in zip(mid, pts)]]
    a2.errorbar(mid, [r["color_acc"] * 100 for r in pts], xerr=err, fmt="o-", color="tab:blue", capsize=3, label="цвет")
    a2.errorbar(mid, [r["type_acc"] * 100 for r in pts], xerr=err, fmt="o-", color="tab:orange", capsize=3, label="тип")
    for r, m in zip(pts, mid):
        a2.annotate(f"{r['share_vlm'] * 100:.0f}%", (m, r["color_acc"] * 100), textcoords="offset points", xytext=(4, 6), fontsize=7)
    a2.set_xlabel("секунд на кроп (диапазон: параллельно / по одному)")
    a2.set_ylabel("accuracy, %")
    a2.set_title("Секунды и точность (подписи = доля в VLM)")
    a2.grid(alpha=.3)
    a2.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


CSV_COLS = ["name", "kind", "tau", "share_vlm", "color_acc", "color_lo", "color_hi", "color_f1", "type_acc", "type_lo", "type_hi",
            "type_f1", "rand_color_acc", "rand_color_sd", "rand_type_acc", "rand_type_sd", "sec_low", "sec_high",
            "hours48_low", "hours48_high"]


def run(a) -> int:
    flags = () if a.no_flags else tuple(x for x in a.flags.split(",") if x)
    bad = [f for f in flags if f not in FLAG_COLS]
    if bad:
        raise InputError(f"--flags: неизвестные {bad}; можно {list(FLAG_COLS)}")
    fidx = load_index_flags(a.flags_index) if (a.flags_index and flags) else None
    cls = load_classifier(a.preds, parse_rename(a.rename), a.dataset, need_flags=bool(flags), flags_index=fidx)
    vlm = load_preds(a.vlm_preds)
    gold = load_gold(a.gold, a.dataset, load_exclude(a.exclude_file) if a.exclude_file else frozenset())
    data, info = prepare(cls, vlm, gold)
    print(f"эталон {info['n_gold']}, в оценке {info['n_used']} (нет у классификатора {info['n_no_classifier']}, "
          f"нет у VLM {info['n_no_vlm']}); по типу {info['n_type']}; t_cls {data['t_cls'] * 1000:.1f} мс, t_vlm {data['t_vlm']:.2f} с")
    if info["n_used"] == 0:
        raise InputError("нет ни одного кропа, общего для эталона, классификатора и VLM (проверь video_id, crop_id, --dataset)")
    if info["n_used"] < 0.9 * info["n_gold"]:
        print(f"ВНИМАНИЕ: в оценку попало только {info['n_used']} из {info['n_gold']} кропов эталона")
    if a.dry_run:
        print("--dry-run: вход в порядке, файлы не записаны")
        return 0
    thr = [float(x) for x in a.thresholds.split(",")]
    if len(thr) != 5:
        print(f"ВНИМАНИЕ: в плане 5 порогов, задано {len(thr)}")
    curve = build_curve(data, thr, a.conf_mode, flags, a.parallel, a.crops_48h, a.seeds)
    meta = {"dataset": a.dataset, "conf_mode": a.conf_mode, "flags": list(flags), "parallel": a.parallel, "crops_48h": a.crops_48h}
    md = report_md(curve, info, meta, data["t_cls"], data["t_vlm"], a.banner or "")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cascade_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(curve)
    (out / "cascade_report.md").write_text(md, encoding="utf-8")
    plot(curve, out / "cascade_curve.png", f"Каскад классификатор → VLM, {a.dataset}, n = {info['n_used']}")
    print(md)
    print(f"записано: {out}/cascade_curve.csv, cascade_report.md, cascade_curve.png")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="CSV-контракт классификатора")
    ap.add_argument("--vlm-preds", required=True, help="плоский jsonl победителя VLM (vlm/run_predictions.py)")
    ap.add_argument("--gold", default="eval/results/consensus/people_consensus.csv")
    ap.add_argument("--dataset", default="meva", choices=["meva", "kbtu"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--exclude-file", nargs="*", default=[])
    ap.add_argument("--rename", default="", help="наше=чужое через запятую, если колонки у Арай называются иначе")
    ap.add_argument("--thresholds", default="0.5,0.7,0.8,0.9,0.95")
    ap.add_argument("--conf-mode", default="min", choices=["min", "color", "type", "mean"])
    ap.add_argument("--flags", default="edge,overlap,small")
    ap.add_argument("--flags-index", nargs="+", help="индексы кропов Арай (маски можно): флаги flag_edge/overlap/small берутся оттуда, "
                    "если в CSV классификатора их нет")
    ap.add_argument("--no-flags", action="store_true", help="маршрутизатор только по уверенности (флагов T58 ещё нет)")
    ap.add_argument("--parallel", type=int, default=2, help="сколько запросов VLM шло одновременно при замере sec")
    ap.add_argument("--crops-48h", type=int, default=11500, help="кропов за 48 ч: оценка плана, не замер")
    ap.add_argument("--seeds", type=int, default=200, help="случайных выборок для границы «случайные N %»")
    ap.add_argument("--banner", default="", help="строка в начало отчёта (например SYNTHETIC)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except InputError as e:
        print(f"ОШИБКА ВХОДА: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
