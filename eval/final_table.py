"""T79. Финальная таблица по ГОТОВЫМ предсказаниям (ничего не запускает: ни моделей, ни VLM).

    python -m eval.final_table --out results/final_table.md

Протокол: docs/final_protocol.md. Каскад: 20 % кропов с самой низкой уверенностью классификатора
min(conf_color, conf_type) идут в VLM, остальные остаются у классификатора. Порог не подбирается.
Эталон MEVA test: большинство 2 из 3 по eval/gold_real/gold_people_*.csv (ничья -> кроп пропускается).
Контроль КБТУ (только локально): кропы, где два разметчика дали одинаковое значение; данные КБТУ в файл не пишутся,
только агрегаты.
"""
import argparse
import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import wilson_interval  # noqa: E402

SHARE = 0.20
FIELDS = ("color", "type")


def norm(v):
    v = None if v is None else str(v).strip().lower()
    return v or None


def key(d):
    return (d["video_id"], d["snapshot_id"], int(d["person_idx"]))


def read_jsonl(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rec = d.get("record") or d
            out[key(d)] = {"color": norm(rec.get("color")), "type": norm(rec.get("type")),
                           "conf_color": rec.get("conf_color"), "conf_type": rec.get("conf_type")}
    return out


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip().strip('"'): v for k, v in r.items()} for r in csv.DictReader(f)]


def gold_meva(pattern):
    votes = {}
    for p in sorted(glob.glob(pattern)):
        for r in read_csv(p):
            k = key(r)
            for fld in FIELDS:
                votes.setdefault((k, fld), []).append(norm(r.get(fld)))
    gold = {}
    for (k, fld), vs in votes.items():
        vs = [v for v in vs if v]
        top = Counter(vs).most_common()
        if top and (len(top) == 1 or top[0][1] > top[1][1]):
            gold.setdefault(k, {})[fld] = top[0][0]
    return gold


def gold_kbtu(pa, pb):
    a = {key(r): r for r in read_csv(pa)}
    b = {key(r): r for r in read_csv(pb)}
    gold = {}
    for k in a.keys() & b.keys():
        for fld in FIELDS:
            x, y = norm(a[k].get(fld)), norm(b[k].get(fld))
            if x and x == y:
                gold.setdefault(k, {})[fld] = x
    return gold


def route(cls, share=SHARE):
    """-> множество ключей, уходящих в VLM: k = round(share * N) самых неуверенных. Ничья: по ключу (детерминированно)."""
    order = sorted(cls, key=lambda k: (min(cls[k]["conf_color"], cls[k]["conf_type"]), k))
    return set(order[:int(round(share * len(order)))])


def score(gold, pred_of, keys_missing=None):
    """-> {поле: (k, n)}; pred_of(k, fld) -> предсказание или None (None = ошибка)."""
    res = {}
    for fld in FIELDS:
        ks = [k for k, g in gold.items() if g.get(fld)]
        res[fld] = (sum(1 for k in ks if pred_of(k, fld) == gold[k][fld]), len(ks))
    return res


def fmt(kn):
    k, n = kn
    lo, hi = wilson_interval(k, n)
    return f"{100 * k / n:.1f} % [{100 * lo:.1f}; {100 * hi:.1f}]", n


def rows_for(name, gold, cls, vlm):
    """-> список строк: классификатор, каскад."""
    out = []
    if cls is not None:
        r = score(gold, lambda k, f: (cls.get(k) or {}).get(f))
        out.append((name, r, "", None))
        routed = route(cls)
        miss = [k for k in routed if k not in vlm or not (vlm[k]["color"] and vlm[k]["type"])]

        def casc(k, f):
            if k in routed:
                return (vlm.get(k) or {}).get(f)
            return (cls.get(k) or {}).get(f)
        rc = score(gold, casc)
        share_scored = {f: sum(1 for k, g in gold.items() if g.get(f) and k in routed) / max(1, rc[f][1]) for f in FIELDS}
        info = (f"в VLM {len(routed)} из {len(cls)} кропов ({100 * len(routed) / len(cls):.1f} %); "
                f"среди оценённых: цвет {100 * share_scored['color']:.1f} %, тип {100 * share_scored['type']:.1f} %; "
                f"без ответа VLM (считаются ошибкой): {len(miss)}")
        out.append((f"каскад 20 %: {name} + Qwen3.5-9B", rc, info, len(miss)))
    return out


def table(rows):
    lines = ["| метод | цвет accuracy [Уилсон 95 %] | n цвет | тип accuracy [Уилсон 95 %] | n тип | фактическая доля в VLM |",
             "|---|---|---|---|---|---|"]
    for name, r, info, _ in rows:
        c, nc = fmt(r["color"])
        t, nt = fmt(r["type"])
        lines.append(f"| {name} | {c} | {nc} | {t} | {nt} | {info or '-'} |")
    return lines


def improved_from_record():
    """Нет файла предсказаний improved на MEVA: берём accuracy из record.json (старый эталон, n другой)."""
    res = {}
    for fld in FIELDS:
        for d in sorted(glob.glob(str(ROOT / f"models/vanilla_{fld}_*_improved/record.json"))):
            m = json.load(open(d, encoding="utf-8"))["metrics"][fld]
            res[fld] = (int(round(m["accuracy"] * m["n"])), m["n"])
    return res if len(res) == 2 else None


# значения из готовых таблиц для сверки (MEVA test; в %, n); источники в самом тексте отчёта
REF = {
    ("meva", "SigLIP separate"): {"color": (70.2, 295), "type": (53.6, 286)},
    ("meva", "SigLIP multi"): {"color": (67.8, 295), "type": (54.6, 286)},
    ("meva", "ResNet18 improved"): {"color": (63.4, 287), "type": (50.7, 280)},
    ("meva", "Qwen3.5-9B"): {"color": (85.1, 295), "type": (58.0, 286)},
    ("kbtu", "SigLIP separate"): {"color": (43.4, 83), "type": (64.1, 103)},
    ("kbtu", "SigLIP multi"): {"color": (49.4, 83), "type": (64.1, 103)},
    ("kbtu", "ResNet18 improved"): {"color": (19.3, 83), "type": (1.9, 103)},
    ("kbtu", "Qwen3.5-9B"): {"color": (50.6, 83), "type": (84.5, 103)},
}


def speed_section():
    """Раздел «Скорость»: время на кроп из готовых файлов (замеров не делает)."""
    import csv as _csv
    import re as _re
    import statistics as _st
    R = lambda p: ROOT / p

    def mean_ms(path):
        v = [float(r["ms_per_crop"]) for r in read_csv(path) if r.get("ms_per_crop")]
        return (_st.mean(v), len(v)) if v else (None, 0)

    def qwen_sec(path):
        v = [json.loads(l)["seconds"] for l in open(path, encoding="utf-8") if '"seconds"' in l]
        return (_st.median(v), _st.mean(v), len(v)) if v else (None, None, 0)

    def log_ms_per_crop(path):
        """Парсит строку вида «записано N строк -> ...; X.XX мс на кроп (пакет 1, cpu)» из лога ml.predict."""
        text = open(path, encoding="utf-8").read()
        m = _re.search(r"записано (\d+) строк.*?([\d.]+) мс на кроп", text, _re.S)
        return (float(m.group(2)), int(m.group(1))) if m else (None, 0)

    def qwen_run_sec(runs_path, out_name, limit_is_none=True):
        """Последний прогон в runs.jsonl с данным --out (limit: null = полный прогон, не --limit N)."""
        last = None
        for line in open(runs_path, encoding="utf-8"):
            d = json.loads(line)
            p = d.get("params", {})
            if p.get("out") == out_name and (p.get("limit") is None) == limit_is_none:
                last = d
        return last

    gs, ng = mean_ms(R("results/preds_siglip_separate.csv"))
    gm_, _ = mean_ms(R("results/preds_siglip_multi.csv"))
    cs, nc = mean_ms(R("kbtu_local/preds_siglip_separate_kbtu.csv"))
    cm_, _ = mean_ms(R("kbtu_local/preds_siglip_multi_kbtu.csv"))
    q_med, q_mean, nq = qwen_sec(R("kbtu_local/vlm_local/qwen3_E_meva_test.jsonl"))
    qk_med, qk_mean, nqk = qwen_sec(R("kbtu_local/vlm_local/qwen3_E_kbtu.jsonl"))

    ms_sep, n_sep = log_ms_per_crop(R("data/T80_MEVA_tracks/log_siglip_separate.txt"))
    ms_mul, n_mul = log_ms_per_crop(R("data/T80_MEVA_tracks/log_siglip_multi.txt"))
    qwen_run = qwen_run_sec(R("kbtu_local/vlm_local/runs.jsonl"), "kbtu_local/vlm_local/qwen3_E_meva_t80_k3.jsonl")
    qwen_mac_sec_per_crop, n_qwen_mac, qwen_mac_date = None, 0, None
    if qwen_run:
        text = open(R("data/T80_MEVA_tracks/log_qwen_full.txt"), encoding="utf-8").read()
        m = _re.search(r"запрошено в этом прогоне: (\d+)", text)
        n_qwen_mac = int(m.group(1)) if m else None
        qwen_mac_sec_per_crop = qwen_run["duration_sec"] / n_qwen_mac if n_qwen_mac else None
        qwen_mac_date = qwen_run["started_at"][:10]

    L = ["## Скорость (время на один кроп)", "",
         "Числа взяты из готовых файлов, ничего не замерялось заново. **Железо разное, напрямую сравнивать нельзя: это порядок величины.**", "",
         "| что | время на кроп | где измерено | источник |", "|---|---|---|---|",
         f"| SigLIP separate | {gs:.1f} мс | сервер с GPU (`device: cuda` в `models/*/metrics.json`; модель видеокарты в файлах не указана), batch 1, {ng} кропов MEVA | `results/preds_siglip_separate.csv`, колонка `ms_per_crop` |",
         f"| SigLIP multi | {gm_:.1f} мс | то же | `results/preds_siglip_multi.csv` |",
         f"| SigLIP separate | {cs:.0f} мс | CPU компьютера Mac, batch 1, {nc} кропов КБТУ (так написано в `docs/stage4_week1.md`; модель чипа не указана) | `kbtu_local/preds_siglip_separate_kbtu.csv` |",
         f"| SigLIP multi | {cm_:.0f} мс | то же | `kbtu_local/preds_siglip_multi_kbtu.csv` |",
         f"| Qwen3.5-9B, вариант E | {q_med:.2f} с (медиана), {q_mean:.2f} с (среднее), {nq} кропов MEVA | локальный Ollama (`localhost:11434`, квантизация q4_K_M), без GPU-сервера; какой именно компьютер, в логе не записано | поле `seconds` в `kbtu_local/vlm_local/qwen3_E_meva_test.jsonl`, `runs.jsonl` |",
         f"| Qwen3.5-9B, вариант E | {qk_med:.2f} с (медиана), {qk_mean:.2f} с (среднее), {nqk} кропов КБТУ | то же | `kbtu_local/vlm_local/qwen3_E_kbtu.jsonl` |", ""]
    if ms_sep and ms_mul and qwen_mac_sec_per_crop:
        L += ["**Замеры на одной машине (мой Mac, 28.12.2026, T80 плотные кропы MEVA):**", "",
              "| что | время на кроп | где измерено | источник |", "|---|---|---|---|",
              f"| SigLIP separate | {ms_sep:.1f} мс | CPU этого Mac, batch 1, {n_sep} кропов MEVA (T80, dense) | `data/T80_MEVA_tracks/log_siglip_separate.txt` |",
              f"| SigLIP multi | {ms_mul:.1f} мс | то же | `data/T80_MEVA_tracks/log_siglip_multi.txt` |",
              f"| Qwen3.5-9B, вариант E | {qwen_mac_sec_per_crop:.2f} с (среднее за прогон) | тот же Mac, локальный Ollama, {n_qwen_mac} новых кропов | `kbtu_local/vlm_local/runs.jsonl` (`run_id: {qwen_run['run_id']}`, {qwen_mac_date}), `data/T80_MEVA_tracks/log_qwen_full.txt` |", ""]
        casc_mac = ms_sep / 1000 + SHARE * qwen_mac_sec_per_crop
        L += [f"Каскад 20 % на этой же машине: {ms_sep:.1f} мс + 0,2 × {qwen_mac_sec_per_crop:.2f} с ≈ **{casc_mac:.2f} с на кроп**, "
              f"то есть примерно в {qwen_mac_sec_per_crop / casc_mac:.1f} раза быстрее, чем Qwen на всех кропах ({qwen_mac_sec_per_crop:.2f} с на кроп). "
              "Это единственный замер, где классификатор и VLM мерились на одном и том же железе.", ""]
    q = q_mean
    casc_gpu = gs / 1000 + SHARE * q
    casc_cpu = cs / 1000 + SHARE * q
    L += ["Прежние цифры (разные машины, из более ранних отчётов, не пересчитаны заново) — каскад 20 % = классификатор на всех кропах + 0,2 × Qwen: ",
          f"- SigLIP separate (GPU) + Qwen: {gs:.1f} мс + 0,2 × {q:.2f} с ≈ **{casc_gpu:.2f} с на кроп**;",
          f"- SigLIP separate (CPU Mac) + Qwen: {cs:.0f} мс + 0,2 × {q:.2f} с ≈ {casc_cpu:.2f} с на кроп;",
          f"- для сравнения Qwen на всех кропах: {q:.2f} с на кроп, то есть каскад примерно в {q / casc_gpu:.1f} раза быстрее.", "",
          "Почти всё время каскада уходит на 20 % кропов в Qwen; классификатор на фоне этого почти ничего не стоит. Время Qwen и SigLIP в этих прежних цифрах получено на разных машинах, "
          "поэтому они — порядок величины, а не замер каскада целиком. Каскад как единую цепочку по времени целиком не запускали ни там, ни здесь."]
    return L


def curve_points(gold, cls, vlm, step=5):
    pts = []
    for pct in range(0, 101, step):
        routed = route(cls, pct / 100)

        def casc(k, f):
            return (vlm.get(k) or {}).get(f) if k in routed else (cls.get(k) or {}).get(f)
        r = score(gold, casc)
        pts.append((pct, 100 * r["color"][0] / r["color"][1], 100 * r["type"][0] / r["type"][1]))
    return pts


def draw_curve(pts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [p[0] for p in pts]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, [p[1] for p in pts], marker="o", ms=3, label="цвет")
    ax.plot(x, [p[2] for p in pts], marker="s", ms=3, label="тип")
    ax.axvline(20, color="gray", ls="--", lw=1)
    ax.text(21, ax.get_ylim()[0] + 1, "20 % (фиксировано заранее)", fontsize=8, color="gray")
    ax.set_xlabel("доля кропов, отправленных в VLM, %")
    ax.set_ylabel("accuracy, %")
    ax.set_title("SigLIP separate + Qwen3.5-9B, MEVA test (справочно, порог 20 % зафиксирован заранее)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final_table.md")
    a = ap.parse_args()
    R = lambda p: str(ROOT / p)

    gm = gold_meva(R("eval/gold_real/gold_people_*.csv"))
    vm = read_jsonl(R("kbtu_local/vlm_local/qwen3_E_meva_test.jsonl"))
    sep = read_jsonl(R("results/cls-siglip-separate.jsonl"))
    mul = read_jsonl(R("results/cls-siglip-multi.jsonl"))
    imp_path = Path(R("results/cls-improved_meva.jsonl"))
    imp = read_jsonl(imp_path) if imp_path.exists() else None

    gk = gold_kbtu(R("kbtu_local/gold_people_kbtu_saniya.csv"), R("kbtu_local/gold_people_kbtu_aigerim.csv"))
    vk = read_jsonl(R("kbtu_local/vlm_local/qwen3_E_kbtu.jsonl"))
    ksep = read_jsonl(R("kbtu_local/cls-siglip-separate_kbtu.jsonl"))
    kmul = read_jsonl(R("kbtu_local/cls-siglip-multi_kbtu.jsonl"))
    kimp = read_jsonl(R("results/cls-improved_kbtu.jsonl"))

    computed = {}  # (dataset, метод) -> {поле: (k, n)}

    def block(ds, gold, vlm, clss):
        rows = []
        for name, cls in clss:
            if cls is None:
                continue
            rs = rows_for(name, gold, cls, vlm)
            rows += rs
            computed[(ds, name)] = rs[0][1]
        rq = score(gold, lambda k, f: (vlm.get(k) or {}).get(f))
        rows.append(("Qwen3.5-9B (вариант E), все кропы в VLM", rq, "100 %", None))
        computed[(ds, "Qwen3.5-9B")] = rq
        return rows

    meva_rows = block("meva", gm, vm, [("SigLIP separate", sep), ("SigLIP multi", mul), ("ResNet18 improved", imp)])
    kb_rows = block("kbtu", gk, vk, [("SigLIP separate", ksep), ("SigLIP multi", kmul), ("ResNet18 improved", kimp)])

    L = ["# Финальная таблица (T79)", "",
         "Протокол: `docs/final_protocol.md`. Все числа посчитаны скриптом `eval/final_table.py` по готовым предсказаниям, новых прогонов не было.",
         "Каскад: 20 % кропов с самой низкой уверенностью `min(conf_color, conf_type)` уходят в Qwen3.5-9B (вариант E), остальные остаются у классификатора. "
         "Порог 20 % не подбирался. Кроп из 20 % без ответа VLM считается ошибкой, их число указано в последней колонке.", "",
         "## MEVA test (2 видео, 303 человека, ручной эталон большинством 2 из 3)", ""]
    L += table(meva_rows)
    if imp is None:
        r = improved_from_record()
        L += ["", "**ResNet18 improved на MEVA test:** веса improved отсутствуют локально, показана только accuracy из `record.json` "
              "по прежнему эталону, каскад не посчитан. Это прежний эталон (n другой), сравнивать с остальными строками напрямую нельзя:"]
        if r:
            c, nc = fmt(r["color"])
            t, nt = fmt(r["type"])
            L += ["", "| метод | цвет accuracy [Уилсон 95 %] | n цвет | тип accuracy [Уилсон 95 %] | n тип |", "|---|---|---|---|---|",
                  f"| ResNet18 improved (из record.json, старый эталон) | {c} | {nc} | {t} | {nt} |"]
    else:
        L += ["", "**ResNet18 improved на MEVA test:** предсказания прислала Арай (`results/cls-improved_meva.jsonl`, 303 кропа, есть уверенности цвета и типа), "
              "поэтому строка и каскад 20 % посчитаны так же, как у остальных. Имя метода в файле `cls:vanilla` общее с baseline; "
              "принадлежность файла рецепту improved подтверждена косвенно: средняя задержка в файле 18,97 мс совпадает с 18,966 мс для improved "
              "в `docs/aray_stage4_results_final_2026-12-08.md` (у baseline там 19,862 мс). Прямого признака в файле нет, при необходимости уточнить у Арай. "
              "Цифры в `record.json` (цвет 63,4 %, тип 50,7 %) посчитаны на другом, прежнем эталоне (n = 287 и 280); сверка по причине разницы в разделе ниже."]
    L += ["", "Выбор рецептов формально не фиксировался, test просматривался до протокола; сравнение методов описательное (см. раздел 4 протокола). "
          "Интервалы Уилсона широкие, различия в несколько пунктов не доказаны.", "",
          "## Контроль на КБТУ (только локально, НЕ точность)", "",
          "Тот же порог 20 %, без подбора. Эталон КБТУ провизорный: оставлены только кропы, где два разметчика дали одинаковое значение, "
          "то есть самые спорные и трудные случаи исключены. Цифры завышены в лёгкую сторону и показывают только, что каскад не ломается на другой сцене.", ""]
    L += table(kb_rows)

    # сверка
    L += ["", "## Сверка с готовыми таблицами", "",
          "Источники: `results/stage4_models.md` (MEVA), `kbtu_local/results/final_model_table.md` (MEVA и КБТУ). Допуск 0,05 п.п. (округление до 0,1).", "",
          "| ячейка | здесь | в готовой таблице | совпало |", "|---|---|---|---|"]
    diffs = 0
    for (ds, name), ref in REF.items():
        got = computed.get((ds, name))
        if got is None and name == "ResNet18 improved" and ds == "meva":
            got = improved_from_record()
            name = "ResNet18 improved (record.json)"
        if got is None:
            continue
        for fld in FIELDS:
            k, n = got[fld]
            val = round(100 * k / n, 1)
            rv, rn = ref[fld]
            ok = abs(val - rv) < 0.051 and n == rn
            diffs += 0 if ok else 1
            L.append(f"| {ds} {name} {fld} | {val:.1f} % (n={n}) | {rv:.1f} % (n={rn}) | {'да' if ok else 'НЕТ'} |")
    L += ["", f"Расхождений: {diffs}.", ""]
    # причина расхождений SigLIP: другой эталон. Пересчёт на эталоне обучения (ml.gold.get_gold, файл консенсуса).
    try:
        from ml.gold import get_gold
        g = get_gold(verbose=False)
        g2 = {(k[0], k[1], int(k[2])): {f: v[f] for f in FIELDS if v.get(f)} for k, v in g.items()}
        recs = {"SigLIP separate": {"color": "siglip_ft_color_*", "type": "siglip_ft_type_*"},
                "SigLIP multi": {"color": "multihead_multi_*", "type": "multihead_multi_*"}}
        preds = {"SigLIP separate": sep, "SigLIP multi": mul}
        if imp is not None:
            recs["ResNet18 improved"] = {"color": "vanilla_color_*_improved", "type": "vanilla_type_*_improved"}
            preds["ResNet18 improved"] = imp
        L += ["### Причина расхождений SigLIP: другой эталон", "",
              "В `record.json` метрики посчитаны на эталоне обучения: `ml.gold.get_gold` берёт файл консенсуса `eval/results/consensus/people_consensus.csv` "
              "(спорные поля там разрешены вручную), пропускает кропы «не видно» и убирает 3 few-shot кропа, итого n = 295 и по цвету, и по типу. "
              "Здесь эталон по протоколу: большинство 2 из 3 по `gold_people_*.csv`, ничья пропускается (цвет 295, тип 286), все 303 кропа. "
              "Те же предсказания `results/cls-siglip-*.jsonl`, пересчитанные на эталоне обучения:", "",
              "| метод, поле | правильных в `record.json` | пересчёт на эталоне обучения | по протоколу (эта таблица) |", "|---|---|---|---|"]
        for name in recs:
            for fld in FIELDS:
                d = sorted(glob.glob(str(ROOT / "models" / recs[name][fld])))[0]
                m = json.load(open(d + "/record.json", encoding="utf-8"))["metrics"][fld]
                rk, rn = int(round(m["accuracy"] * m["n"])), m["n"]
                ck, cn = score(g2, lambda k, f: preds[name][k][f])[fld]
                pk, pn = computed[("meva", name)][fld]
                L.append(f"| {name}, {fld} | {rk} из {rn} | {ck} из {cn} | {pk} из {pn} |")
        L += ["", "Итог для SigLIP: расхождения вызваны разным составом и правилами эталона (спорные поля, кропы «не видно», few-shot), а не разными предсказаниями. "
              "У SigLIP на эталоне обучения совпадает 3 ячейки из 4; у SigLIP multi по типу остаётся разница в 1 кроп (160 против 161), причина не установлена "
              "(возможно, точность вычислений при обучении, не проверено). Число «n = 286» для типа в `kbtu_local/results/final_model_table.md` относится к "
              "эталону по протоколу, а цифра 53,6 % (SigLIP separate) там взята из `stage4_models.md` и соответствует n = 295: в этой строке n и процент "
              "посчитаны на разных эталонах.", ""]
        if imp is not None:
            L += ["Итог для ResNet18 improved: в `record.json` n = 287 (цвет) и 280 (тип), то есть эталон при той оценке был другим (на текущих эталонах n = 295 и 286 или 295). "
                  "Набор из 287 и 280 кропов по имеющимся файлам восстановить не удалось, поэтому причина разницы на 0,7 п.п. по цвету и 0,7 п.п. по типу "
                  "объяснена только разным составом эталона (n разное), а какие именно кропы входили в прежний эталон, не проверено. "
                  "Здесь число правильных не совпадёт с `record.json` и на эталоне обучения (разные n), в отличие от SigLIP.", ""]
    except Exception as e:  # noqa: BLE001
        L += [f"Пересчёт на эталоне обучения не выполнен: {e}", ""]
    L += ["Few-shot кропы: вариант E промпта Qwen их не использует (few-shot только в варианте C), поэтому в таблице по протоколу все 303 кропа оставлены. "
          "Для справки: без 3 few-shot кропов у SigLIP separate цвет 205/292, тип 154/283."]
    L += ["", *speed_section(), ""]
    pts = curve_points(gm, sep, vm)
    draw_curve(pts, R("results/cascade_curve.png"))
    L += ["## Справочная кривая", "",
          "`results/cascade_curve.png`: доля кропов в VLM (0–100 %) и accuracy цвета и типа для каскада SigLIP separate + Qwen3.5-9B на MEVA test. "
          "**Справочно, порог 20 % зафиксирован заранее; кривая не используется для выбора порога.**", "",
          "| доля в VLM, % | цвет, % | тип, % |", "|---|---|---|"]
    L += [f"| {p} | {c:.1f} | {t:.1f} |" for p, c, t in pts if p in (0, 10, 20, 30, 50, 100)]
    L += ["", "Точка 0 % даёт SigLIP без VLM, 100 % даёт Qwen без классификатора; значения на 0 % и 100 % идут по тем же 295 и 286 кропам, что и таблица выше."]
    L += ["", "## Дополнение T80b: голосование по треку", "",
          "Голосование по треку (SigLIP separate/multi, Qwen K=3) на 281 строке gold с треком: `results/track_vote.md`. "
          "Главный вывод: разница с базой без голосования (с учётом bootstrap-интервала по трекам) внутри интервалов и не доказана, "
          "у Qwen голосование по бюджетным K=3 кропам хуже базы по обоим полям."]
    Path(R(a.out)).parent.mkdir(parents=True, exist_ok=True)
    Path(R(a.out)).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
