"""T36. Согласие двух разметчиков КБТУ: проценты, kappa Коэна, интервал Уилсона, матрицы расхождений, список спорных кропов.

    python -m eval.kbtu_agreement \
        --saniya kbtu_local/gold_people_kbtu_saniya.csv --aigerim kbtu_local/gold_people_kbtu_aigerim.csv \
        --out eval/results/kbtu_agreement.md --disputes-out kbtu_local/kbtu_disputes.csv \
        --questions-out kbtu_local/kbtu_rules_questions.md

Сравниваются кропы, размеченные обоими (ключ video_id + snapshot_id + person_idx). Поля: color, type, visible, gender
(пустое значение у одного из двоих = пара пропускается и считается отдельно) и color_2 (второй цвет, необязательный).
Отчёт (--out) содержит только агрегаты и не содержит ключей кропов. Файлы с ключами (--disputes-out, --questions-out)
должны лежать вне репозитория или в папке, закрытой .gitignore (kbtu_*/). Скрипт ничего не решает: колонка «решение» пустая.
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.bench_common import md_table  # noqa: E402
from eval.kbtu_label import InputError, check_out_path  # noqa: E402
from eval.metrics import cohen_kappa, wilson_interval  # noqa: E402

FIELDS = ("color", "type", "visible", "gender")
DISPUTE_HEADER = ["video_id", "snapshot_id", "person_idx", "поле", "значение_Сании", "значение_Айгерим", "решение"]
# Цифры, которые Сания посчитала до скрипта: (процент согласия, kappa). Для сверки; None = не заявлено.
CLAIMED = {"gender": (100.0, None), "type": (79.8, 0.72), "color": (64.3, 0.49), "visible": (72.9, 0.15)}
# Темы для обсуждения правил: (название, поле, набор значений; расхождение между двумя значениями из набора), вопросы без выводов.
TOPICS = [
    ("Граница red / brown", "color", {"red", "brown"},
     ["По какому признаку кроп считаем brown, а не red (оттенок, насыщенность, освещение)?",
      "Как поступаем с тёмно-красным и бордовым?"]),
    ("White / beige / gray", "color", {"white", "beige", "gray"},
     ["Как отличаем white от beige на тёплом освещении?",
      "Как отличаем white от gray и светло-gray от white в тени?"]),
    ("Когда visible = «частично» и «спиной»", "visible", {"да", "спиной", "частично", "не видно"},
     ["Сколько верхней части тела должно быть закрыто, чтобы было «частично»?",
      "«Спиной» ставим, когда не видно перед или когда лица нет? Что при повороте в профиль?",
      "Какие кропы идут в «не видно» (мы их исключаем из оценки)?"]),
    ("Sweater / shirt / t-shirt", "type", {"sweater", "shirt", "t-shirt"},
     ["По какому признаку отличаем sweater от shirt (ткань, воротник, пуговицы)?",
      "Где граница между t-shirt и shirt, если рукав короткий и есть воротник?"]),
]


def load_labels(path):
    """CSV разметчика -> ({ключ: строка}, число перезаписанных повторов). Строки без цвета и типа пропускаются."""
    p = Path(path)
    if not p.is_file():
        raise InputError(f"нет файла разметки: {p}")
    out, dup = {}, 0
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k is not None}
            if not (r.get("color") or r.get("type")):
                continue
            key = (r["video_id"], str(r["snapshot_id"]), int(r["person_idx"]))
            dup += key in out
            out[key] = r
    return out, dup


def common_pairs(a, b):
    keys = sorted(set(a) & set(b))
    return [(k, a[k], b[k]) for k in keys]


def field_stats(pairs, field):
    """Пары, где оба ответили. -> {n, k, pct, lo, hi, kappa, skipped}."""
    use = [(x.get(field, ""), y.get(field, "")) for _, x, y in pairs if x.get(field) and y.get(field)]
    n = len(use)
    k = sum(1 for x, y in use if x == y)
    lo, hi = wilson_interval(k, n)
    kappa = cohen_kappa([x for x, _ in use], [y for _, y in use]) if n else float("nan")
    return {"n": n, "k": k, "pct": 100.0 * k / n if n else float("nan"), "lo": 100 * lo, "hi": 100 * hi,
            "kappa": kappa, "skipped": len(pairs) - n}


def color2_stats(pairs):
    """Второй цвет: пустое = «—». Согласие по всем парам, среди пар где задали оба, и где задал хотя бы один."""
    v = [(x.get("color_2") or "—", y.get("color_2") or "—") for _, x, y in pairs]
    n = len(v)
    allk = sum(1 for x, y in v if x == y)
    both = [(x, y) for x, y in v if x != "—" and y != "—"]
    any_ = [(x, y) for x, y in v if x != "—" or y != "—"]
    lo, hi = wilson_interval(allk, n)
    return {"n": n, "k": allk, "pct": 100.0 * allk / n if n else float("nan"), "lo": 100 * lo, "hi": 100 * hi,
            "kappa": cohen_kappa([x for x, _ in v], [y for _, y in v]) if n else float("nan"),
            "both_n": len(both), "both_k": sum(1 for x, y in both if x == y),
            "any_n": len(any_), "any_k": sum(1 for x, y in any_ if x == y),
            "a_set": sum(1 for x, _ in v if x != "—"), "b_set": sum(1 for _, y in v if y != "—")}


def disagreements(pairs, field):
    """[(ключ, значение_Сании, значение_Айгерим)] там, где оба ответили и значения разные."""
    return [(k, x[field], y[field]) for k, x, y in pairs if x.get(field) and y.get(field) and x[field] != y[field]]


def dispute_rows(pairs, fields=FIELDS):
    """Спорные кропы, сгруппированные: поле -> неупорядоченная пара значений -> направление -> ключ."""
    rows = []
    for fi, f in enumerate(fields):
        for k, va, vb in disagreements(pairs, f):
            rows.append(((fi, tuple(sorted((va, vb))), (va, vb), k), [k[0], k[1], k[2], f, va, vb, ""]))
    rows.sort(key=lambda t: t[0])
    return [r for _, r in rows]


def conf_matrix_md(pairs, field, name_a="Сания", name_b="Айгерим"):
    use = [(x[field], y[field]) for _, x, y in pairs if x.get(field) and y.get(field)]
    cnt = Counter(use)
    labels = sorted({v for p in use for v in p})
    rows = [[la] + [cnt.get((la, lb), 0) or "" for lb in labels] + [sum(cnt.get((la, lb), 0) for lb in labels)] for la in labels]
    rows.append(["всего"] + [sum(cnt.get((la, lb), 0) for la in labels) for lb in labels] + [len(use)])
    return md_table([f"{name_a} \\ {name_b}"] + labels + ["всего"], rows)


def top_pairs_md(pairs, field):
    c = Counter((va, vb) for _, va, vb in disagreements(pairs, field))
    if not c:
        return "Расхождений нет."
    order = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    return md_table(["Сания", "Айгерим", "кропов"], [[a, b, n] for (a, b), n in order])


def distribution_md(pairs, field):
    ca = Counter(x[field] for _, x, _ in pairs if x.get(field))
    cb = Counter(y[field] for _, _, y in pairs if y.get(field))
    labels = sorted(set(ca) | set(cb))
    return md_table(["значение", "Сания", "Айгерим"], [[v, ca.get(v, 0), cb.get(v, 0)] for v in labels])


def claimed_check(stats):
    """Сверка с цифрами, названными вручную (округление: до 0.1 п.п. и до 0.01 kappa)."""
    lines, ok = [], True
    for f, (pct, kap) in CLAIMED.items():
        s = stats[f]
        good = abs(round(s["pct"], 1) - pct) < 0.05 + 1e-9 and (kap is None or abs(round(s["kappa"], 2) - kap) < 0.005 + 1e-9)
        ok &= good
        got = f"{s['pct']:.1f} %" + (f", kappa {s['kappa']:.2f}" if kap is not None else "")
        want = f"{pct} %" + (f", kappa {kap}" if kap is not None else "")
        lines.append(f"{'совпало' if good else 'НЕ СОВПАЛО'}: {f}: посчитано {got}, было {want}")
    return ok, lines


def report_md(a, b, pairs, stats, c2, dupes, files):
    only_a, only_b = len(set(a) - set(b)), len(set(b) - set(a))
    head = ["# Согласие двух разметчиков КБТУ (T36)", "",
            f"Файлы: {files[0]}, {files[1]}. Размечено Сания: {len(a)}, Айгерим: {len(b)}; общих кропов: {len(pairs)} "
            f"(только у Сании: {only_a}, только у Айгерим: {only_b}). Повторных строк в файлах: {dupes[0]} и {dupes[1]}.", "",
            "Согласие = доля кропов, где оба поставили одно значение. Интервал Уилсона 95 %. kappa Коэна считается по полным "
            "наборам значений поля. Пары, где у одного из двоих поле пусто, пропускаются (колонка «пропущено»). Отчёт без ключей кропов.", ""]
    rows = [[f, s["n"], s["k"], f"{s['pct']:.1f}", f"[{s['lo']:.1f}; {s['hi']:.1f}]", f"{s['kappa']:.2f}", s["skipped"]]
            for f, s in stats.items()]
    rows.append(["color_2 (пустое = «—»)", c2["n"], c2["k"], f"{c2['pct']:.1f}", f"[{c2['lo']:.1f}; {c2['hi']:.1f}]",
                 f"{c2['kappa']:.2f}", 0])
    head += [md_table(["поле", "пар", "совпало", "согласие, %", "интервал Уилсона, %", "kappa", "пропущено"], rows), "",
             "kappa сильно зависит от перекоса частот значений: при почти всех «да» в одном из столбцов она остаётся низкой "
             "даже при высоком проценте согласия. Распределения значений ниже.", "",
             "## Второй цвет (color_2)", "",
             f"Задали второй цвет: Сания {c2['a_set']}, Айгерим {c2['b_set']} кропов. Совпало среди кропов, где задали оба: "
             f"{c2['both_k']} из {c2['both_n']}. Совпало среди кропов, где задал хотя бы один: {c2['any_k']} из {c2['any_n']}.", ""]
    for f in ("color", "type", "visible"):
        head += [f"## {f}: расхождения", "", "Матрица (строки: Сания, столбцы: Айгерим).", "", conf_matrix_md(pairs, f), "",
                 "Расхождения по парам значений:", "", top_pairs_md(pairs, f), "",
                 "Распределения значений:", "", distribution_md(pairs, f), ""]
    return "\n".join(head)


def pair_topic(field, va, vb):
    for name, f, vals, _ in TOPICS:
        if f == field and va in vals and vb in vals:
            return name
    return None


def questions_md(pairs):
    """Список вопросов к обсуждению: только вопросы, счётчики и по 2-3 ключа кропов на тему. Выводов нет."""
    out = ["# Вопросы по правилам разметки КБТУ", "",
           "Только вопросы и счётчики расхождений. Ключи кропов: video_id / snapshot_id / person_idx (картинки открываем сами).", ""]
    placed = set()
    for name, field, _vals, qs in TOPICS:
        items = [(k, va, vb) for k, va, vb in disagreements(pairs, field) if pair_topic(field, va, vb) == name]
        placed.update((field, k) for k, _, _ in items)
        out += [f"## {name}", "", f"Расхождений: {len(items)}.", ""]
        by = Counter((va, vb) for _, va, vb in items)
        if by:
            out += ["Пары (Сания / Айгерим): " + "; ".join(f"{a} / {b}: {n}" for (a, b), n in sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))), ""]
        out += [f"- {q}" for q in qs] + [""]
        if items:
            idx = sorted({0, len(items) // 2, len(items) - 1})[:3]
            out += ["Примеры:"] + [f"- {items[i][0][0]} / {items[i][0][1]} / {items[i][0][2]}: Сания = {items[i][1]}, "
                                   f"Айгерим = {items[i][2]}" for i in idx] + [""]
    rest = defaultdict(list)
    for f in FIELDS:
        for k, va, vb in disagreements(pairs, f):
            if (f, k) not in placed:
                rest[(f, tuple(sorted((va, vb))))].append(k)
    if rest:
        out += ["## Прочие расхождения (отдельных вопросов пока нет)", ""]
        out += [md_table(["поле", "пара значений", "кропов"], [[f, " / ".join(p), len(ks)] for (f, p), ks in sorted(rest.items())]), ""]
    return "\n".join(out)


def write_csv(path, header, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8-sig") as f:    # BOM: Excel правильно открывает кириллицу
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run(saniya, aigerim, out, disputes_out=None, questions_out=None, say=print):
    a, da = load_labels(saniya)
    b, db = load_labels(aigerim)
    pairs = common_pairs(a, b)
    if not pairs:
        raise InputError("нет общих кропов у двух файлов")
    stats = {f: field_stats(pairs, f) for f in FIELDS}
    c2 = color2_stats(pairs)
    for p in (disputes_out, questions_out):
        if p:
            check_out_path(Path(p).resolve())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(report_md(a, b, pairs, stats, c2, (da, db), (Path(saniya).name, Path(aigerim).name)), encoding="utf-8")
    drows = dispute_rows(pairs)
    if disputes_out:
        write_csv(disputes_out, DISPUTE_HEADER, drows)
    if questions_out:
        Path(questions_out).parent.mkdir(parents=True, exist_ok=True)
        Path(questions_out).write_text(questions_md(pairs), encoding="utf-8")
    ok, lines = claimed_check(stats)
    for s in lines:
        say(s)
    say(f"общих кропов: {len(pairs)}; спорных строк: {len(drows)}; отчёт: {out}")
    return {"pairs": len(pairs), "stats": stats, "color2": c2, "disputes": len(drows), "claimed_ok": ok}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Согласие двух разметчиков КБТУ")
    ap.add_argument("--saniya", default="kbtu_local/gold_people_kbtu_saniya.csv")
    ap.add_argument("--aigerim", default="kbtu_local/gold_people_kbtu_aigerim.csv")
    ap.add_argument("--out", default="eval/results/kbtu_agreement.md")
    ap.add_argument("--disputes-out", default="kbtu_local/kbtu_disputes.csv")
    ap.add_argument("--questions-out", default="kbtu_local/kbtu_rules_questions.md")
    a = ap.parse_args(argv)
    try:
        run(a.saniya, a.aigerim, a.out, a.disputes_out, a.questions_out)
    except InputError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
