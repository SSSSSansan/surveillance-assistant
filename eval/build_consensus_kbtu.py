"""T36. Эталон КБТУ из двух разметок: согласные метки берутся сами, спорные только из колонки «решение» файла споров.

    python -m eval.build_consensus_kbtu \
        --saniya kbtu_local/gold_people_kbtu_saniya.csv --aigerim kbtu_local/gold_people_kbtu_aigerim.csv \
        --disputes kbtu_local/kbtu_disputes.csv --out kbtu_local/consensus_kbtu.csv

Правила (двое разметчиков, голосования «по большинству» нет):
  * оба поставили одно значение                     -> итог = оно, статус «единогласно»;
  * значения разные и в споре есть «решение»        -> итог = решение, статус «решено вручную»;
  * значения разные, решения нет                    -> итог ПУСТОЙ, статус «спор» (считается нерешённым);
  * у одного из двоих поле пустое                   -> итог пустой, статус «один разметчик».
Решение проверяется: значение из словаря поля (color/type из vlm/describers/base.py, visible, gender), голоса в строке
споров совпадают с исходными метками. Исходные метки не меняются. Второй цвет (color_2) необязателен: берётся, если у обоих
одинаково (в том числе оба пусто); иначе пусто и в нерешённые не входит (число печатается отдельно).
Формат выхода как у eval/results/consensus/people_consensus.csv (колонки *_final, *_status, *_votes), его читают
ml.gold --consensus и bench_clothing. Файл должен лежать вне репозитория или в папке, закрытой .gitignore (kbtu_*/).
Число нерешённых полей печатается; --strict: код выхода 2, если они остались.
Когда нерешённых нет, дополнительно пишется --resolved-out (по умолчанию kbtu_local/resolved_gold_kbtu.csv): тот же итог в формате
файла разметчика (labeler = consensus). Его читают bench_clothing --gold и другие скрипты, которым нужен один файл эталона;
имя не подпадает под маску gold_people_*.csv. Пока есть нерешённые поля, этот файл не пишется (старый удаляется).
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.kbtu_agreement import FIELDS, load_labels  # noqa: E402
from eval.kbtu_label import GENDERS, VISIBLE, InputError, check_out_path  # noqa: E402
from vlm.describers.base import COLORS, TYPES  # noqa: E402

UNANIMOUS, MANUAL, DISPUTE, SINGLE = "единогласно", "решено вручную", "спор", "один разметчик"
VOCAB = {"color": COLORS, "type": TYPES, "visible": VISIBLE, "gender": GENDERS}
HEADER = ["dataset", "video_id", "snapshot_id", "person_idx", "box_h", "n_raters"]
for _f in ("color", "type", "gender", "visible"):
    HEADER += [f"{_f}_final", f"{_f}_status", f"{_f}_votes"]
HEADER += ["color_2_final", "color_2_status", "color_2_votes"]


def read_decisions(path, a, b):
    """{(ключ, поле): решение}. Ошибки в файле споров собираются в список и поднимаются вместе."""
    p = Path(path)
    if not p.is_file():
        raise InputError(f"нет файла споров: {p}")
    dec, errs = {}, []
    with open(p, newline="", encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            val = (r.get("решение") or "").strip()
            if not val:
                continue
            fld = (r.get("поле") or "").strip()
            try:
                key = (r["video_id"].strip(), str(r["snapshot_id"]).strip(), int(r["person_idx"]))
            except (KeyError, ValueError, AttributeError):
                errs.append(f"строка {i}: нет ключа кропа")
                continue
            if fld not in VOCAB:
                errs.append(f"строка {i}: поле {fld!r} не из {', '.join(VOCAB)}")
            elif val not in VOCAB[fld]:
                errs.append(f"строка {i}: решение {val!r} не из словаря поля {fld}")
            elif key not in a or key not in b:
                errs.append(f"строка {i}: кропа {key} нет в обеих разметках")
            elif (r.get("значение_Сании") or "").strip() != a[key].get(fld) or \
                    (r.get("значение_Айгерим") or "").strip() != b[key].get(fld):
                errs.append(f"строка {i}: голоса в споре не совпадают с разметками (файл споров устарел?) {key} {fld}")
            else:
                if (key, fld) in dec and dec[(key, fld)] != val:
                    errs.append(f"строка {i}: два разных решения для {key} {fld}")
                dec[(key, fld)] = val
    if errs:
        raise InputError("файл споров с ошибками:\n  " + "\n  ".join(errs))
    return dec


def build(a, b, dec):
    """-> (строки консенсуса, сводка)."""
    rows, summ = [], {f: {UNANIMOUS: 0, MANUAL: 0, DISPUTE: 0, SINGLE: 0} for f in FIELDS}
    c2_diff = 0
    for key in sorted(set(a) & set(b)):
        x, y = a[key], b[key]
        hs = [float(v["box_h"]) for v in (x, y) if v.get("box_h") not in (None, "")]
        out = {"dataset": "kbtu", "video_id": key[0], "snapshot_id": key[1], "person_idx": key[2],
               "box_h": hs[0] if hs else "", "n_raters": 2}
        for f in FIELDS:
            va, vb = x.get(f, ""), y.get(f, "")
            votes = "|".join(f"{n}={v}" for n, v in (("Aigerim", vb), ("Saniya", va)) if v)
            if va and vb and va == vb:
                final, st = va, UNANIMOUS
            elif va and vb:
                final, st = (dec[(key, f)], MANUAL) if (key, f) in dec else ("", DISPUTE)
            else:
                final, st = "", SINGLE
            summ[f][st] += 1
            out[f"{f}_final"], out[f"{f}_status"], out[f"{f}_votes"] = final, st, votes
        c2a, c2b = x.get("color_2", ""), y.get("color_2", "")
        same = c2a == c2b
        c2_diff += not same
        out["color_2_final"] = c2a if same else ""
        out["color_2_status"] = UNANIMOUS if same else "нет согласия"
        out["color_2_votes"] = "|".join(f"{n}={v}" for n, v in (("Aigerim", c2b), ("Saniya", c2a)) if v)
        rows.append(out)
    return rows, summ, c2_diff


RESOLVED_COLS = ["video_id", "snapshot_id", "person_idx", "color", "color_2", "type", "visible", "box_h", "labeler", "gender", "dataset"]


def write_resolved(rows, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(RESOLVED_COLS)
        for r in rows:
            w.writerow([r["video_id"], r["snapshot_id"], r["person_idx"], r["color_final"], r["color_2_final"], r["type_final"],
                        r["visible_final"], r["box_h"], "consensus", r["gender_final"], "kbtu"])


def run(saniya, aigerim, disputes, out, resolved_out=None, say=print):
    a, _ = load_labels(saniya)
    b, _ = load_labels(aigerim)
    if not set(a) & set(b):
        raise InputError("нет общих кропов у двух файлов")
    dec = read_decisions(disputes, a, b)
    check_out_path(Path(out).resolve())
    rows, summ, c2_diff = build(a, b, dec)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    unresolved = sum(s[DISPUTE] + s[SINGLE] for s in summ.values())
    say(f"кропов: {len(rows)}; применено решений: {len(dec)}")
    for f, s in summ.items():
        say(f"  {f}: единогласно {s[UNANIMOUS]}, решено вручную {s[MANUAL]}, нерешённых споров {s[DISPUTE]}, "
            f"поле пусто у одного {s[SINGLE]}")
    say(f"color_2 без согласия (в нерешённые не входит): {c2_diff}")
    say(f"НЕРЕШЁННЫХ ПОЛЕЙ: {unresolved}; файл: {out}")
    if resolved_out:
        check_out_path(Path(resolved_out).resolve())
        if unresolved == 0:
            write_resolved(rows, resolved_out)
            say(f"эталон одним файлом (labeler = consensus): {resolved_out}")
        else:
            Path(resolved_out).unlink(missing_ok=True)
            say(f"эталон одним файлом не записан: есть нерешённые поля ({unresolved})")
    return {"rows": len(rows), "decisions": len(dec), "unresolved": unresolved, "summary": summ, "color2_diff": c2_diff}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Эталон КБТУ из двух разметок и решений по спорам")
    ap.add_argument("--saniya", default="kbtu_local/gold_people_kbtu_saniya.csv")
    ap.add_argument("--aigerim", default="kbtu_local/gold_people_kbtu_aigerim.csv")
    ap.add_argument("--disputes", default="kbtu_local/kbtu_disputes.csv")
    ap.add_argument("--out", default="kbtu_local/consensus_kbtu.csv")
    ap.add_argument("--resolved-out", default="kbtu_local/resolved_gold_kbtu.csv")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    try:
        rep = run(a.saniya, a.aigerim, a.disputes, a.out, a.resolved_out)
    except InputError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    return 2 if a.strict and rep["unresolved"] else 0


if __name__ == "__main__":
    sys.exit(main())
