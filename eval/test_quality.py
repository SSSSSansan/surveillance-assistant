"""Тесты T26 / T29 п.7-8: agent/quality_helpers.py (расчёты из файлов), agent/quality_view.py и страница Methods.
Расчёты проверены на маленьком наборе, где ответ посчитан руками. Страницы запускаются на ЗАГЛУШКЕ streamlit:
ловятся ошибки нашего кода, вид в браузере и PostgreSQL не проверяются. Запуск из корня проекта: py -m eval.test_quality"""
import csv, json, runpy, sys, tempfile
from pathlib import Path
from unittest import mock

from agent import quality_helpers as qh
from agent import quality_view as qv
from agent import ui_theme

ROOT = Path(__file__).resolve().parents[1]
FAILS = 0


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


V = "v1"
tmp = Path(tempfile.mkdtemp())
(tmp / "eval/gold_real").mkdir(parents=True)
(tmp / "eval/gold").mkdir(parents=True)
(tmp / "server_runs2/flat").mkdir(parents=True)
(tmp / "vlm").mkdir()
HDR = ["video_id", "snapshot_id", "person_idx", "labeler", "color", "color_2", "type", "visible", "box_h"]
CROPS = [(0, "red", "red", "да", 50), (1, "red", "blue", "да", 60), (2, "blue", "blue", "да", 100), (3, "black", "black", "да", 200),
         (4, "black", "white", "да", 90), (5, "green", "green", "не видно", 90), (6, "gray", "gray", "да", 90),
         (7, "black", "black", "да", 300)]
for who, ci in (("A", 1), ("B", 2)):
    with open(tmp / f"eval/gold_real/gold_people_{who}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(HDR)
        for c in CROPS:
            vis = c[3]
            w.writerow([V, "sn_0000", c[0], who, c[ci], "", "jacket", vis, c[4]])
(tmp / "eval/gold_real/fewshot_examples.json").write_text(json.dumps([{"video_id": V, "snapshot_id": "sn_0000", "person_idx": 6}]), encoding="utf-8")
for who, counts in (("A", [3, 4, 2]), ("B", [5, 4, 2])):
    with open(tmp / f"eval/gold/gold_frames_{who}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["video_id", "snapshot_id", "labeler", "true_people_count"])
        for i, n in enumerate(counts):
            w.writerow([V, f"sn_{i:04d}", who, n])


def write_pred(name, colors, types, secs):
    with open(tmp / f"server_runs2/flat/{name}.jsonl", "w", encoding="utf-8") as f:
        for (idx, *_rest), col, typ, sec in zip(CROPS, colors, types, secs):
            f.write(json.dumps({"video_id": V, "snapshot_id": "sn_0000", "person_idx": idx, "box_h": _rest[3], "sec": sec,
                                "color": col, "color_2": None, "type": typ, "method": "x", "mode": "crop"}) + "\n")


ALL = ["red", "red", "blue", "black", "black", "green", "gray", "black"]
write_pred("pred_clothing_m1_R1_A", ["red", "x", "blue", "black", "x", "x", "x", "red"], ["jacket", "x", "jacket", "coat", "x", "x", "x", "jacket"], [1.0] * 8)
write_pred("pred_clothing_m2_R1_A", ["black"] * 8, ["unknown"] * 8, [2.0] * 8)
write_pred("pred_clothing_m1_R1_A_repeat2", ["red"] * 8, ["jacket"] * 8, [1.0] * 8)
(tmp / "server_runs2/flat/pred_clothing_m1_R1_A.runs.jsonl").write_text("{}\n", encoding="utf-8")
(tmp / "vlm/snapshots_vlm.json").write_text(json.dumps({"vlm_model": "m1"}), encoding="utf-8")
with open(tmp / "server_runs2/count_m1_R2.jsonl", "w", encoding="utf-8") as f:
    for i, (n, sus) in enumerate([(4, False), (4, False), (9, True)]):
        f.write(json.dumps({"video_id": V, "snapshot_id": f"sn_{i:04d}", "status": "ok", "suspicious": sus, "people_count": n}) + "\n")
(tmp / "server_runs2/count_m1_R2_rep1.1.jsonl").write_text("{}\n", encoding="utf-8")

print("== имена файлов ==")
check("имя VLM-прогона разобрано", qh.parse_name("pred_clothing_qwen3-vl-8b-awq_R1_A") == ("qwen3-vl-8b-awq", "R1", "A", False))
check("повторный прогон узнаётся", qh.parse_name("pred_clothing_m1_R1_A_repeat2")[3] is True)
check("CV-метод Арай разобран", qh.parse_name("hist__crop__B") == ("hist", "crop", "B", False))
check("чужой файл не разбирается", qh.parse_name("sheet_black_blue") is None)

print("== одежда (посчитано руками) ==")
rows, info = qh.clothing_rows(tmp)
check("эталон: 8 объектов, годных 4, споров по цвету 2, few-shot исключён 1",
      (info["objects"], info["usable"], info["conflicts"], info["excluded_fewshot"]) == (8, 4, 2, 1), info)
check("два метода; повтор и .runs не считаются", sorted(r["method"] for r in rows) == ["m1_R1_A", "m2_R1_A"], [r["method"] for r in rows])
m1 = next(r for r in rows if r["model"] == "m1")
check("m1: accuracy 0.75, n=4", m1["n"] == 4 and abs(m1["accuracy"] - 0.75) < 1e-9, m1)
check("m1: macro-F1 только по цветам эталона = 0.7778", abs(m1["macro_f1"] - 7 / 9) < 1e-9, m1["macro_f1"])
check("m1: unknown 0, black pred .25 / gold .5", m1["unknown"] == 0 and m1["black_pred"] == 0.25 and m1["black_gold"] == 0.5)
check("m1: тип accuracy 0.75", abs(m1["type_accuracy"] - 0.75) < 1e-9, m1.get("type_accuracy"))
check("m1: по высоте <80: 1/1, 80-150: 1/1, >150: 1/2", m1["h_<80"] == (1.0, 1) and m1["h_80-150"] == (1.0, 1) and m1["h_>150"] == (0.5, 2), (m1["h_<80"], m1["h_80-150"], m1["h_>150"]))
m2 = next(r for r in rows if r["model"] == "m2")
check("m2 (всё black): accuracy 0.5, macro-F1 0.2222, типа нет", abs(m2["accuracy"] - 0.5) < 1e-9 and abs(m2["macro_f1"] - 2 / 9) < 1e-9 and "type_accuracy" not in m2, m2)
check("строки отсортированы по accuracy", rows[0]["model"] == "m1")
check("доверительный интервал считается", abs(m1["ci"] - 1.96 * (0.75 * 0.25 / 4) ** 0.5) < 1e-9)
check("только одно видео: фильтр по video_id", qh.clothing_rows(tmp, "другое")[0] == [] and len(qh.clothing_rows(tmp, V)[0]) == 2)
check("согласие разметчиков считается (пары A-B)", {x["pair"] for x in qh.agreement_rows(tmp)} == {"A vs B"}, qh.agreement_rows(tmp))

print("== счёт людей ==")
crows, cinfo = qh.count_rows(tmp)
check("эталон кадров: нижняя медиана двух разметчиков", qh.frame_gold(tmp)[0][(V, "sn_0000")] == 3 and qh.frame_gold(tmp)[0][(V, "sn_0001")] == 4)
check("одна строка; подозрительный кадр пропущен, _rep не считается", len(crows) == 1 and crows[0]["n"] == 2 and crows[0]["skipped"] == 1, crows)
check("MAE 0.5, точных 50%, пересчёт 50%, смещение +0.5", crows[0]["mae"] == 0.5 and crows[0]["exact"] == 0.5 and crows[0]["over"] == 0.5 and crows[0]["bias"] == 0.5, crows[0])
check("режим R2 и модель разобраны", crows[0]["mode"] == "R2" and crows[0]["model"] == "m1")

print("== метод чата, подсветка, экспорт ==")
chat = qh.chat_method(tmp)
check("метод чата: модель из snapshots_vlm.json, режим R1", chat["model"] == "m1" and chat["mode"] == "R1" and chat["variant"] in ("A", "B", "C", "D"), chat)
check("чат: подходит строка m1 и не подходит m2", qh.is_chat(m1, chat) and not qh.is_chat(m2, chat))
check("файла вида нет -> метод чата неизвестен, без ошибки", qh.chat_method(tmp / "нет")["model"] is None)
rows[0]["method"] = "<b>x</b>"
t = qh.table_html(rows, qh.CLOTHING_COLS, chat, lambda r: qh.is_chat(r, chat))
check("таблица: метка chat у одной строки, имя экранировано", t.count("chatmark") == 1 and "<b>x</b>" not in t and "&lt;b&gt;" in t, t.count("chatmark"))
rows[0]["method"] = "m1_R1_A"
t = qh.table_html(rows, qh.CLOTHING_COLS)
check("таблица: лучший в колонке подсвечен (accuracy m1)", 'class="best">0.750' in t and 'class="best">0.500' not in t)
check("таблица: unknown лучше когда меньше (оба 0 -> оба лучшие)", t.count('class="best">0.000') >= 2)
check("таблица: пустое значение - прочерк", "<td class=\"\">-</td>" in t)
best = qh.best_values(crows, qh.COUNT_COLS)
check("счёт: лучшее MAE и смещение по модулю", best["mae"] == 0.5 and best["bias"] == 0.5)
md = qh.quality_markdown(rows, info, qh.agreement_rows(tmp), crows, chat)
check("markdown: заголовок, строка (chat), счёт, согласие, пометка про победителя",
      "## Quality" in md and "(chat)" in md and "People count" in md and "A vs B" in md and "not a verdict" in md, md[:200])
check("markdown без данных: no data", "no data" in qh.quality_markdown([], {}, [], []))
check("пустая папка: пустые списки без ошибок", qh.clothing_rows(tmp / "нет")[0] == [] and qh.count_rows(tmp / "нет")[0] == [] and qh.agreement_rows(tmp / "нет") == [])

print("== блоки страниц (заглушка streamlit) ==")
def fake_st():
    st = mock.MagicMock()
    st.cols_made = []

    def cols(spec, **kw):
        out = [mock.MagicMock() for _ in range(len(spec) if isinstance(spec, (list, tuple)) else spec)]
        st.cols_made.extend(out)
        return out
    st.columns.side_effect = cols
    st.tabs.side_effect = cols
    return st

st = fake_st()
r, i, c = qv.render_quality(st, tmp, V)
md_all = " ".join(str(x.args[0]) for x in st.markdown.call_args_list if x.args)
check("Quality: строки, счёт и без ошибок", len(r) == 2 and len(c) == 1 and not st.error.called)
check("Quality: подпись про метод чата и про ±", any("m1_R1_A" in str(x.args[0]) for x in st.caption.call_args_list))
check("Quality: полосы по высоте и таблица счёта", "rbar" in md_all and "qtable" in md_all)
st = fake_st()
qv.render_quality(st, tmp, "нет такого видео")
check("Quality: для видео без эталона - «No data», а не пустые цифры", any("No data" in str(x.args[0]) for x in st.caption.call_args_list))
st = fake_st()
qv.render_comparison(st, tmp, None)
check("Comparison: таблица и пометка «не вердикт»", "qtable" in " ".join(str(x.args[0]) for x in st.markdown.call_args_list if x.args)
      and any("not a verdict" in str(x.args[0]) for x in st.caption.call_args_list))

print("== страница Methods на файлах репозитория ==")
PAGE = str(ROOT / "agent/pages/4_Methods.py")


class StopPage(Exception):
    pass


def run_methods(pick_index=0):
    st = fake_st()
    st.stop.side_effect = StopPage
    st.selectbox.side_effect = lambda label, options, **kw: options[pick_index]
    with mock.patch.dict(sys.modules, {"streamlit": st}):
        try:
            runpy.run_path(PAGE, run_name="__main__")
        except StopPage:
            pass
    return st


st = run_methods()
md_all = " ".join(str(x.args[0]) for m in [st] + st.cols_made for x in m.markdown.call_args_list if x.args)
check("Methods: открывается без ошибок", not st.error.called and 'page-title">Methods' in md_all, st.error.call_args_list)
fr = qh.final_rows(ROOT)
check("итоговая таблица: 7 методов MEVA, цифры Quick и Deep из файла", len(fr) == 7 and
      {r["mode"]: r["color"][0] for r in fr if r["mode"]} == {"Quick": 70.5, "Deep": 85.1} and "КБТУ" not in str(fr), fr)
check("итоговая таблица: русских слов в интерфейсе нет", not any("а" <= ch <= "я" for ch in qh.final_bars_html(fr, "color").lower()))
check("итоговая таблица: файла нет -> пусто", qh.final_rows(tmp) == [])
check("имена методов читаемые, незнакомое имя не меняется", qh.nice_method("qwen3.5-4b-awq_R1_A") == "Qwen3.5-4B · prompt A"
      and qh.nice_method("hist__crop__C") == "Color histogram · variant C" and qh.nice_method("m1_R1_A") == "m1_R1_A")
check("Methods: есть таблицы методов", md_all.count("qtable") >= 1)
if (ROOT / "server_runs2").exists() and any((ROOT / "eval/gold_real").glob("gold_people_*.csv")):
    check("Methods: в репозитории есть данные -> таблица одежды заполнена", "Color histogram" in md_all or "prompt A" in md_all)
    st = run_methods(1)
    check("Methods: выбрано одно видео -> тоже без ошибок", not st.error.called)
check("меню: Methods последним, Labeling убран", [x[0] for x in ui_theme.NAV] == ["assistant", "timeline", "archive", "report", "methods"])

print(f"\nИТОГО провалов: {FAILS}")
sys.exit(1 if FAILS else 0)
