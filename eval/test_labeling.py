"""Тесты T18: страница agent/pages/3_Labeling.py на ЗАГЛУШКЕ streamlit и SQLite.
Ловятся ошибки нашего кода и правила страницы (чужие значения не видны, пустой выбор не сохраняется).
Настоящий Streamlit и PostgreSQL здесь НЕ запускались.
Запуск из корня проекта: py -m eval.test_labeling"""
import json, runpy, sqlite3, sys, tempfile
from pathlib import Path
from unittest import mock

from agent import tools, ui_theme
from agent.demo_db import Shim
from database import gold_loader as gl

ROOT = Path(__file__).resolve().parents[1]
PAGE = str(ROOT / "agent" / "pages" / "3_Labeling.py")
FAILS = 0
V = "vid1"


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


class StopPage(Exception):
    pass


class Rerun(Exception):
    pass


class SS(dict):
    __getattr__ = dict.get
    def __setattr__(self, k, v): self[k] = v


TMP = Path(tempfile.mkdtemp())
(TMP / "full").mkdir()
(TMP / "frames").mkdir()
for nm in ("sn_0000_p00", "sn_0000_p01"):
    (TMP / "full" / f"{nm}.jpg").write_bytes(b"x")
(TMP / "frames" / "sn_0000.jpg").write_bytes(b"x")


def new_db():
    raw = sqlite3.connect(":memory:", check_same_thread=False)
    c = Shim(raw)
    gl.apply_schema(c)
    crops = [{"crop_id": f"sn_0000_p{i:02d}", "video_id": V, "snapshot_id": "sn_0000", "person_idx": i, "t": 0.0,
              "box_h": 120.0, "kept": True, "reason": None, "frame_path": "frames/sn_0000.jpg",
              "path": "t.jpg", "full_path": f"data/v/crops/full/sn_0000_p{i:02d}.jpg"} for i in range(2)]
    p = TMP / "c.json"; p.write_text(json.dumps(crops)); gl.load_crops_index(str(p), c)
    fr = [{"video_id": V, "snapshot_id": "sn_0000", "t": 0.0, "frame_path": "frames/sn_0000.jpg", "people_count": 99}]
    p = TMP / "f.json"; p.write_text(json.dumps(fr)); gl.load_frames_index(str(p), c)
    return c


def make_st(widgets=None, pressed=(), name="Aigerim", mode=None):
    """widgets: {префикс ключа: значение}; pressed: ключи нажатых кнопок (по префиксу)."""
    widgets = widgets or {}
    st = mock.MagicMock()
    st.session_state = SS()

    def find(key):
        for pre, v in widgets.items():
            if key and key.startswith(pre):
                return v
        return None

    def selectbox(label, options, key=None, **kw):
        v = find(key)
        return v if v is not None else options[0]

    def radio(label, options, key=None, **kw):
        if key == "gold_mode":
            return mode or options[0]
        v = find(key)
        return v if v is not None else options[0]

    def text_input(label, key=None, **kw):
        return name if key == "gold_labeler" else kw.get("value", "")

    def number_input(label, key=None, **kw):
        v = find(key)
        return v if v is not None else kw.get("value", 0)

    def button(label, key=None, **kw):
        return any(key and key.startswith(p) for p in pressed)

    def cols(spec, **kw):
        k = len(spec) if isinstance(spec, (list, tuple)) else spec
        out = []
        for _ in range(k):
            m = mock.MagicMock()
            m.selectbox.side_effect = selectbox; m.text_input.side_effect = text_input
            m.radio.side_effect = radio; m.button.side_effect = button
            out.append(m)
        st.cols_made.extend(out)
        return out
    st.cols_made = []
    st.stop.side_effect = StopPage
    st.rerun.side_effect = Rerun
    st.columns.side_effect = cols
    st.selectbox.side_effect = selectbox; st.radio.side_effect = radio; st.text_input.side_effect = text_input
    st.number_input.side_effect = number_input; st.button.side_effect = button
    return st


def run(st, conn, root=TMP, mode_pg=True):
    s = ui_theme.Settings(base_url="x", model="m", db_mode=ui_theme.PG if mode_pg else ui_theme.DEMO, clips_root=str(root))
    err = None
    with mock.patch.dict(sys.modules, {"streamlit": st}), \
            mock.patch.object(ui_theme, "setup_page", return_value=s), \
            mock.patch.object(tools, "_connect", return_value=conn), \
            mock.patch.object(ui_theme, "demo_conn", return_value=conn):
        try:
            runpy.run_path(PAGE, run_name="__main__")
        except (StopPage, Rerun) as e:
            err = type(e).__name__
    return err


def n(conn, sql):
    cur = conn.cursor(); cur.execute(sql); v = cur.fetchall()[0][0]; cur.close(); return v


def calls(st, name):
    out = []
    for m in [st] + st.cols_made:
        out += list(getattr(m, name).call_args_list)
    return out


print("== страница разметки на заглушке ==")
c = new_db()
st = make_st()
run(st, c)
check("открывается: картинка кропа показана, без ошибок", len(calls(st, "image")) == 1 and not st.error.called
      and "sn_0000_p00" in str(calls(st, "image")[0]), (calls(st, "image"), st.error.call_args_list))
sel = [x.args[0] for x in calls(st, "selectbox")]
check("выбор цвета и типа содержит словарь и «— choose —»", any(len(o) == 15 and o[0].startswith("—") for o in [x.args[1] for x in calls(st, "selectbox")]))

st = make_st(name="")
check("без имени: предупреждение и остановка", run(st, c) == "StopPage" and st.warning.called and not calls(st, "image"))

st = make_st(pressed=("save_",))
err = run(st, c)
check("«Save» без выбора цвета и типа: ошибка, в базу ничего", st.error.called and n(c, "SELECT COUNT(*) FROM labels_gold_people") == 0, st.error.call_args_list)

st = make_st(widgets={"color_": "red", "type_": "sweater", "color2_": "white", "vis_": "спиной"}, pressed=("save_",))
err = run(st, c)
check("«Save» без гендера: ошибка, в базу ничего", st.error.called and "gender" in str(st.error.call_args).lower()
      and n(c, "SELECT COUNT(*) FROM labels_gold_people") == 0, st.error.call_args_list)
st = make_st(widgets={"color_": "red", "type_": "sweater", "color2_": "white", "vis_": "спиной", "gender_": "female"}, pressed=("save_",))
err = run(st, c)
cur = c.cursor(); cur.execute("SELECT color, color_2, type, visible, labeler, box_h, person_idx, gender, dataset FROM labels_gold_people"); row = cur.fetchall()
check("«Save»: запись с разметчиком, box_h, гендером и датасетом, затем перезапуск", err == "Rerun" and row == [("red", "white", "sweater", "спиной", "Aigerim", 120.0, 0, "female", "meva")], (err, row))

st = make_st()
run(st, c)
check("после сохранения показан следующий кроп", "sn_0000_p01" in str(calls(st, "image")[0]))

st = make_st(pressed=("skip_",))
check("«Skip» перезапускает и ничего не пишет", run(st, c) == "Rerun" and n(c, "SELECT COUNT(*) FROM labels_gold_people") == 1)

st = make_st(pressed=("undo_",))
st.session_state["gold_last"] = (V, "sn_0000", 0)
check("«Undo last» удаляет свою последнюю разметку", run(st, c) == "Rerun" and n(c, "SELECT COUNT(*) FROM labels_gold_people") == 0)

st = make_st(widgets={"vis_": "не видно"}, pressed=("save_",))
run(st, c)
check("«не видно»: цвет и тип можно не выбирать (unknown)", n(c, "SELECT COUNT(*) FROM labels_gold_people WHERE color='unknown' AND type='unknown' AND visible='не видно'") == 1)

# чужие значения не видны
c2 = new_db()
gl.save_people_label(c2, V, "sn_0000", 0, "Arai", "green", "coat", "да")
st = make_st(name="Aigerim")
run(st, c2)
txt = " ".join(str(x) for m in [st] + st.cols_made for x in m.mock_calls)
check("чужая разметка не показывается: имя другого разметчика и его значения нигде не выводятся",
      "Arai" not in txt and "по умолч" not in txt and all("coat" not in str(x) for x in calls(st, "caption") + calls(st, "image")))
check("кроп с одной чужой оценкой идёт первым", "sn_0000_p00" in str(calls(st, "image")[0]))

# нет картинки
st = make_st()
run(st, new_db(), root=TMP / "empty_dir_that_does_not_exist")
check("нет файла картинки: понятная ошибка про папку", any("Folder with clips" in str(x) for x in calls(st, "error")))

# режим кадров
c3 = new_db()
st = make_st(mode="People count (frames)")
run(st, c3)
check("кадры: картинка кадра, число модели нигде не показано", len(calls(st, "image")) == 1 and "99" not in str(calls(st, "image")))
st = make_st(mode="People count (frames)", widgets={"n_": 12}, pressed=("fsave_",))
check("кадры: сохранение числа", run(st, c3) == "Rerun" and n(c3, "SELECT true_people_count FROM labels_gold_frames") == 12)
st = make_st(mode="People count (frames)")
run(st, c3)
check("кадры: после сохранения все посчитаны", st.success.called)

# пустая база и демо
raw = sqlite3.connect(":memory:", check_same_thread=False); empty = Shim(raw); gl.apply_schema(empty)
st = make_st()
check("пустые таблицы: подсказка, а не ошибка", run(st, empty) == "StopPage" and st.info.called and not st.error.called)
st = make_st()
run(st, empty, mode_pg=False)
check("демо-режим: пояснение про PostgreSQL", any("Demo" in str(x) for x in calls(st, "info")))

print("== этап 4: датасет, гендер, разрешение расхождений ==")
from database import stage4_loader as s4

# датасет kbtu: свои кропы, не смешиваются с meva
(TMP / "full" / "kn_0000_p00.jpg").write_bytes(b"x")
kc = [{"crop_id": "kn_0000_p00", "video_id": "kv1", "snapshot_id": "kn_0000", "person_idx": 0, "t": 0.0, "box_h": 150.0,
       "kept": True, "reason": None, "frame_path": "frames/k.jpg", "path": "t.jpg", "full_path": "data/k/full/kn_0000_p00.jpg"}]
pk = TMP / "kc.json"; pk.write_text(json.dumps(kc))
c4 = new_db()
check("загрузка кропов с --dataset kbtu", gl.load_crops_index(str(pk), c4, dataset="kbtu")["ok"]
      and n(c4, "SELECT COUNT(*) FROM gold_crops WHERE dataset = 'kbtu'") == 1 and n(c4, "SELECT COUNT(*) FROM gold_crops WHERE dataset = 'meva'") == 2)
check("плохой dataset отклонён", not gl.load_crops_index(str(pk), c4, dataset="x")["ok"])
st = make_st(widgets={"gold_dataset": "kbtu"})
run(st, c4)
check("датасет kbtu: показан только кроп kbtu", len(calls(st, "image")) == 1 and "kn_0000_p00" in str(calls(st, "image")[0]), calls(st, "image"))
st = make_st(widgets={"gold_dataset": "kbtu", "color_": "red", "type_": "coat", "gender_": "male"}, pressed=("save_",))
run(st, c4)
check("разметка в kbtu пишет dataset=kbtu и гендер", n(c4, "SELECT COUNT(*) FROM labels_gold_people WHERE dataset = 'kbtu' AND gender = 'male' AND video_id = 'kv1'") == 1)
st = make_st(widgets={"gold_dataset": "meva"})
run(st, c4)
check("датасет meva: кропа kbtu нет в очереди", "kn_0000" not in str(calls(st, "image")))
c5 = new_db()
st = make_st(widgets={"gold_dataset": "kbtu"})
check("нет данных датасета: подсказка про --dataset kbtu, не ошибка", run(st, c5) == "StopPage" and st.info.called
      and "--dataset kbtu" in str(st.info.call_args) and not st.error.called)

# режим «гендер»: добавляет гендер к своей разметке, цвет и тип не трогает
c6 = new_db()
gl.save_people_label(c6, V, "sn_0000", 0, "Aigerim", "green", "coat", "да")     # старая разметка без гендера
gl.save_people_label(c6, V, "sn_0000", 1, "Arai", "red", "coat", "да")           # чужая: мне не нужна
st = make_st(mode="Gender (labeled crops)")
run(st, c6)
check("гендер: показан мой размеченный кроп без гендера; цвет и тип не показаны",
      len(calls(st, "image")) == 1 and "sn_0000_p00" in str(calls(st, "image")[0])
      and "green" not in " ".join(str(x) for m in [st] + st.cols_made for x in m.mock_calls if "selectbox" not in str(x)))
st = make_st(mode="Gender (labeled crops)", pressed=("gsave_",))
run(st, c6)
check("гендер: без выбора ошибка, в базу ничего", st.error.called and n(c6, "SELECT COUNT(*) FROM labels_gold_people WHERE gender IS NOT NULL") == 0)
st = make_st(mode="Gender (labeled crops)", widgets={"ggender_": "female"}, pressed=("gsave_",))
check("гендер: сохранение и перезапуск", run(st, c6) == "Rerun")
cur = c6.cursor(); cur.execute("SELECT color, type, gender FROM labels_gold_people WHERE labeler = 'Aigerim'")
check("гендер добавлен, цвет и тип прежние", cur.fetchall() == [("green", "coat", "female")])
check("чужая разметка не изменилась", n(c6, "SELECT COUNT(*) FROM labels_gold_people WHERE labeler = 'Arai' AND gender IS NULL") == 1)
st = make_st(mode="Gender (labeled crops)")
run(st, c6)
check("гендер: всё сделано -> сообщение", st.success.called and not calls(st, "image"))
check("save_gender_label без своей разметки отклоняется", not gl.save_gender_label(c6, V, "sn_0000", 1, "Aigerim", "male")[0])
check("save_gender_label: плохое значение", not gl.save_gender_label(c6, V, "sn_0000", 0, "Aigerim", "x")[0])

# режим разрешения расхождений
c7 = new_db()
for who, col in (("Aigerim", "red"), ("Arai", "blue"), ("Sania", "green")):
    gl.save_people_label(c7, V, "sn_0000", 0, who, col, "coat", "да", gender="male")
st = make_st(mode="Resolve disagreements")
run(st, c7)
rows_shown = [x.args[0] for x in calls(st, "dataframe") if x.args]
check("разрешение: предупреждение, картинка и ответы всех трёх",
      st.warning.called and len(calls(st, "image")) == 1 and rows_shown and len(rows_shown[0]) == 3, rows_shown)
st = make_st(mode="Resolve disagreements", widgets={"rcolor_": "blue", "rtype_": "coat", "rvis_": "да", "rgender_": "male"},
             pressed=("rsave_",))
check("разрешение: сохранение и перезапуск", run(st, c7) == "Rerun")
cur = c7.cursor(); cur.execute("SELECT color, type, gender, resolved_by FROM gold_people_resolved")
check("решение записано с именем", cur.fetchall() == [("blue", "coat", "male", "Aigerim")])
check("исходные метки не затёрты", n(c7, "SELECT COUNT(DISTINCT color) FROM labels_gold_people") == 3)
cur = c7.cursor(); cur.execute("SELECT color, source FROM gold_people_consensus"); check("вью: итог = решение", cur.fetchall() == [("blue", "resolved")])
st = make_st(mode="Resolve disagreements")
run(st, c7)
check("разрешение: расхождений не осталось", st.success.called and not calls(st, "image"))

check("Labeling нет в меню, сама страница остаётся", "labeling" not in [x[0] for x in ui_theme.NAV] and Path(PAGE).exists())
print(f"\nИТОГО провалов: {FAILS}")
sys.exit(1 if FAILS else 0)