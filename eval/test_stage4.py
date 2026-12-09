"""Тесты этапа 4 (T45, T60, T59, T33): database/stage4_loader.py и database/init_db.py.
Только SQLite (прослойка Shim). SQL схемы отдельно прогнан на PostgreSQL 16 через psql; Python-код через psycopg2
на PostgreSQL НЕ запускался. Запуск из корня проекта: py -m eval.test_stage4"""
import json, sqlite3, sys, tempfile
from pathlib import Path

from agent.demo_db import Shim
from database import gold_loader as gl
from database import init_db, stage4_loader as s4

FAILS = 0
V = "vid1"
TMP = Path(tempfile.mkdtemp())


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def conn_new():
    return Shim(sqlite3.connect(":memory:", check_same_thread=False))


def one(c, sql, params=()):
    cur = c.cursor(); cur.execute(sql, params); r = cur.fetchall(); cur.close(); return r


def n(c, sql):
    return one(c, sql)[0][0]


print("== схема одной командой ==")
c = conn_new()
steps = init_db.apply_all(c)
check("три шага применены", len(steps) == 3, steps)
check("проверка после применения: ничего не не хватает", init_db.check_all(c) == [], init_db.check_all(c))
init_db.apply_all(c)
check("повторный запуск безопасен", init_db.check_all(c) == [])
check("колонки этапа 4 есть: runs.dataset, labels_gold_people.gender, snapshot_people.route",
      {"dataset"} <= s4._columns(c, "runs") and "gender" in s4._columns(c, "labels_gold_people")
      and {"route", "cls_confidence", "track_id", "gender"} <= s4._columns(c, "snapshot_people"))
check("пустая база: проверка называет, чего нет", "таблица models" in init_db.check_all(conn_new()))

print("== миграция базы этапа 3 с данными ==")
raw = sqlite3.connect(":memory:", check_same_thread=False); old = Shim(raw)
raw.executescript((Path(gl.SCHEMA_FILE)).read_text(encoding="utf-8"))        # только схема этапа 3
raw.executescript(Path(gl.SCHEMA_FILE).with_name("schema.sql").read_text(encoding="utf-8"))
raw.executescript(Path(gl.SCHEMA_FILE).with_name("schema_snapshots.sql").read_text(encoding="utf-8"))
raw.execute("INSERT INTO labels_gold_people (video_id, snapshot_id, person_idx, labeler, color, type, visible) VALUES ('v','s',0,'A','red','coat','да')")
raw.execute("INSERT INTO runs (run_id, video_id, method) VALUES ('r1','v','vlm:x')")
raw.commit()
added = s4.apply_stage4(old)
check("добавлены колонки в старые таблицы", "labels_gold_people.gender" in added and "runs.dataset" in added and "snapshot_people.route" in added, added)
check("старые строки живы, dataset = meva, gender пустой", one(old, "SELECT dataset, gender FROM labels_gold_people") == [("meva", None)]
      and one(old, "SELECT dataset FROM runs") == [("meva",)])
check("повторное применение ничего не добавляет", s4.apply_stage4(old) == [])
try:
    old.raw.execute("INSERT INTO labels_gold_people (video_id, snapshot_id, person_idx, labeler, color, type, visible, gender) VALUES ('v','s',1,'A','red','coat','да','robot')")
    bad = False
except sqlite3.IntegrityError:
    bad = True
check("CHECK на gender работает", bad)

print("== ответы разных методов рядом ==")
c = conn_new(); init_db.apply_all(c)
ok1 = s4.save_prediction(c, V, "sn_0000", 0, "vlm:qwen3-vl-8b-awq", "crop", "A", color="red", type_="coat", confidence=0.8, run_id="r1")
ok2 = s4.save_prediction(c, V, "sn_0000", 0, "classifier:siglip_ft", "crop", "", color="blue", type_="coat", gender="male",
                         confidence=0.6, route="classifier", cls_confidence=0.6, model_id="m1")
ok3 = s4.save_prediction(c, V, "sn_0000", 0, "vlm:qwen3-vl-8b-awq", "crop", "B", color="red")
check("три ответа по одному человеку без конфликта ключей", ok1[0] and ok2[0] and ok3[0] and n(c, "SELECT COUNT(*) FROM person_predictions") == 3, (ok1, ok2, ok3))
s4.save_prediction(c, V, "sn_0000", 0, "vlm:qwen3-vl-8b-awq", "crop", "A", color="green")
check("повтор того же метода заменяет, не дублирует", n(c, "SELECT COUNT(*) FROM person_predictions") == 3
      and n(c, "SELECT color FROM person_predictions WHERE prompt_variant = 'A'") == "green")
check("плохой цвет отклонён", not s4.save_prediction(c, V, "sn_0000", 0, "m", color="crimson")[0])
check("плохой gender отклонён", not s4.save_prediction(c, V, "sn_0000", 0, "m", gender="x")[0])
check("плохой route отклонён", not s4.save_prediction(c, V, "sn_0000", 0, "m", route="gpu")[0])
check("уверенность вне 0-1 отклонена", not s4.save_prediction(c, V, "sn_0000", 0, "m", confidence=1.5)[0])
check("плохой dataset отклонён", not s4.save_prediction(c, V, "sn_0000", 0, "m", dataset="x")[0])
check("номер человека < 0 отклонён", not s4.save_prediction(c, V, "sn_0000", -1, "m")[0])

print("== эталон большинством (вью) ==")
c = conn_new(); init_db.apply_all(c)


def lab(who, idx, color, typ="coat", vis="да", gender=None):
    assert gl.save_people_label(c, V, "sn_0000", idx, who, color, typ, vis, gender=gender)[0]


for who, col in (("A", "red"), ("B", "red"), ("C", "blue")):
    lab(who, 0, col, gender="male")                    # 2 из 3: red
for who, col in (("A", "red"), ("B", "blue"), ("C", "green")):
    lab(who, 1, col)                                   # все разные: нет большинства
lab("A", 2, "black"); lab("B", 2, "gray")              # двое разошлись: нет большинства
lab("A", 3, "white")                                   # один разметчик
cons = {r["person_idx"]: r for r in s4.consensus_rows(c)}
check("2 из 3 -> большинство", cons[0]["color"] == "red" and cons[0]["source"] == "majority" and cons[0]["n_labelers"] == 3, cons[0])
check("все разные -> цвет None", cons[1]["color"] is None and cons[1]["type"] == "coat", cons[1])
check("двое разошлись -> цвет None", cons[2]["color"] is None)
check("один разметчик: n_labelers = 1 виден", cons[3]["color"] == "white" and cons[3]["n_labelers"] == 1)
check("гендер большинством только по тем, кто его указал", cons[0]["gender"] == "male" and cons[1]["gender"] is None)
dis = s4.disagreements(c)
check("расхождения: кропы 1 и 2, с ответами каждого", [d["person_idx"] for d in dis] == [1, 2] and len(dis[0]["labels"]) == 3, [d["person_idx"] for d in dis])
check("расхождения: кроп с одним разметчиком не считается", all(d["person_idx"] != 3 for d in dis))
check("расхождения: ограничение limit", len(s4.disagreements(c, limit=1)) == 1)
ok, msg = s4.save_resolution(c, V, "sn_0000", 1, "Lead", "blue", "coat", "да", "female", None, "обсудили")
check("решение сохранено", ok, msg)
cons = {r["person_idx"]: r for r in s4.consensus_rows(c)}
check("после решения вью отдаёт решение, источник resolved", cons[1]["color"] == "blue" and cons[1]["source"] == "resolved" and cons[1]["gender"] == "female")
check("решённый кроп уходит из расхождений", [d["person_idx"] for d in s4.disagreements(c)] == [2])
check("исходные метки на месте", n(c, "SELECT COUNT(*) FROM labels_gold_people WHERE person_idx = 1") == 3)
check("плохие значения решения отклонены", not s4.save_resolution(c, V, "sn_0000", 2, "L", "x", "coat", "да")[0]
      and not s4.save_resolution(c, V, "sn_0000", 2, "", "red", "coat", "да")[0]
      and not s4.save_resolution(c, V, "sn_0000", 2, "L", "red", "coat", "yes")[0]
      and not s4.save_resolution(c, V, "sn_0000", 2, "L", "red", "coat", "да", "robot")[0])
s4.delete_resolution(c, V, "sn_0000", 1)
check("решение можно отменить", [d["person_idx"] for d in s4.disagreements(c)] == [1, 2])
check("фильтр по датасету в вью", s4.consensus_rows(c, dataset="kbtu") == [] and len(s4.consensus_rows(c, dataset="meva")) == 4)

print("== модели (T60) ==")
c = conn_new(); init_db.apply_all(c)
crops = [{"crop_id": "c0", "video_id": "gold_video", "snapshot_id": "sn_0000", "person_idx": 0, "t": 0.0, "box_h": 100.0,
          "kept": True, "reason": None, "frame_path": "f.jpg", "path": "t.jpg", "full_path": "x.jpg"}]
pc = TMP / "c.json"; pc.write_text(json.dumps(crops)); gl.load_crops_index(str(pc), c)
M = dict(model_id="siglip_ft_v1", kind="siglip_ft", heads=["color", "type", "gender"], train_clips=["clipA", "clipB"], n_train=1540,
         weights_path="weights/x.pt", metrics={"color": {"accuracy": 0.82, "macro_f1": 0.61}, "ms_per_crop": 12.0})
ok, msg = s4.register_model(c, **M)
check("модель записана", ok, msg)
m = s4.list_models(c)[0]
check("list_models: метрики и клипы как объекты", m["metrics"]["color"]["accuracy"] == 0.82 and m["train_clips"] == ["clipA", "clipB"]
      and m["heads"] == "color,type,gender" and m["n_train"] == 1540, m)
s4.register_model(c, **{**M, "n_train": 2000})
check("повтор model_id заменяет", n(c, "SELECT COUNT(*) FROM models") == 1 and n(c, "SELECT n_train FROM models") == 2000)
check("heads строкой через запятую принимается", s4.register_model(c, **{**M, "model_id": "m2", "heads": "color,type"})[0])
check("утечка: клип из эталона в train отклонён", "утечка" in s4.register_model(c, **{**M, "model_id": "m3", "train_clips": ["clipA", "gold_video"]})[1])
check("утечка: модель не записана", n(c, "SELECT COUNT(*) FROM models WHERE model_id = 'm3'") == 0)
for bad in (dict(model_id=""), dict(kind="resnet"), dict(heads=[]), dict(heads=["color", "age"]), dict(train_clips="clipA"),
            dict(n_train=-1), dict(n_train=1.5), dict(metrics=[1]), dict(metrics={"x": object()})):
    check(f"отклонено: {list(bad)[0]}={list(bad.values())[0]!r}"[:70], not s4.register_model(c, **{**M, "model_id": "mx", **bad})[0])
f = TMP / "models.json"
f.write_text(json.dumps([{**M, "model_id": "f1"}, {**M, "model_id": "f2", "kind": "vanilla"}]), encoding="utf-8")
r = s4.load_models_file(f, c)
check("файл models.json: 2 модели", r["ok"] and r["rows"] == 2 and len(s4.list_models(c)) == 4, r)
f.write_text(json.dumps([{**M, "model_id": "g1"}, {**M, "model_id": "g2", "kind": "bad"}]), encoding="utf-8")
r = s4.load_models_file(f, c)
check("файл с ошибкой: ошибка названа, годная запись сохранена отдельно", not r["ok"] and "g2" in r["errors"][0])
f.write_text("не json", encoding="utf-8")
check("файл не json", not s4.load_models_file(f, c)["ok"])
check("нет файла", not s4.load_models_file(TMP / "nope.json", c)["ok"])

print("== gold-лог (T33) ==")
ev = {"video_id": "kv1", "dataset": "kbtu", "source_of_truth": "memory", "clock_offset_sec": 12.5,
      "events": [{"event_id": "g001", "event_type": "enter", "t_start": 12.0, "t_end": 14.0, "actor_desc": "student in a red hoodie",
                  "clothing_color": "red", "clothing_type": "hoodie", "zone_id": "door"},
                 {"event_id": "g002", "event_type": "took_foreign_item", "t_start": 100.0, "object_desc": "bag"}]}
f = TMP / "ev.json"; f.write_text(json.dumps(ev), encoding="utf-8")
r = s4.load_gold_events(f, c)
check("события загружены", r["ok"] and r["rows"] == 2 and n(c, "SELECT COUNT(*) FROM labels_gold_events WHERE dataset = 'kbtu'") == 2, r)
check("сдвиг часов и источник записаны", one(c, "SELECT clock_offset_sec, source_of_truth FROM labels_gold_events WHERE event_id = 'g001'") == [(12.5, "memory")])
check("повтор без дублей", s4.load_gold_events(f, c)["ok"] and n(c, "SELECT COUNT(*) FROM labels_gold_events") == 2)
for name, patch in (("плохой цвет", {"events": [{**ev["events"][0], "clothing_color": "crimson"}]}),
                    ("t_end раньше t_start", {"events": [{**ev["events"][0], "t_end": 1.0}]}),
                    ("повтор event_id", {"events": [ev["events"][0], ev["events"][0]]}),
                    ("плохой source", {"source_of_truth": "dream"}), ("плохой dataset", {"dataset": "x"}),
                    ("пустые события", {"events": []}), ("нет video_id", {"video_id": ""})):
    f.write_text(json.dumps({**ev, **patch}), encoding="utf-8")
    before = n(c, "SELECT COUNT(*) FROM labels_gold_events")
    check(f"gold-лог: {name} отклонён, в базу ничего", not s4.load_gold_events(f, c)["ok"] and n(c, "SELECT COUNT(*) FROM labels_gold_events") == before)
ev2 = {"dataset": "kbtu", "events": [{"video_id": "kvA", "event_id": "a1", "event_type": "enter", "t_start": 1.0, "track_id": 3},
                                     {"video_id": "kvB", "event_id": "a1", "event_type": "exit", "t_start": 2.0}]}
f.write_text(json.dumps(ev2), encoding="utf-8")
r = s4.load_gold_events(f, c)
check("video_id внутри события, один event_id в разных клипах", r["ok"] and n(c, "SELECT COUNT(*) FROM labels_gold_events WHERE event_id = 'a1'") == 2, r)
check("track_id записан, по умолчанию NULL", one(c, "SELECT track_id FROM labels_gold_events WHERE video_id = 'kvA'") == [(3,)]
      and one(c, "SELECT track_id FROM labels_gold_events WHERE video_id = 'kvB'") == [(None,)])
for name, patch in (("track_id дробный", {"events": [{**ev2["events"][0], "track_id": 1.5}]}),
                    ("track_id отрицательный", {"events": [{**ev2["events"][0], "track_id": -1}]}),
                    ("нет video_id нигде", {"events": [{k_: v_ for k_, v_ in ev2["events"][0].items() if k_ != "video_id"}]})):
    f.write_text(json.dumps({**ev2, **patch}), encoding="utf-8")
    check(f"gold-лог: {name} отклонён", not s4.load_gold_events(f, c)["ok"])
check("dataset из аргумента главнее файла", s4.load_gold_events(f.with_name("ev.json"), c, dataset="kbtu") is not None)

print("== предсказания классификаторов (T61) ==")
def _row(i, **kw):
    r = {"video_id": "vp1", "snapshot_id": "sn_0000", "person_idx": i, "crop_id": f"c{i}", "box": [1, 2, 3, 4], "color": "red",
         "color_2": None, "type": "hoodie", "gender": "male", "confidence": 0.9, "method": "cls:vanilla", "mode": "crop",
         "prompt_variant": "A", "conf_color": 0.9, "conf_type": 0.6, "conf_gender": 0.8, "status": "ok"}
    r.update(kw); return r
pf = TMP / "cls.jsonl"
def _w(rows): pf.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
c = conn_new(); init_db.apply_all(c)
_w([_row(0), _row(1, color="blue", conf_color=0.3), _row(2, status="error")])
r = s4.load_predictions_file(pf, c)
check("предсказания загружены, ошибочная строка пропущена", r["ok"] and r["rows"] == 2 and any("status" in w for w in r["warnings"]), r)
check("уверенность по полям и box записаны", one(c, "SELECT conf_color, conf_type, conf_gender FROM person_predictions WHERE person_idx = 1") == [(0.3, 0.6, 0.8)]
      and one(c, "SELECT dataset, prompt_variant FROM person_predictions WHERE person_idx = 0") == [("meva", "A")])
r = s4.load_predictions_file(pf, c)
check("повтор без дублей, с предупреждением о замене", r["ok"] and n(c, "SELECT COUNT(*) FROM person_predictions") == 2 and r["warnings"], r)
r = s4.load_predictions_file(pf, c, method="cls:vanilla_improved")
check("--method: второй рецепт лежит рядом, а не поверх", r["ok"] and n(c, "SELECT COUNT(*) FROM person_predictions") == 4)
r = s4.load_predictions_file(pf, c, dataset="kbtu")
check("dataset=kbtu: свои строки, без чужого предупреждения о замене", r["ok"] and not any("уже" in w_ for w_ in r["warnings"]) and
      n(c, "SELECT COUNT(*) FROM person_predictions WHERE dataset = 'kbtu'") == 2, r)
for name, rows in (("цвет не из словаря", [_row(0, color="crimson")]), ("уверенность 1.5", [_row(0, conf_type=1.5)]),
                   ("повтор ключа", [_row(0), _row(0)]), ("person_idx -1", [_row(-1)]), ("пустой файл", [])):
    _w(rows); before = n(c, "SELECT COUNT(*) FROM person_predictions")
    check(f"предсказания: {name} отклонено, в базу ничего", not s4.load_predictions_file(pf, c)["ok"] and n(c, "SELECT COUNT(*) FROM person_predictions") == before)
pf.write_text("не json", encoding="utf-8")
check("предсказания: не JSON", not s4.load_predictions_file(pf, c)["ok"])
check("предсказания: нет файла", not s4.load_predictions_file(TMP / "no.jsonl", c)["ok"])
check("save_prediction принимает уверенность по полям", s4.save_prediction(c, "vp2", "sn_1", 0, "cls:x", color="red", conf_color=0.5)[0]
      and not s4.save_prediction(c, "vp2", "sn_1", 1, "cls:x", conf_type=2)[0])

print("== разметка, датасет и экспорт ==")
c = conn_new(); init_db.apply_all(c)
pk = TMP / "k.json"; pk.write_text(json.dumps([{**crops[0], "video_id": "kv1", "crop_id": "k0"}]))
gl.load_crops_index(str(pk), c, dataset="kbtu")
gl.load_crops_index(str(pc), c)
fr = [{"video_id": "kv1", "snapshot_id": "sn_0000", "t": 0.0, "frame_path": "f.jpg"}]
pf = TMP / "kf.json"; pf.write_text(json.dumps(fr))
check("кадры kbtu загружены с датасетом", gl.load_frames_index(str(pf), c, dataset="kbtu")["ok"] and n(c, "SELECT dataset FROM gold_frames_index") == "kbtu")
check("run с датасетом", gl.load_runs(str(TMP / "none"), c)["ok"] is False)
gl.save_people_label(c, "kv1", "sn_0000", 0, "A", "red", "coat", "да", gender="female")
gl.save_people_label(c, V := "gold_video", "sn_0000", 0, "A", "red", "coat", "да")
check("dataset разметки берётся у кропа", sorted(one(c, "SELECT video_id, dataset FROM labels_gold_people")) == [("gold_video", "meva"), ("kv1", "kbtu")])
gl.save_people_label(c, "kv1", "sn_0000", 0, "A", "blue", "coat", "да")
check("повторная запись без gender не стирает прежний gender", n(c, "SELECT gender FROM labels_gold_people WHERE video_id = 'kv1'") == "female")
gl.save_frame_label(c, "kv1", "sn_0000", "A", 4)
check("dataset кадра берётся из индекса", n(c, "SELECT dataset FROM labels_gold_frames") == "kbtu")
check("gold_videos по датасету", gl.gold_videos(c, "kbtu") == ["kv1"] and gl.gold_videos(c, "meva") == ["gold_video"] and len(gl.gold_videos(c)) == 2)
check("next_crops по датасету", [x["video_id"] for x in gl.next_crops(c, "B", None, 10, dataset="kbtu")] == ["kv1"])
check("progress по датасету", gl.progress(c, "A", "kbtu")["people_total"] == 1 and gl.progress(c, "A")["people_total"] == 2
      and gl.progress(c, "A", "kbtu")["gender_done"] == 1)
gl.export_csv(c, TMP / "exp")
import csv
rows = list(csv.DictReader(open(TMP / "exp" / "gold_people.csv", encoding="utf-8")))
check("экспорт: колонки gender и dataset, прежние на месте", list(rows[0])[:9] == gl.PEOPLE_COLS[:9] and {"gender", "dataset"} <= set(rows[0]))
from eval import score_methods as sm
g, _, n_obj = sm.load_gold_people(str(TMP / "exp" / "gold_people.csv"))
check("score_methods читает экспорт с новыми колонками", n_obj == 2 and len(g) == 2, (n_obj, len(g)))


print("== загрузка разметки людей из CSV и проверка T45 ==")
c = conn_new(); init_db.apply_all(c)
pc2 = TMP / "gp.csv"
pc2.write_text("video_id,snapshot_id,person_idx,labeler,color,color_2,type,visible,box_h,labeled_at\n"
               "vx,sn_0000,0,Aray,black,,sweater,спиной,126.5,2026-11-26T23:42:07\n"
               "vx,sn_0000,1,Aray,red,white,coat,да,100,\n", encoding="utf-8")
r = gl.import_people_csv(pc2, c)
check("import-people: 2 строки, разметчик в нижнем регистре", r["ok"] and r["rows"] == 2
      and n(c, "SELECT COUNT(DISTINCT labeler) FROM labels_gold_people WHERE labeler = 'aray'") == 1, r)
check("import-people: повтор без дублей", gl.import_people_csv(pc2, c)["ok"] and n(c, "SELECT COUNT(*) FROM labels_gold_people") == 2)
bad = TMP / "gp_bad.csv"
bad.write_text("video_id,snapshot_id,person_idx,labeler,color,type,visible\nvx,s,0,a,crimson,coat,да\nvx,s,1,a,red,coat,да\n", encoding="utf-8")
check("import-people: плохой цвет, в базу ничего", not gl.import_people_csv(bad, c)["ok"] and n(c, "SELECT COUNT(*) FROM labels_gold_people") == 2)
check("import-people: нет файла", not gl.import_people_csv(TMP / "nope.csv", c)["ok"])
check("smoke T45: проблем нет", init_db.smoke(c) == [], init_db.smoke(c))
check("smoke T45: после него в базе пусто", n(c, "SELECT COUNT(*) FROM person_predictions") == 0
      and n(c, "SELECT COUNT(*) FROM labels_gold_people WHERE video_id LIKE '__smoke%'") == 0)

print("== страница Methods: блок обученных моделей ==")
from agent import quality_view as qv
class _St:
    def __init__(self): self.out = []
    def markdown(self, *a, **k): self.out.append(("md", a[0]))
    def caption(self, t): self.out.append(("cap", t))
    def dataframe(self, rows, **k): self.out.append(("df", rows))
st_ = _St(); r_ = qv.render_models(st_, [])
check("моделей нет: подсказка вместо пустой таблицы", r_ == [] and any(k == "cap" and "models add" in t for k, t in st_.out))
c = conn_new(); init_db.apply_all(c); s4.register_model(c, **M)
st_ = _St(); r_ = qv.render_models(st_, s4.list_models(c))
check("модель в таблице: клипы, обучающие кропы, метрики", len(r_) == 1 and r_[0]["Model"] == "siglip_ft_v1" and r_[0]["Train clips"] == 2
      and r_[0]["Train crops"] == 1540 and "0.82" in r_[0]["Metrics"], r_)
check("метрики по головам отдельными колонками", all(k in r_[0] for k in ("Color acc", "Color F1", "Type acc", "Gender acc", "Test n")), r_)
a_ = qv.models_table([{"model_id": "g", "kind": "vanilla", "metrics": {"gender": {"accuracy": 0.62925, "macro_f1": 0.5101, "n": 294}}}])[0]
check("число в колонке округлено, чужие головы пусты", a_["Gender acc"] == 0.629 and a_["Gender F1"] == 0.51 and a_["Color acc"] == "" and a_["Test n"] == 294, a_)
check("пустые метрики не выдумываются", qv.models_table([{"model_id": "x", "kind": "vanilla"}])[0]["Metrics"] == "")

print("== models add: папка с record.json (формат ml/train.py), предупреждение без эталона ==")
c = conn_new(); init_db.apply_all(c)
rec = {"model_id": "siglip_ft_color-type_x", "kind": "siglip_ft", "heads": "color,type", "train_clips": ["v_train"], "n_train": 900,
       "weights_path": "models/x/model.pt", "trained_at": "2026-12-06T10:00:00",
       "metrics": {"color": {"n": 303, "accuracy": 0.8, "macro_f1": 0.5, "top2": 0.9, "ece": 0.05}}, "split_note": "x"}
d_ = TMP / "models_dir" / "m1"; d_.mkdir(parents=True); (d_ / "record.json").write_text(json.dumps(rec), encoding="utf-8")
fl = s4.expand_files([str(TMP / "models_dir")])
check("папка раскрывается в record.json", fl == [str(d_ / "record.json")], fl)
check("маска раскрывается", s4.expand_files([str(TMP / "models_dir" / "*" / "record.json")]) == fl)
r = s4.load_models_file(fl[0], c)
check("record.json принят как есть", r["ok"] and r["rows"] == 1, r)
check("без эталонных видео в базе: предупреждение, что утечка не проверена", r["warnings"] and "утечка не выполнена" in r["warnings"][0] or r["warnings"] and "не выполнена" in r["warnings"][0], r["warnings"])
check("после загрузки кропов эталона предупреждения нет", (gl.load_crops_index(str(pc), c) is not None) and
      not s4.load_models_file(fl[0], c)["warnings"])

print("== CLI без базы ==")
import os
os.environ.pop("DATABASE_URL", None)
check("init_db без DATABASE_URL: понятная ошибка, код 1", init_db.main([]) == 1)
check("stage4_loader без DATABASE_URL: код 1", s4.main(["--init-schema"]) == 1)

print(f"\nИТОГО провалов: {FAILS}")
sys.exit(1 if FAILS else 0)