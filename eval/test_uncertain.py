"""Тесты T61: агент отвечает «не уверен» вместо выдуманного, когда уверенность классификатора ниже порога,
и называет метод ответа. Только SQLite (Shim) и скриптовая модель; PostgreSQL и настоящая LLM здесь НЕ запускались.
Запуск из корня проекта: py -m eval.test_uncertain"""
import json, os, sqlite3, sys
from types import SimpleNamespace
from unittest import mock

from agent import archive_helpers as ah, runner, snapshot_tools as st_
from agent.demo_db import Shim
from database import init_db, snapshots_loader as sl, stage4_loader as s4

FAILS = 0
V = "tv"
M = "cls:siglip_ft"


def check(name, cond, extra=""):
    global FAILS
    if not cond:
        FAILS += 1
    print(("OK   " if cond else "FAIL ") + name + ((" | " + str(extra)) if not cond and extra != "" else ""))


def new_db(preds, with_snapshots=True, stage4=True):
    c = Shim(sqlite3.connect(":memory:", check_same_thread=False))
    sl.apply_schema(c)
    if stage4:
        s4.apply_stage4(c)
    cur = c.cursor()
    if with_snapshots:
        for i in range(4):
            cur.execute("INSERT INTO snapshots (video_id, snapshot_id, t, frame_path, people_count) VALUES (%s, %s, %s, %s, %s)",
                        [V, f"sn_{i}", i * 30.0, f"frames/sn_{i}.jpg", 1])
    c.commit(); cur.close()
    for sid, color, typ, cc, ct in preds:
        ok, msg = s4.save_prediction(c, V, sid, 0, M, color=color, type_=typ, conf_color=cc, conf_type=ct, confidence=cc)
        assert ok, msg
    return c


MIXED = [("sn_0", "red", "hoodie", 0.95, 0.90), ("sn_1", "blue", "jacket", 0.90, 0.90),
         ("sn_2", "red", "hoodie", 0.40, 0.90), ("sn_3", "green", "shirt", 0.30, 0.30)]
SURE = [("sn_0", "red", "hoodie", 0.95, 0.90), ("sn_1", "blue", "jacket", 0.90, 0.90)]
ONLY_LOW = [("sn_2", "red", "hoodie", 0.40, 0.90)]
Q = "Был ли человек в красной толстовке?"

print("== классификатор: уверенный ответ ==")
c = new_db(MIXED)
r = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
check("красная толстовка: найдена на срезе 0, уверенные", r["found"] and [m["t"] for m in r["matches"]] == [0.0] and r["sure"] is True, r)
check("метод в результате: классификатор", r["method"] == "classifier:cls:siglip_ft" and r["min_confidence"] == 0.5, r)
check("слабый кадр не в matches, а в maybe_matches", [m["t"] for m in r["maybe_matches"]] == [60.0] and r["low_confidence_people"] >= 1, r)
a = runner._clothing_answer(r, Q)
check("ответ «Да» с методом", a.startswith("Да. Найдено на срезах: 0 с") and "Метод: классификатор (cls:siglip_ft)" in a, a)

print("== классификатор: «не уверен» ==")
c = new_db(ONLY_LOW)
r = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
check("только слабая уверенность: не найдено, не уверен", not r["found"] and r["sure"] is False and r["maybe_matches"], r)
a = runner._clothing_answer(r, Q)
check("ответ «Не уверен» со срезом и методом", a.startswith("Не уверен") and "60 с" in a and "Проверьте кадры" in a and "cls:siglip_ft" in a and not a.startswith(("Да", "Нет")), a)
a_en = runner._clothing_answer(r, "Was there a person in a red hoodie?")
check("английский вопрос: Not sure", a_en.startswith("Not sure") and "Method: classifier" in a_en, a_en)
check("модель сказала «Нет»: заменяется на «Не уверен»",
      runner.fix_clothing_answer("Нет, не было.", [SimpleNamespace(name="search_by_clothing", result=r)], Q).startswith("Не уверен"))
check("модель сказала «Да»: тоже заменяется",
      runner.fix_clothing_answer("Да, был.", [SimpleNamespace(name="search_by_clothing", result=r)], Q).startswith("Не уверен"))

print("== классификатор: уверенное «нет» ==")
c = new_db(SURE)
r = st_.search_by_clothing(color="yellow", clothing_type="dress", conn=c)
check("уверенное «нет»: sure=True", not r["found"] and r["sure"] is True and not r["maybe_matches"], r)
a = runner._clothing_answer(r, "Был ли человек в жёлтом платье?")
check("ответ «Нет, не нашёл» с методом, без «не уверен»", a.startswith("Нет, не нашёл.") and "Метод: классификатор" in a, a)

print("== воспроизводимость 5 из 5 ==")
c = new_db(MIXED)
outs = set()
for _ in range(5):
    rr = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
    outs.add((json.dumps(rr, sort_keys=True), runner._clothing_answer(rr, Q)))
check("пять вызовов дают один и тот же результат и ответ", len(outs) == 1, len(outs))
c = new_db(ONLY_LOW)
outs = {runner._clothing_answer(st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c), Q) for _ in range(5)}
check("и «не уверен» одинаково 5 из 5", len(outs) == 1, outs)

print("== порог и источник ==")
c = new_db(MIXED)
with mock.patch.dict(os.environ, {"CLS_MIN_CONF": "0.3"}):
    r = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
    check("порог 0.3: слабый кадр (0.4) становится уверенным", [m["t"] for m in r["matches"]] == [0.0, 60.0] and r["min_confidence"] == 0.3, r)
with mock.patch.dict(os.environ, {"CLS_MIN_CONF": "не число"}):
    check("плохой порог: берётся 0.5", st_.search_by_clothing(color="red", conn=c)["min_confidence"] == 0.5)
with mock.patch.dict(os.environ, {"CLS_METHOD": "cls:vanilla"}):
    check("другой метод без ответов в базе: auto возвращается к VLM", st_.search_by_clothing(color="red", conn=c)["method"] == "vlm")
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "vlm"}):
    r = st_.search_by_clothing(color="red", conn=c)
    check("CLOTHING_SOURCE=vlm: классификатор не используется", r["method"] == "vlm" and "maybe_matches" not in r, r)
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "мусор"}):
    check("мусор в CLOTHING_SOURCE = auto", st_.search_by_clothing(color="red", conn=c)["method"].startswith("classifier:"))
c0 = new_db([], stage4=False)
r = st_.search_by_clothing(color="red", conn=c0)
check("нет таблицы person_predictions: работает как раньше (VLM), без ошибки", r["ok"] and r["method"] == "vlm", r)
c1 = new_db(MIXED)
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "classifier"}):
    check("CLOTHING_SOURCE=classifier", st_.search_by_clothing(color="red", conn=c1)["method"].startswith("classifier:"))

print("== срезов нет в snapshots, окна по времени ==")
c = new_db(MIXED, with_snapshots=False)
r = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
a = runner._clothing_answer(r, Q)
check("без времени срез назван по номеру, без падения", r["ok"] and r["found"] and "sn_0" in a, a)
check("окно по времени без среза в snapshots ничего не находит", not st_.search_by_clothing(color="red", t_from=0, conn=c)["found"])
c = new_db(MIXED)
check("окно t_from=45: уверенных нет", not st_.search_by_clothing(color="red", clothing_type="hoodie", t_from=45, conn=c)["found"])

print("== VLM как раньше ==")
c = new_db([], stage4=True)
cur = c.cursor()
cur.execute("INSERT INTO snapshot_people (video_id, snapshot_id, person_idx, clothing_color, clothing_type) VALUES (%s, %s, 0, 'red', 'hoodie')", [V, "sn_1"])
c.commit(); cur.close()
r = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
a = runner._clothing_answer(r, Q)
check("VLM-ответ: метод vlm, текст как раньше (без «Метод:»)", r["method"] == "vlm" and r["found"] and "sure" not in r and a == "Да. Найдено на срезах: 30 с.", (r, a))

print("== кадры и цикл агента ==")
c = new_db(MIXED)
r = st_.search_by_clothing(color="red", clothing_type="hoodie", conn=c)
sn = ah.collect_snapshots([{"ok": True, **r}])
check("кадры «не уверен» попадают в показ, помечены", any(x.get("uncertain") and x["snapshot_id"] == "sn_2" for x in sn) and any(not x.get("uncertain") for x in sn), sn)


class Scripted:
    def __init__(self, *msgs): self.msgs = list(msgs)
    def chat(self, messages, tools=None): return self.msgs.pop(0)


def call(name, args):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}]}


c = new_db(ONLY_LOW)
res = runner.run_agent(Q, Scripted(call("search_by_clothing", '{"color": "red", "clothing_type": "hoodie"}'),
                                   {"role": "assistant", "content": "Нет, не было."}), c)
check("цикл агента: итоговый ответ «Не уверен» с методом", res.answer.startswith("Не уверен") and "cls:siglip_ft" in res.answer, res.answer)
check("в системном промпте срезов есть правило sure=false", "sure=false" in runner.SNAPSHOT_PROMPT)

print("== видео без срезов не подменяется другим (КБТУ при срезах только MEVA) ==")
K = "kb1"
c = new_db(MIXED)                      # срезы и предсказания только у V
ok, msg = s4.save_prediction(c, K, "sn_0", 0, M, color="red", type_="hoodie", conf_color=0.95, conf_type=0.9, confidence=0.95)
assert ok, msg
r = st_.search_by_clothing(color="red", clothing_type="hoodie", video_id=K, conn=c)
check("видео с предсказаниями, но без срезов: ищем в нём, не в единственном видео со срезами",
      r["ok"] and r["found"] and all(m["video_id"] == K for m in r["matches"]) and "only video" not in r.get("video_id_note", ""), r)
check("у такого видео нет кадра и времени", r["matches"] and r["matches"][0]["frame_path"] is None and r["matches"][0]["t"] is None, r)
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "vlm"}):
    r = st_.search_by_clothing(color="red", video_id=K, conn=c)
    check("VLM-источник и нет срезов: не «нет», а «данных недостаточно»", r["ok"] and not r["found"] and r["sure"] is False, r)
    a = runner._clothing_answer(r, Q)
    check("ответ: «Недостаточно данных»", a.startswith("Недостаточно данных"), a)
r = st_.search_by_clothing(color="red", video_id="выдумка", conn=c)
check("выдуманный video_id при одном видео: подмена остаётся, с пометкой", r["ok"] and "only video" in r["video_id_note"], r)
a = runner._clothing_answer(r, "Был ли человек в красном на видео выдумка?")
check("видео названо в вопросе и подменено: об этом сказано в ответе",
      a.startswith("Спрошенного видео нет в архиве срезов, ответ по видео tv."), a)
check("видео выдумала модель (в вопросе его нет): ответ без пометки", not runner._clothing_answer(r, Q).startswith("Спрошенного"))

print("== режимы Quick / Deep (T87) ==")
from agent import config, ui_theme  # noqa: E402
D = "vlm:qwen3.5-9b-e"
c = new_db(ONLY_LOW)
ok, msg = s4.save_prediction(c, V, "sn_2", 0, D, color="red", type_="hoodie", prompt_variant="E")
assert ok, msg
ARGS = dict(color="red", clothing_type="hoodie", conn=c)
with config.use_answer_mode("quick"):
    r = st_.search_by_clothing(**ARGS)
check("Quick: классификатор, «не уверен»", r["method"] == "classifier:" + M and r["sure"] is False, r)
with config.use_answer_mode("deep"):
    r = st_.search_by_clothing(**ARGS)
a = runner._clothing_answer(r, Q)
check("Deep: ответы Qwen из person_predictions, уверенное «да», метод назван",
      r["method"] == D and [m["t"] for m in r["matches"]] == [60.0] and a.startswith("Да") and "VLM (qwen3.5-9b-e)" in a, (r, a))
check("Deep: источник человека vlm, не classifier", r["matches"][0]["people"][0]["source"] == "vlm")
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "vlm"}), config.use_answer_mode("quick"):
    check("режим из интерфейса главнее CLOTHING_SOURCE", st_.search_by_clothing(**ARGS)["method"] == "classifier:" + M)
check("после вопроса режим сброшен", config.answer_mode() is None and "answer_mode" not in st_.search_by_clothing(**ARGS))
c = new_db(MIXED)
for md_, name in (("quick", "Quick"), ("deep", "Deep")):
    with mock.patch.dict(os.environ, {"CLS_METHOD": "cls:none"}), config.use_answer_mode(md_):
        r = st_.search_by_clothing(color="red", conn=c)
    a = runner._clothing_answer(r, Q)
    check(f"{name}: ответов метода нет, берём описания из базы и говорим об этом", r["method"] == "vlm" and f"режима {name} нет" in a, (r, a))
with config.use_answer_mode("deep"):
    check("нет таблицы person_predictions: Deep не падает", st_.search_by_clothing(color="red", conn=new_db([], stage4=False))["ok"])
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "vlm"}):
    check("CLOTHING_SOURCE=vlm: переключатель начинает с Deep", config.default_answer_mode() == "deep")
with mock.patch.dict(os.environ, {"CLOTHING_SOURCE": "auto"}):
    check("auto: переключатель начинает с Quick", config.default_answer_mode() == "quick")
fake = SimpleNamespace(session_state={"_answer_mode": "deep"})
fake.segmented_control = lambda label, opts, key, **kw: fake.session_state[key]
check("выбор сохраняется при переходе между страницами", ui_theme.render_mode(fake) == "deep")
fake.session_state["answer_mode"] = None      # нажали на уже выбранную половину: Streamlit снимает выбор
check("повторный клик не сбрасывает режим", ui_theme.render_mode(fake) == "deep" and fake.session_state["answer_mode"] == "deep")

print("== видео, выбранное в чате ==")
c = new_db(MIXED)


class Asks:
    """Модель называет выдуманное видео или не называет никакого."""
    def __init__(self, args): self.args = args
    def chat(self, messages, tools=None):
        import json
        return {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": "search_by_clothing", "arguments": json.dumps(dict(self.args, color="red"))}}]}


for args in ({}, {"video_id": "video_001"}):
    r = runner.run_agent("Был ли кто-то в красном?", Asks(args), conn=c, video_id=V)
    check(f"функция ограничена выбранным видео, модель передала {args}", r.steps and r.steps[0].arguments.get("video_id") == V, r)
r = runner.run_agent("Был ли кто-то в красном?", Asks({}), conn=c)
check("видео не выбрано: аргументы как раньше", r.steps and "video_id" not in r.steps[0].arguments, r)
from agent.demo_db import make_demo_db  # noqa: E402
V, c = "test_video_01", make_demo_db()
check("видео из вопроса главнее выбранного", runner.pinned_video(f"Кто был на {V}?", "другое", c) == V
      and runner.pinned_video("Кто был?", "другое", c) == "другое" and runner.pinned_video(f"Кто был на {V}?", None, c) is None)

print(f"\nИТОГО провалов: {FAILS}")
sys.exit(1 if FAILS else 0)
