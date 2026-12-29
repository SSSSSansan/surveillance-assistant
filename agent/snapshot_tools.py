"""Этап 2: функции агента по архиву срезов (snapshots / snapshot_people).

  search_by_clothing(color, clothing_type, video_id, t_from, t_to)  -> был ли человек в такой одежде, когда
  count_people_at(t, video_id)                                      -> сколько людей на ближайшем к t срезе
  get_snapshot_summary(video_id)                                    -> весь архив видео + максимум/среднее людей

Важно для ответов:
  * Срезы не связаны трекингом: person_idx это НЕ track_id. По срезам нельзя узнать одежду
    «человека 7» из событий; можно ответить только «был ли кто-то в красной кофте» и «когда».
  * Человек с цветом/типом 'unknown' никогда не совпадает с запросом. Чтобы отрицательный ответ
    был честным, в результате считаются uncertain_people и snapshots_not_described.
  * Срезы не подчиняются правилу needs_vlm/confirmed из событий: это отдельный слой.
Проверялось только на SQLite. Значения цветов и типов (русский -> английский, группы синонимов)
собраны в таблицах ниже и ещё не согласованы с Пандой: словарь VLM должен быть фиксированным.
"""
import functools
import re

from agent import config, tools

MAX_MATCHES = 50


class _InputError(ValueError):
    pass


# ---------- нормализация цвета и типа одежды ----------

_RU_COLORS = [("красн", "red"), ("бордов", "red"), ("зелен", "green"), ("зелён", "green"),
              ("салатов", "green"), ("оливк", "green"), ("голуб", "blue"), ("син", "blue"),
              ("бирюз", "blue"), ("желт", "yellow"), ("жёлт", "yellow"), ("золот", "yellow"),
              ("оранж", "orange"), ("черн", "black"), ("чёрн", "black"), ("бел", "white"),
              ("сер", "gray"), ("серебр", "gray"), ("коричнев", "brown"), ("розов", "pink"),
              ("фиолет", "purple"), ("лилов", "purple"), ("беж", "beige"), ("хаки", "beige"),
              ("разноцвет", "multicolor")]
# Те же замены, что в vlm/describe_snapshot.py (COLOR_MAP): запрос и цвет человека приводятся к одному словарю.
_COLOR_ALIASES = {
    "grey": "gray", "violet": "purple", "navy": "blue", "dark blue": "blue", "light blue": "blue",
    "sky blue": "blue", "teal": "blue", "turquoise": "blue", "burgundy": "red", "maroon": "red",
    "dark red": "red", "wine": "red", "crimson": "red", "khaki": "beige", "tan": "beige", "sand": "beige",
    "cream": "beige", "camel": "beige", "olive": "green", "olive green": "green", "army green": "green",
    "dark green": "green", "light green": "green", "silver": "gray", "dark gray": "gray",
    "light gray": "gray", "charcoal": "gray", "golden": "yellow", "lavender": "purple",
}
# Слова, которыми модель обозначает «не важно»: это отсутствие аргумента, а не значение.
_GENERIC = {"any", "all", "unknown", "none", "null", "clothes", "clothing", "outfit", "anything",
            "любой", "любая", "любое", "любые", "все", "всё", "вся", "одежда", "одежду", "одежды"}

# каноническое название -> синонимы. Запрос и тип человека сравниваются по каноническому названию.
TYPE_GROUPS = {
    "sweater": ["sweater", "jumper", "cardigan", "sweatshirt", "pullover"],
    "hoodie": ["hoodie", "hooded sweatshirt"],
    "t-shirt": ["t-shirt", "tshirt", "t shirt", "tee", "tee shirt", "tank top"],
    "shirt": ["shirt", "blouse", "button-up", "polo"],
    "jacket": ["jacket", "windbreaker", "parka", "bomber", "puffer", "down jacket", "blazer"],
    "coat": ["coat", "overcoat", "trench coat", "raincoat"],
    "dress": ["dress"],
    "vest": ["vest"],
    "uniform": ["uniform"],
}
# «кофта» неоднозначна: так говорят и про свитер, и про худи/толстовку. Только это слово ищет обе категории;
# остальные русские слова строгие, как словарь VLM (hoodie и sweater не смешиваются).
_RU_TYPES = [("кофт", "sweater"), ("свитер", "sweater"), ("свитшот", "sweater"), ("толстовк", "hoodie"),
             ("худи", "hoodie"), ("джемпер", "sweater"), ("кардиган", "sweater"), ("футболк", "t-shirt"), ("майк", "t-shirt"),
             ("рубашк", "shirt"), ("блуз", "shirt"), ("куртк", "jacket"), ("ветровк", "jacket"),
             ("пуховик", "jacket"), ("пальт", "coat"), ("плащ", "coat"), ("плать", "dress"),
             ("жилет", "vest"), ("форм", "uniform")]
_CANON = {syn: name for name, syns in TYPE_GROUPS.items() for syn in syns}
_CYR = re.compile(r"[а-яё]", re.I)


def is_generic(value):
    """'any', 'all', 'одежда' и т. п. значат «без фильтра»."""
    return " ".join(value.lower().split()) in _GENERIC


def normalize_color(value):
    v = " ".join(value.lower().replace("-", " ").split())
    if _CYR.search(v):
        for prefix in ("темно ", "тёмно ", "светло "):
            if v.startswith(prefix):
                v = v[len(prefix):]
        for stem, en in _RU_COLORS:
            if v.startswith(stem):
                return en
        return v
    if v in _COLOR_ALIASES:
        return _COLOR_ALIASES[v]
    return " ".join(_COLOR_ALIASES.get(w, w) for w in v.split())


def canonical_type(value):
    v = " ".join(value.lower().replace("_", " ").split())
    if _CYR.search(v):
        for stem, en in _RU_TYPES:
            if v.startswith(stem):
                return en
        return v
    return _CANON.get(v, _CANON.get(v.replace(" ", "-"), v))


_AMBIGUOUS_RU = {"кофт": ("sweater", "hoodie")}


def type_set(value):
    """Запрос типа -> множество категорий VLM. Обычно одна; «кофта» даёт sweater и hoodie."""
    v = " ".join(value.lower().replace("_", " ").split())
    if _CYR.search(v):
        for stem, cats in _AMBIGUOUS_RU.items():
            if v.startswith(stem):
                return set(cats)
    return {canonical_type(value)}


_BASE_COLORS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray",
                "beige", "multicolor"}
_WORD = re.compile(r"[a-zа-яё][a-zа-яё-]*", re.I)
_GENERIC_WORDS = re.compile(r"одежд|clothes|clothing|outfit", re.I)


def has_generic_word(question):
    """В вопросе сказано просто «одежда»: тип одежды не задан."""
    return bool(_GENERIC_WORDS.search(question or ""))


def find_clothing_terms(question):
    """Цвета и типы одежды, названные в вопросе: (список цветов en, список слов-типов).

    Русские слова ищутся по основе (красную -> red, кофте -> «кофте»), английские по словарю VLM.
    Нужно, чтобы проверить, что слабая модель не потеряла и не исказила цвет или тип при вызове функции."""
    colors, types = [], []
    for w in _WORD.findall((question or "").lower()):
        if _CYR.search(w):
            for stem, en in _RU_COLORS:
                if w.startswith(stem) and len(w) <= len(stem) + 6:
                    colors.append(en)
                    break
            else:
                for stem, _ in _RU_TYPES:
                    if w.startswith(stem) and len(w) <= len(stem) + 6:
                        types.append(w)
                        break
        else:
            c = normalize_color(w)
            if c in _BASE_COLORS:
                colors.append(c)
            elif w in _CANON or w.replace("-", " ") in _CANON:
                types.append(w)
    uniq_colors = list(dict.fromkeys(colors))
    uniq_types, seen = [], []
    for t in types:
        ts = type_set(t)
        if ts not in seen:
            seen.append(ts)
            uniq_types.append(t)
    return uniq_colors, uniq_types


def color_matches(wanted, person_color):
    """'blue' совпадает с 'dark blue' (слова запроса входят в цвет человека); 'unknown' не совпадает."""
    have = normalize_color(person_color or "unknown")
    if have == "unknown":
        return False
    return set(wanted.split()) <= set(have.split())


def type_matches(wanted, person_type):
    """wanted: категория (строка) или множество категорий."""
    have = canonical_type(person_type or "unknown")
    wanted = {wanted} if isinstance(wanted, str) else set(wanted)
    return have != "unknown" and have in wanted


# ---------- проверка аргументов (пустая строка = аргумента нет: слабые модели так делают) ----------

def _opt_str(name, v):
    if v is None:
        return None
    if not isinstance(v, str):
        raise _InputError(f"{name}: нужна строка, получено {v!r}")
    return v.strip() or None


def _opt_num(name, v, minimum=None):
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        raise _InputError(f"{name}: нужно число, получено {v!r}")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise _InputError(f"{name}: нужно число, получено {v!r}") from None
    if x != x or x in (float("inf"), float("-inf")):
        raise _InputError(f"{name}: нужно конечное число, получено {v!r}")
    if minimum is not None and x < minimum:
        raise _InputError(f"{name}: должно быть >= {minimum}, получено {v!r}")
    return x


def _safe(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except _InputError as e:
            return {"ok": False, "error": str(e)}
    return wrapper


# ---------- работа с базой ----------

def _rows(conn, sql, params=()):
    own = conn is None
    conn = conn if conn is not None else tools._connect()
    try:
        cur = conn.cursor()
        cur.execute(sql, list(params))
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        if own:
            conn.close()


def _where(video_id, t_from, t_to):
    parts, params = [], []
    if video_id:
        parts.append("s.video_id = %s")
        params.append(video_id)
    if t_from is not None:
        parts.append("s.t >= %s")
        params.append(t_from)
    if t_to is not None:
        parts.append("s.t <= %s")
        params.append(t_to)
    return (" WHERE " + " AND ".join(parts)) if parts else "", params


def _load(conn, video_id=None, t_from=None, t_to=None):
    """Срезы с людьми: список словарей в порядке (video_id, t)."""
    where, params = _where(video_id, t_from, t_to)
    rows = _rows(conn,
                 "SELECT s.video_id, s.snapshot_id, s.t, s.frame_path, s.people_count, p.person_idx, "
                 "p.clothing_color, p.clothing_type, p.description "
                 "FROM snapshots s LEFT JOIN snapshot_people p "
                 "ON p.video_id = s.video_id AND p.snapshot_id = s.snapshot_id" + where +
                 " ORDER BY s.video_id, s.t, s.snapshot_id, p.person_idx", params)
    out, index = [], {}
    for vid, sid, t, fp, cnt, idx, color, typ, desc in rows:
        key = (vid, sid)
        if key not in index:
            index[key] = {"video_id": vid, "snapshot_id": sid, "t": t, "frame_path": fp,
                          "people_count": cnt, "people": []}
            out.append(index[key])
        if idx is not None:
            index[key]["people"].append({"person_idx": idx, "clothing_color": color,
                                         "clothing_type": typ, "description": desc})
    return out


def _try_rows(conn, sql, params=()):
    """Как _rows, но None, если запрос не удался (например, нет таблицы person_predictions): тогда работаем как раньше."""
    try:
        return _rows(conn, sql, params)
    except Exception:  # noqa: BLE001
        if conn is not None and hasattr(conn, "rollback"):
            try:
                conn.rollback()
            except Exception:  # noqa: BLE001
                pass
        return None


def _use_classifier(conn, video_id, method):
    """True, если ответ берём у классификатора: CLOTHING_SOURCE=classifier или auto и для видео есть его ответы."""
    mode = config.clothing_source()
    if mode == "vlm":
        return False
    if mode == "classifier":
        return True
    sql, params = "SELECT COUNT(*) FROM person_predictions WHERE method = %s AND mode = 'crop'", [method]
    if video_id:
        sql, params = sql + " AND video_id = %s", params + [video_id]
    rows = _try_rows(conn, sql, params)
    return bool(rows and rows[0][0])


def _clothing_plan(conn, video_id):
    """(метод из person_predictions или None = описания срезов в базе, пометка о замене).

    Режим из интерфейса (quick/deep) главнее CLOTHING_SOURCE. Если ответов выбранного метода для видео нет,
    берём описания срезов и говорим об этом: молчаливое «нет» по пустой выборке было бы неправдой."""
    mode = config.answer_mode()
    if mode is None:
        method = config.classifier_method()
        return (method if _use_classifier(conn, video_id, method) else None), None
    method = config.deep_method() if mode == config.DEEP else config.classifier_method()
    sql, params = "SELECT COUNT(*) FROM person_predictions WHERE method = %s AND mode = 'crop'", [method]
    if video_id:
        sql, params = sql + " AND video_id = %s", params + [video_id]
    rows = _try_rows(conn, sql, params)
    if rows and rows[0][0]:
        return method, None
    return None, f"no {method} predictions for this video; used the stored VLM snapshot descriptions"


def _load_classifier(conn, method, video_id=None, t_from=None, t_to=None):
    """Срезы и люди по ответам классификатора (person_predictions) с уверенностью по полям. Время и кадр берутся
    из snapshots, если такой срез там есть; иначе t = None (тогда фильтр по времени такой срез не пропускает)."""
    parts, params = ["p.method = %s", "p.mode = 'crop'"], [method]
    if video_id:
        parts.append("p.video_id = %s")
        params.append(video_id)
    if t_from is not None:
        parts.append("s.t >= %s")
        params.append(t_from)
    if t_to is not None:
        parts.append("s.t <= %s")
        params.append(t_to)
    rows = _rows(conn,
                 "SELECT p.video_id, p.snapshot_id, s.t, s.frame_path, s.people_count, p.person_idx, p.color, p.type, "
                 "p.conf_color, p.conf_type FROM person_predictions p LEFT JOIN snapshots s "
                 "ON s.video_id = p.video_id AND s.snapshot_id = p.snapshot_id WHERE " + " AND ".join(parts) +
                 " ORDER BY p.video_id, s.t, p.snapshot_id, p.person_idx", params)
    out, index, seen = [], {}, set()
    for vid, sid, t, fp, cnt, idx, color, typ, cc, ct in rows:
        if (vid, sid, idx) in seen:      # несколько вариантов промпта: берём первый ответ
            continue
        seen.add((vid, sid, idx))
        if (vid, sid) not in index:
            index[(vid, sid)] = {"video_id": vid, "snapshot_id": sid, "t": t, "frame_path": fp,
                                 "people_count": cnt, "people": []}
            out.append(index[(vid, sid)])
        index[(vid, sid)]["people"].append({"person_idx": idx, "clothing_color": color, "clothing_type": typ,
                                            "description": None, "conf_color": cc, "conf_type": ct,
                                            "source": "vlm" if method.startswith("vlm:") else "classifier"})
    for s in out:
        if s["people_count"] is None:
            s["people_count"] = len(s["people"])
    return out


def _videos(conn):
    return [r[0] for r in _rows(conn, "SELECT DISTINCT video_id FROM snapshots ORDER BY video_id")]


NO_SNAPSHOTS_NOTE = "has no snapshots (no frames, no times)"


def _known_without_snapshots(conn, video_id):
    """Видео есть в базе (ответы классификатора или CV-события), но срезов у него нет. Такое видео не подменяем
    другим: иначе вопрос про один датасет получает ответ и кадры из другого."""
    for table in ("person_predictions", "videos"):
        rows = _try_rows(conn, f"SELECT 1 FROM {table} WHERE video_id = %s LIMIT 1", [video_id])
        if rows:
            return True
    return False


def _unknown_video(video_id, vids):
    avail = ", ".join(vids) if vids else "(archive is empty)"
    return (f"unknown video_id '{video_id}'; available video ids: {avail}. "
            "If the user did not name a video, call again without video_id.")


def _resolve_video(conn, video_id):
    """Возвращает (video_id, ошибка, пометка).

    Выдуманный моделью video_id (в вопросе видео не названо) при единственном видео в архиве заменяется этим видео,
    и в ответе остаётся пометка об этом. При нескольких видео неизвестный video_id остаётся честной ошибкой.
    Без video_id допустимо только одно видео с срезами."""
    vids = _videos(conn)
    if video_id:
        if video_id in vids:
            return video_id, None, None
        if _known_without_snapshots(conn, video_id):
            return video_id, None, f"video_id '{video_id}' {NO_SNAPSHOTS_NOTE}"
        if len(vids) == 1:
            return vids[0], None, (f"video_id '{video_id}' not found; used the only video in the archive: {vids[0]}")
        default = config.default_video_id()
        if default in vids:
            return default, None, f"video_id '{video_id}' not found; used the default video from config: {default}"
        return None, _unknown_video(video_id, vids), None
    if len(vids) == 1:
        return vids[0], None, None
    if not vids:
        return None, None, None
    default = config.default_video_id()
    if default in vids:
        return default, None, f"no video_id given; used the default video from config: {default}"
    return None, f"в архиве несколько видео ({', '.join(vids)}); укажите video_id", None


def _pick_video(conn, video_id):
    vid, err, _ = _resolve_video(conn, video_id)
    return vid, err


# ---------- функции агента ----------

@_safe
def search_by_clothing(color=None, clothing_type=None, video_id=None, t_from=None, t_to=None, conn=None):
    """Есть ли на срезах человек с такой одеждой, и на каких. Нужен color или clothing_type."""
    color, clothing_type, video_id = (_opt_str("color", color), _opt_str("clothing_type", clothing_type),
                                      _opt_str("video_id", video_id))
    t_from, t_to = _opt_num("t_from", t_from, 0), _opt_num("t_to", t_to, 0)
    if color is not None and is_generic(color):
        color = None
    if clothing_type is not None and is_generic(clothing_type):
        clothing_type = None
    if color is None and clothing_type is None:
        raise _InputError("нужен хотя бы один из аргументов: color или clothing_type")
    if t_from is not None and t_to is not None and t_from > t_to:
        raise _InputError("t_from не может быть больше t_to")
    want_color = normalize_color(color) if color else None
    want_types = type_set(clothing_type) if clothing_type else None
    want_type = "/".join(sorted(want_types)) if want_types else None

    vnote = None
    if video_id:
        video_id, err, vnote = _resolve_video(conn, video_id)
        if err:
            return {"ok": False, "error": err}
    cls_method, mode_note = _clothing_plan(conn, video_id)
    from_cls = cls_method is not None
    min_conf = config.classifier_min_conf()
    snaps = _load_classifier(conn, cls_method, video_id, t_from, t_to) if from_cls else _load(conn, video_id, t_from, t_to)
    matches, maybe, uncertain, undescribed, people_matched, low_conf = [], [], 0, 0, 0, 0
    for s in snaps:
        if s["people_count"] > 0 and not s["people"]:
            undescribed += 1
            continue
        hit, maybe_here = [], []
        for p in s["people"]:
            color_unknown = want_color and normalize_color(p["clothing_color"] or "unknown") == "unknown"
            type_unknown = want_type and canonical_type(p["clothing_type"] or "unknown") == "unknown"
            ok_c = (not want_color) or color_matches(want_color, p["clothing_color"])
            ok_t = (not want_types) or type_matches(want_types, p["clothing_type"])
            if from_cls:
                # слабая уверенность по спрошенному полю: этому ответу не верим ни «да», ни «нет»
                low_c = bool(want_color) and p.get("conf_color") is not None and p["conf_color"] < min_conf
                low_t = bool(want_types) and p.get("conf_type") is not None and p["conf_type"] < min_conf
                if ok_c and ok_t and not (low_c or low_t):
                    hit.append(p)
                elif (ok_c or low_c) and (ok_t or low_t) and (low_c or low_t):
                    low_conf += 1
                    uncertain += 1
                    if ok_c and ok_t:
                        maybe_here.append(p)
                elif color_unknown or type_unknown:
                    uncertain += 1
                continue
            if ok_c and ok_t:
                hit.append(p)
            elif color_unknown or type_unknown:
                uncertain += 1
        if hit:
            people_matched += len(hit)
            matches.append({"video_id": s["video_id"], "snapshot_id": s["snapshot_id"], "t": s["t"],
                            "frame_path": s["frame_path"], "people_count": s["people_count"], "people": hit})
        if maybe_here:
            maybe.append({"video_id": s["video_id"], "snapshot_id": s["snapshot_id"], "t": s["t"],
                          "frame_path": s["frame_path"], "people_count": s["people_count"], "people": maybe_here})
    res = {"ok": True, "found": bool(matches), "count": len(matches), "people_matched": people_matched,
           "matches": matches[:MAX_MATCHES], "snapshots_checked": len(snaps),
           "uncertain_people": uncertain, "snapshots_not_described": undescribed,
           "query": {"color": want_color, "clothing_type": want_type}}
    if from_cls:
        res.update({"method": cls_method if cls_method.startswith("vlm:") else "classifier:" + cls_method, "min_confidence": min_conf, "low_confidence_people": low_conf,
                    "maybe_matches": maybe[:MAX_MATCHES],
                    "sure": bool(matches) or not (uncertain or undescribed)})
    else:
        res["method"] = "vlm"
    if config.answer_mode():
        res["answer_mode"] = config.answer_mode()
        if mode_note:
            res["answer_mode_note"] = mode_note
    if vnote:
        res["video_id_note"] = vnote
    if not snaps and vnote and NO_SNAPSHOTS_NOTE in vnote:
        res["sure"] = False
        res["note"] = ("no clothing data for this video with the current source: the answer is 'not enough data', "
                       "not 'No'")
    elif not snaps:
        res["note"] = "no snapshots in the archive for this filter: the answer is 'not found'"
    elif not matches and (uncertain or undescribed):
        res["note"] = (f"not found among described people; {uncertain} people had unknown clothing and "
                       f"{undescribed} snapshots were not described yet, so 'No' is not certain")
    return res


@_safe
def count_people_at(t=None, video_id=None, conn=None):
    """Сколько людей на срезе, ближайшем к моменту t (секунды). Возвращает и время самого среза."""
    t = _opt_num("t", t, 0)
    if t is None:
        raise _InputError("t: нужно число секунд от начала видео")
    vid, err, vnote = _resolve_video(conn, _opt_str("video_id", video_id))
    if err:
        return {"ok": False, "error": err}
    snaps = _load(conn, vid) if vid else []
    if not snaps:
        return {"ok": True, "found": False, "requested_t": t, "video_id": vid,
                "note": "no snapshots for this video: the answer is 'not found'"}
    best = min(snaps, key=lambda s: (abs(s["t"] - t), s["t"]))   # при равенстве берём более ранний
    res = {"ok": True, "found": True, "video_id": best["video_id"], "requested_t": t,
           "snapshot_id": best["snapshot_id"], "t": best["t"], "distance_sec": round(abs(best["t"] - t), 3),
           "people_count": best["people_count"], "frame_path": best["frame_path"],
           "people": best["people"]}
    if vnote:
        res["video_id_note"] = vnote
    return res


@_safe
def get_snapshot_summary(video_id=None, conn=None):
    """Весь архив срезов видео: людей на каждом срезе, максимум (и когда), среднее."""
    vid, err, vnote = _resolve_video(conn, _opt_str("video_id", video_id))
    if err:
        return {"ok": False, "error": err}
    snaps = _load(conn, vid) if vid else []
    if not snaps:
        return {"ok": True, "video_id": vid, "snapshots_count": 0, "snapshots": [],
                "note": "no snapshots for this video"}
    counts = [s["people_count"] for s in snaps]
    top = max(counts)
    items = [{"snapshot_id": s["snapshot_id"], "t": s["t"], "people_count": s["people_count"],
              "frame_path": s["frame_path"], "described": bool(s["people"]) or s["people_count"] == 0,
              "people": s["people"]} for s in snaps]
    res = {"ok": True, "video_id": snaps[0]["video_id"], "snapshots_count": len(snaps),
           "max_people": top, "max_people_t": [s["t"] for s in snaps if s["people_count"] == top],
           "avg_people": round(sum(counts) / len(counts), 2), "snapshots": items}
    if vnote:
        res["video_id_note"] = vnote
    return res


def list_snapshot_videos(conn=None):
    """Видео, у которых есть срезы (для выбора на странице архива). Не функция агента."""
    return _videos(conn)