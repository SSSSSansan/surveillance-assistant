"""T82: проверка get_track_timeline, get_event_details и search_descriptions на настоящей базе.

Каждый ответ функции сверяется с отдельным простым SQL-запросом. База только читается: соединение открыто
в режиме read only, пароль и адрес базы не печатаются.

    $env:DATABASE_URL = "postgresql://..."      # как для интерфейса
    py -m eval.check_tools_pg                   # всё, кроме поиска по смыслу
    py -m eval.check_tools_pg --semantic        # ещё и поиск по смыслу (грузит модель BGE-M3, долго)

Код возврата: 0, если провалов нет; 1, если есть. Пропущенные проверки печатаются как ПРОПУСК и не считаются пройденными.
"""
import argparse
import re
import sys

from agent import tools

VISIBLE = "(e.needs_vlm = FALSE OR r.vlm_status = 'confirmed')"
JOIN = ("FROM events e LEFT JOIN vlm_results r ON r.video_id = e.video_id AND r.event_id = e.event_id "
        "AND r.prompt_variant = %s ")


def _sql(conn, sql, params=()):
    cur = conn.cursor()
    try:
        cur.execute(sql, list(params))
        return cur.fetchall()
    finally:
        cur.close()


def check_video(conn, video_id, add):
    """Проверки на одном видео. add(имя, ok|None, подробности); None означает «пропущено»."""
    variant = tools._resolve_vlm_variant(video_id, None, conn=conn)

    # get_track_timeline: человек с наибольшим числом видимых событий
    rows = _sql(conn, "SELECT e.track_id, COUNT(*) " + JOIN + "WHERE e.video_id = %s AND e.track_id IS NOT NULL AND "
                + VISIBLE + " GROUP BY e.track_id ORDER BY COUNT(*) DESC, e.track_id LIMIT 1", [variant, video_id])
    if rows:
        track, n = rows[0]
        want = {r[0] for r in _sql(conn, "SELECT e.event_id " + JOIN + "WHERE e.video_id = %s AND e.track_id = %s AND "
                                   + VISIBLE, [variant, video_id, track])}
        r = tools.get_track_timeline(track_id=track, video_id=video_id, conn=conn)
        evs = r.get("events", [])
        times = [e["t_start"] for e in evs]
        add(f"get_track_timeline: track {track}, событий {n}",
            r["ok"] and {e["event_id"] for e in evs} == want and len(evs) == n and times == sorted(times)
            and all(e["track_id"] == track and e["video_id"] == video_id for e in evs), r.get("error", ""))
    else:
        add("get_track_timeline", None, "нет видимых событий с track_id")
    top = _sql(conn, "SELECT MAX(track_id) FROM events WHERE video_id = %s", [video_id])[0][0]
    r = tools.get_track_timeline(track_id=(top or 0) + 1, video_id=video_id, conn=conn)
    add("get_track_timeline: несуществующий track, пустой ответ", r["ok"] and r["count"] == 0, r.get("error", ""))

    # get_event_details: видимое событие находится, скрытое нет
    rows = _sql(conn, "SELECT e.event_id, e.event_type, e.t_start, r.vlm_description " + JOIN
                + "WHERE e.video_id = %s AND " + VISIBLE
                + " ORDER BY CASE WHEN r.vlm_description IS NULL THEN 1 ELSE 0 END, e.t_start, e.event_id LIMIT 1",
                [variant, video_id])
    if rows:
        eid, etype, t0, descr = rows[0]
        r = tools.get_event_details(event_id=eid, video_id=video_id, conn=conn)
        ev = r.get("event") or {}
        add(f"get_event_details: видимое событие {eid}",
            bool(r.get("found")) and (ev["event_type"], ev["t_start"], ev["vlm_description"]) == (etype, t0, descr),
            r.get("error", ""))
    else:
        add("get_event_details: видимое событие", None, "нет видимых событий")
    rows = _sql(conn, "SELECT e.event_id " + JOIN + "WHERE e.video_id = %s AND e.needs_vlm = TRUE AND "
                "COALESCE(r.vlm_status, 'not_checked') <> 'confirmed' ORDER BY e.event_id LIMIT 1", [variant, video_id])
    if rows:
        r = tools.get_event_details(event_id=rows[0][0], video_id=video_id, conn=conn)
        add(f"get_event_details: непроверенное событие {rows[0][0]} скрыто", r["ok"] and r["found"] is False, str(r)[:200])
    else:
        add("get_event_details: непроверенное событие скрыто", None, "таких событий в видео нет")

    # search_descriptions, по словам
    descr = _sql(conn, "SELECT e.event_id, r.vlm_description " + JOIN + "WHERE e.video_id = %s AND "
                 "r.vlm_description IS NOT NULL AND " + VISIBLE + " ORDER BY e.event_id", [variant, video_id])
    if not descr:
        add("search_descriptions: по словам", None, "нет описаний VLM у видимых событий")
        return None
    word = max(re.findall(r"[^\W_]+", descr[0][1].lower()), key=len)
    want = {e for e, d in descr if word in d.lower()}
    r = tools.search_descriptions(query=word, mode="keyword", top_k=tools.MAX_LIMIT, video_id=video_id, conn=conn)
    add(f"search_descriptions: по слову {word!r}, событий {len(want)}",
        r["ok"] and {e["event_id"] for e in r["results"]} == want and all(e["score"] == 1.0 for e in r["results"]),
        r.get("error", ""))
    r = tools.search_descriptions(query="zzqqxxyy", mode="keyword", video_id=video_id, conn=conn)
    add("search_descriptions: слова нет, пустой ответ", r["ok"] and r["count"] == 0, r.get("error", ""))
    return descr


def check_semantic(conn, video_id, descr, embedder, add):
    """Запрос равен описанию события: такое событие обязано быть первым со score около 1."""
    text = descr[0][1]
    r = tools.search_descriptions(query=text, mode="semantic", video_id=video_id, top_k=5, embedder=embedder, conn=conn)
    if r["ok"] and not r["count"] and r["skipped_no_embedding"]:
        add("search_descriptions: по смыслу", None, "в базе нет эмбеддингов этой модели (py -m database.loader embed)")
        return
    same = {e for e, d in descr if d == text}
    ok = r["ok"] and r["count"] > 0 and r["results"][0]["event_id"] in same and r["results"][0]["score"] > 0.99
    add("search_descriptions: по смыслу", ok, r.get("error", ""))


def run_checks(conn, embedder=None, out=print):
    """Возвращает (пройдено, провалов, пропущено)."""
    done = {True: 0, False: 0, None: 0}

    def add(name, ok, info=""):
        ok = None if ok is None else bool(ok)
        done[ok] += 1
        out({True: "OK     ", False: "FAIL   ", None: "ПРОПУСК"}[ok] + " " + name
            + (f" | {info}" if info and ok is not True else ""))

    videos = [r[0] for r in _sql(conn, "SELECT DISTINCT video_id FROM events ORDER BY video_id")]
    if not videos:
        add("в базе есть события", False, "таблица events пуста")
    for vid in videos:
        out(f"\n== {vid} ==")
        try:
            descr = check_video(conn, vid, add)
            if descr:
                if embedder is None:
                    add("search_descriptions: по смыслу", None, "запустите с --semantic")
                else:
                    check_semantic(conn, vid, descr, embedder, add)
        except Exception as e:  # noqa: BLE001  (ошибка SQL не должна скрыть остальные видео)
            conn.rollback()
            add(f"проверка прервана: {type(e).__name__}", False, str(e).strip().splitlines()[0] if str(e).strip() else "")

    out("\n== общее ==")
    r = tools.get_track_timeline(conn=conn)
    add("get_track_timeline без track_id: понятная ошибка", not r["ok"] and "track_id" in r["error"], str(r)[:200])
    r = tools.get_event_details(event_id="no_such_event", conn=conn)
    add("get_event_details: несуществующее событие", r["ok"] and r["found"] is False, str(r)[:200])
    return done[True], done[False], done[None]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semantic", action="store_true", help="проверить и поиск по смыслу (нужен sentence-transformers)")
    a = ap.parse_args(argv)
    try:
        conn = tools._connect()
    except Exception as e:  # noqa: BLE001  (текст ошибки psycopg2 пароль не содержит, но адрес не печатаем)
        print(f"Не удалось подключиться к базе ({type(e).__name__}). Проверьте DATABASE_URL.")
        return 1
    if hasattr(conn, "set_session"):
        conn.set_session(readonly=True)
        print(_sql(conn, "SELECT version()")[0][0].split(",")[0])
    else:
        print("ВНИМАНИЕ: это SQLite, а не PostgreSQL. Для T82 такой прогон не засчитывается.")
    embedder = None
    if a.semantic:
        from database import embeddings
        embedder = embeddings.get_default_embedder()
    try:
        ok, bad, skip = run_checks(conn, embedder)
    finally:
        conn.close()
    print(f"\nИТОГО: пройдено {ok}, провалов {bad}, пропущено {skip}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
