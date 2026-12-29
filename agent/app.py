"""«Assistant» page: chat with the agent over the event log and the snapshot archive.

Run from the project root:
    python -m streamlit run agent/app.py
A new session opens with a start screen, «Go to chat» leads to the chat. Other pages and settings (model, database,
clips folder) are in the sidebar. Layout and colours: agent/ui_theme.py, logo: agent/brand.py.
The agent answers about the video chosen under the question field; a video named in the question itself wins.
Every question is handled separately: earlier chat messages are not sent to the model.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:   # streamlit run кладёт в sys.path папку скрипта, а не корень проекта
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent import brand, config, snapshot_tools, ui_theme  # noqa: E402
from agent.archive_helpers import collect_snapshots, fmt_clock, people_html  # noqa: E402
from agent.llm import OpenAICompatClient  # noqa: E402
from agent.runner import run_agent  # noqa: E402
from agent.timeline_helpers import list_event_videos  # noqa: E402
from agent.ui_helpers import collect_events, event_row, safe_clip_path  # noqa: E402

GREETING = "Hi! Choose a video below and ask me about it: events, people, clothing or time."
HELLO = ("<div class=\"hello\"><h1>Hi, I'm Surveillance Assistant</h1>"
         "<p>I find events, people and clothing in video.</p></div>")

settings = ui_theme.setup_page(st, "Assistant", "assistant")
history = st.session_state.setdefault("chat", [])
st.session_state.setdefault("open_clips", [])


def _start():
    st.session_state["started"] = True


if not st.session_state.get("started") and not history:      # start screen: once per session, without the sidebar
    st.markdown('<style>[data-testid="stSidebar"], [data-testid="stExpandSidebarButton"] {display: none}'
                '.block-container {min-height: calc(100vh - 2rem); display: flex; flex-direction: column; '
                'justify-content: center; padding-left: 5rem; padding-right: 5rem}'
                '.block-container > div {flex: 0 0 auto; height: auto}</style>', unsafe_allow_html=True)
    c_pic, c_text = st.columns([1, 2], vertical_alignment="center", gap="large")
    c_pic.markdown(f'<div class="hello-pic"><img src="{brand.data_uri(brand.aperture_svg())}" alt="">'
                   f'<img class="still" src="{brand.data_uri(brand.logo_svg())}" alt=""></div>', unsafe_allow_html=True)
    with c_text:
        st.markdown(HELLO, unsafe_allow_html=True)
        st.button("Go to chat", key="start_chat", type="primary", icon=":material/arrow_forward:",
                  icon_position="right", on_click=_start)
    st.stop()


def _open_clip(key):
    if key not in st.session_state["open_clips"]:
        st.session_state["open_clips"].append(key)


def render_result(idx, res):
    """Assistant reply: text, events with clip buttons, archive frames, function calls."""
    if res.error:
        st.error(f"Could not get an answer: {res.error}")
    if res.answer:
        st.markdown(res.answer)

    events = collect_events(res.steps)
    if events:
        st.caption("Events")
        st.dataframe([event_row(e) for e in events], hide_index=True)
        for ev in (e for e in events if e.get("clip_path")):
            key = f"clip_{idx}_{ev.get('video_id')}_{ev['event_id']}"
            st.button(f"Show clip: {ev['event_id']} ({event_row(ev)['time']})", key=key,
                      on_click=_open_clip, args=(key,))
            if key in st.session_state["open_clips"]:
                path = safe_clip_path(ev["clip_path"], settings.clips_root)
                if path:
                    st.video(str(path))
                else:
                    st.warning(f"Clip file not found in folder \"{settings.clips_root}\": {ev['clip_path']}")

    snaps = collect_snapshots(res.steps)
    if snaps:
        st.caption("Frames from the archive")
        for start in range(0, min(len(snaps), 8), 4):
            row = snaps[start:start + 4]
            for col, sn in zip(st.columns(4), row):
                with col:
                    path = safe_clip_path(sn.get("frame_path"), settings.clips_root)
                    if path:
                        st.image(str(path), width=220)
                    else:
                        st.caption(f"Frame not found: {sn.get('frame_path') or 'no path'}")
                    st.caption(f"{fmt_clock(sn['t'])} ({sn['t']:g} s), people: {sn.get('people_count')}")
                    if sn.get("people"):
                        st.markdown(people_html(sn["people"]), unsafe_allow_html=True)

    with st.expander("Function calls (for checking)"):
        for step in res.steps:
            st.code(json.dumps({"function": step.name, "arguments": step.arguments, "result": step.result},
                               ensure_ascii=False, indent=2), language="json")
        st.caption(f"Response time: {res.seconds} s")


def list_videos(conn):
    """Videos the agent can answer about: with snapshots or with events. No database: an empty list."""
    out = []
    for load in (snapshot_tools.list_snapshot_videos, list_event_videos):
        try:
            out += [v for v in load(conn) if v not in out]
        except Exception:  # noqa: BLE001  (no DATABASE_URL, no tables: the question below explains it)
            pass
    return sorted(out)


conn = ui_theme.demo_conn() if settings.db_mode == ui_theme.DEMO else None
no_database = settings.db_mode != ui_theme.DEMO and not os.environ.get("DATABASE_URL")
videos = [] if no_database else list_videos(conn)

st.markdown('<div class="page-title">Assistant</div>', unsafe_allow_html=True)
messages = st.container(key="chat_messages", height=480, border=False)   # scrolls by itself, the input stays in view
with st.container(key="composer"):
    prompt = st.chat_input("Ask about events, people or clothing...")
    c_video, c_mode = st.columns([2, 1], vertical_alignment="center")
    video = ui_theme.select_video(st, videos, "chat_video", c_video, extra=[ui_theme.ALL_VIDEOS]) if videos else None
    mode = ui_theme.render_mode(st, c_mode)

BOT = brand.logo_svg()
with messages:
    with st.chat_message("assistant", avatar=BOT):
        st.markdown(GREETING)
    for i, msg in enumerate(history):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar=BOT):
                render_result(i, msg["result"])

question = (prompt or "").strip()
if question and no_database:
    # Без базы каждая функция падает, а слабая модель отвечает «нет»: честнее не отвечать вовсе.
    st.error("PostgreSQL is selected in Settings, but DATABASE_URL is not set, so the question was not "
             "answered. Set DATABASE_URL and restart the app, or switch to the demo database.")
    st.stop()
if question:
    history.append({"role": "user", "content": question})
    client = OpenAICompatClient(base_url=settings.base_url, model=settings.model)
    with messages:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=BOT):
            with st.spinner("Looking through the archive..."):
                with config.use_answer_mode(mode):
                    result = run_agent(question, client, conn=conn, embedder=config.embedder_from_env(),
                                       video_id=None if video == ui_theme.ALL_VIDEOS else video)
            history.append({"role": "assistant", "content": result.answer, "result": result})
            render_result(len(history) - 1, result)
