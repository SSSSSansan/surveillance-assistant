"""Streamlit page «Timeline» (T83): events of one video in time order, filters, click on a row -> frame or clip.

Run from the project root (the page is in the sidebar):
    py -m streamlit run agent/app.py
Calculations: agent/timeline_helpers.py. Candidates that the VLM has not confirmed are shown as «Not verified».
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent import report_helpers as rh  # noqa: E402
from agent import snapshot_tools, ui_theme  # noqa: E402
from agent import timeline_helpers as th  # noqa: E402
from agent.archive_helpers import fmt_clock  # noqa: E402
from agent.ui_helpers import safe_clip_path  # noqa: E402

settings = ui_theme.setup_page(st, "Timeline", "timeline")
conn = ui_theme.demo_conn() if settings.db_mode == ui_theme.DEMO else None
st.markdown(rh.REPORT_CSS + th.TIMELINE_CSS, unsafe_allow_html=True)
st.markdown('<div class="page-title">Timeline</div>', unsafe_allow_html=True)

try:
    videos = th.list_event_videos(conn)
except Exception as e:  # noqa: BLE001  (no DATABASE_URL, no tables...)
    st.error(f"Could not read the events: {e}")
    st.stop()
if not videos:
    st.info("The database has no events yet. Load them: py -m database.loader cv cv/events.json")
    st.stop()

c_video, c_type, c_more = st.columns([2, 3, 1])
video_id = ui_theme.select_video(st, videos, "timeline_video", c_video)
events = th.load_events(conn, video_id)

labels = [x for x in th.TYPE_LABELS.values() if any(e["label"] == x for e in events)]
types = c_type.multiselect("Event type", labels, default=th.default_labels(labels), placeholder="All event types",
                           key=f"tl_type_{video_id}", label_visibility="collapsed")
with c_more.popover("Filters", icon=":material/tune:", width="stretch"):
    present = [s for s in th.STATUSES if any(e["status"] == s for e in events)]
    statuses = st.multiselect("Status", present, default=[s for s in present if s in th.DEFAULT_STATUSES],
                              placeholder="All statuses", key=f"tl_status_{video_id}")
    zones = sorted({e["zone_id"] for e in events if e["zone_id"]})
    zone = st.selectbox("Zone", ["All"] + zones, key=f"tl_zone_{video_id}")
    tracks = sorted({e["track_id"] for e in events if e["track_id"] is not None})
    person = st.selectbox("Person", ["All"] + [f"#{t}" for t in tracks], key=f"tl_person_{video_id}",
                          help="Track number. One person can have several tracks if the tracker lost them.")
    t0, t1 = float(min(e["t_start"] for e in events)), float(max(e["t_end"] for e in events))
    t_range = st.slider("Time range, s", min_value=t0, max_value=t1, value=(t0, t1),
                        key=f"tl_time_{video_id}") if t0 < t1 else None

shown = th.filter_events(events, types, statuses, None if zone == "All" else zone,
                         None if person == "All" else int(person[1:]), t_range)
if not shown:
    st.info("No events match these filters.")
    st.stop()

note = f"{len(shown)} of {len(events)} events."
hidden = [x for x in labels if types and x not in types]
if hidden:
    note += f" Not shown: {', '.join(x.lower() for x in hidden)}. Add them in the event type field."
st.caption(note)
chart = st.empty()
c_list, c_event = st.columns([1.15, 1], gap="medium")
rows = th.table_rows(shown)
# The key depends on the filters: otherwise a selected row number would point at another event after filtering.
table_key = f"tl_table_{hash((video_id, tuple(e['event_id'] for e in shown)))}"
with c_list:
    st.markdown('<div class="rtitle">Events</div>', unsafe_allow_html=True)
    picked = th.picked_index(st.dataframe(rows, hide_index=True, width="stretch", height=460, on_select="rerun",
                                          column_order=["Time", "Event", "Status", "Person", "Zone"],
                                          selection_mode="single-row", key=table_key), len(shown))
    st.caption("Tick a row to see its frame.")
picked = picked or 0                         # nothing is ticked: the first event, so the right side is never empty
event = shown[picked]
chart.markdown(f'<div class="rpanel">{th.lane_svg(shown, event["event_id"])}{th.legend_html(shown)}</div>',
               unsafe_allow_html=True)

with c_event:
    st.markdown(f'<div class="rtitle">{fmt_clock(event["t_start"])} · {html.escape(event["label"])}</div>',
                unsafe_allow_html=True)
    c_frame = st.container()
    st.text(f"Status: {event['status']}\nPerson: {rows[picked]['Person']}   Zone: {rows[picked]['Zone']}   "
            f"Time: {event['t_start']:g}–{event['t_end']:g} s\nID: {event['event_id']}")
    if event["status"] == th.UNVERIFIED:
        st.warning("This is a candidate from tracking. The VLM has not confirmed it, so it may not have happened.")
    elif event["status"] == th.REJECTED:
        st.warning("The VLM checked this candidate and rejected it.")
    if event["vlm_description"]:
        st.caption("VLM description")
        st.markdown(f'<div class="card-text">{html.escape(event["vlm_description"])}</div>', unsafe_allow_html=True)
with c_frame:
    clip = safe_clip_path(event["clip_path"], settings.clips_root)
    if clip and th.clip_plays_in_browser(clip):
        st.video(str(clip))
    else:
        summary = snapshot_tools.get_snapshot_summary(video_id=video_id, conn=conn)
        # get_snapshot_summary may fall back to another video when this one has no snapshots: never show those frames
        snaps = summary.get("snapshots") if summary.get("video_id") == video_id else None
        snap, gap = th.nearest_snapshot(snaps or [], event["t_start"])
        if snap is None:
            st.info("There are no archive frames for this video.")
        else:
            st.caption("Frame at the start of the event" if gap < 0.5 else
                       f"Nearest archive frame, {gap:.0f} s away from the start of the event")
            frame = safe_clip_path(snap.get("frame_path"), settings.clips_root)
            if frame:
                st.image(str(frame), width="stretch")
            else:
                st.info(f"Frame file not found: {snap.get('frame_path')}")
            st.caption(f"{fmt_clock(snap['t'])} · {snap['snapshot_id']} · people in frame: {snap['people_count']}")
        if clip:
            st.caption(f"The clip {clip.name} exists, but browsers cannot play its codec (mp4v).")
