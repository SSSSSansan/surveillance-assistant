"""Streamlit page «Labeling» (T18, T46): gold-standard labels for clothing and gender (crops) and people count (frames).
Stage 4: a dataset switch (meva / kbtu), a gender field, a mode that adds gender to already labeled crops (T54)
and a mode that resolves crops where the labelers did not reach a majority (T59, the only mode that shows other
people's answers, on purpose).

Run from the project root (the page appears in the top menu):
    py -m streamlit run agent/app.py
Needs the tables from database/schema_gold.sql with crops/frames loaded by database/gold_loader.py.
Rules the page enforces:
  * the labeler sees only the picture: model answers and other labelers' values are never shown;
  * one row per (crop, labeler): saving again replaces your own label, never someone else's.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent import ui_theme  # noqa: E402
from agent.ui_helpers import safe_clip_path  # noqa: E402
from database import gold_loader as gl  # noqa: E402
from database import stage4_loader as s4  # noqa: E402

CHOOSE = "— choose —"
NONE2 = "— none —"
# Stored values stay Russian (as in eval/gold/README.md); the page shows English captions.
VISIBLE_LABELS = {"да": "yes (front or side)", "спиной": "back turned", "частично": "partly visible",
                  "не видно": "not visible (skip in the benchmark)"}
MODES = ("Clothing (crops)", "People count (frames)", "Gender (labeled crops)", "Resolve disagreements")
GENDER_LABELS = {"male": "male", "female": "female", "unknown": "unknown (cannot tell)"}
GENDER_NOTE = ("Gender is the perceived outward appearance, used only for the attribute benchmark (as in PETA/RAP). "
               "Choose «unknown» when you cannot tell: back turned, small, partly hidden.")

settings = ui_theme.setup_page(st, "Labeling", "labeling")
st.markdown('<div class="page-title"><span class="ico">&#9998;</span>Labeling</div>', unsafe_allow_html=True)

if settings.db_mode == ui_theme.DEMO:
    conn = ui_theme.demo_conn()
    st.info("Demo database: no crops here. Choose PostgreSQL in «Connection settings» to label real data.")
else:
    from agent import tools
    conn = tools._connect()
c_name, c_ds = st.columns([1.4, 1.4])
labeler = c_name.text_input("Your name", value="", key="gold_labeler", placeholder="e.g. Aigerim").strip()
dataset = c_ds.radio("Dataset", gl.DATASETS, horizontal=True, key="gold_dataset")
try:
    gl.apply_schema(conn)         # no-op when the tables already exist
    videos = gl.gold_videos(conn, dataset)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the labeling tables: {e}")
    st.stop()
if not videos:
    st.info(f"Nothing to label in the «{dataset}» dataset yet. Load the files: "
            f"py -m database.gold_loader crops <crops_index.json> --dataset {dataset}, "
            f"then frames <frames_index.json> --dataset {dataset}")
    st.stop()

c_video, c_mode = st.columns([2.4, 3])
video_id = c_video.selectbox("Video", videos, key="gold_video")
mode = c_mode.radio("What to do", MODES, horizontal=True, key="gold_mode")
if not labeler:
    st.warning("Enter your name first: it is saved with every label, and each crop needs two independent labelers.")
    st.stop()

pr = gl.progress(conn, labeler, dataset)
if mode == MODES[0]:
    st.progress(min(1.0, pr["people_done"] / max(1, pr["people_total"])),
                text=f"{labeler}: {pr['people_done']} of {pr['people_total']} crops labeled")
elif mode == MODES[1]:
    st.progress(min(1.0, pr["frames_done"] / max(1, pr["frames_total"])),
                text=f"{labeler}: {pr['frames_done']} of {pr['frames_total']} frames counted")
elif mode == MODES[2]:
    st.progress(min(1.0, pr["gender_done"] / max(1, pr["people_done"])),
                text=f"{labeler}: gender set for {pr['gender_done']} of your {pr['people_done']} labeled crops")


def image_path(*candidates):
    """First existing file inside the clips folder; paths from the database are never trusted blindly."""
    root = settings.clips_root
    for c in candidates:
        if not c:
            continue
        for rel in (c, Path(c).name, f"full/{Path(c).name}", f"frames/{Path(c).name}"):
            p = safe_clip_path(str(rel), root)
            if p:
                return p
    return None


skipped = st.session_state.setdefault("gold_skipped", set())

if mode == MODES[0]:
    # ---- clothing on crops
    todo = [c for c in gl.next_crops(conn, labeler, video_id, limit=len(skipped) + 1, dataset=dataset)
            if c["crop_id"] not in skipped][:1]
    if not todo:
        st.success("All crops of this video are labeled by you." + (" Skipped ones come back after a page reload."
                                                                       if skipped else ""))
    else:
        crop = todo[0]
        left, right = st.columns([1.2, 1])
        img = image_path(crop["full_path"])
        if img:
            left.image(str(img), caption=f"{crop['crop_id']} · box height {crop['box_h']:.0f}px")
        else:
            left.error(f"No picture for {crop['crop_id']} in «{settings.clips_root}». "
                       "Set «Folder with clips and frames» in Connection settings to the folder with the crops.")
        k = crop["crop_id"]
        with right:
            st.caption("Label the clothing of the UPPER body (the whole crop is shown for context).")
            color = st.selectbox("Main color", [CHOOSE] + list(gl.COLORS), key=f"color_{k}")
            color_2 = st.selectbox("Second color (optional)", [NONE2] + [c for c in gl.COLORS if c != "unknown"],
                                   key=f"color2_{k}")
            typ = st.selectbox("Type", [CHOOSE] + list(gl.TYPES), key=f"type_{k}")
            gender = st.selectbox("Gender (perceived)", [CHOOSE] + list(GENDER_LABELS), key=f"gender_{k}",
                                  format_func=lambda v: GENDER_LABELS.get(v, v))
            st.caption(GENDER_NOTE)
            vis_key = st.radio("Is the upper body visible?", list(VISIBLE_LABELS), key=f"vis_{k}",
                               format_func=lambda v: VISIBLE_LABELS[v], index=0)
            b_save, b_skip, b_undo = st.columns(3)
            if b_save.button("Save and next", type="primary", key=f"save_{k}"):
                if vis_key != "не видно" and (color == CHOOSE or typ == CHOOSE):
                    st.error("Choose a color and a type (or mark the crop «not visible»).")
                elif vis_key != "не видно" and gender == CHOOSE:
                    st.error("Choose a gender («unknown» is allowed).")
                else:
                    ok, msg = gl.save_people_label(
                        conn, crop["video_id"], crop["snapshot_id"], crop["person_idx"], labeler,
                        "unknown" if color == CHOOSE else color, "unknown" if typ == CHOOSE else typ, vis_key,
                        None if color_2 == NONE2 else color_2, crop["box_h"],
                        "unknown" if gender == CHOOSE else gender)
                    if ok:
                        st.session_state["gold_last"] = (crop["video_id"], crop["snapshot_id"], crop["person_idx"])
                        st.rerun()
                    else:
                        st.error(msg)
            if b_skip.button("Skip", key=f"skip_{k}"):
                skipped.add(k)
                st.rerun()
            last = st.session_state.get("gold_last")
            if last and b_undo.button("Undo last", key=f"undo_{k}"):
                gl.delete_people_label(conn, *last, labeler)
                st.session_state["gold_last"] = None
                st.rerun()
elif mode == MODES[1]:
    # ---- people count on whole frames
    todo = gl.next_frames(conn, labeler, video_id, limit=1, dataset=dataset)
    if not todo:
        st.success("All frames of this video are counted by you.")
    else:
        fr = todo[0]
        img = image_path(fr["frame_path"])
        st.caption("Count a person if the head and part of the torso are visible (even if partly hidden). "
                   "People in doorways and at the frame edge count; reflections and photos on walls do not. "
                   "Count yourself, do not rely on any model.")
        if img:
            st.image(str(img), caption=f"{fr['snapshot_id']} · {fr['t']:.0f} s")
        else:
            st.error(f"No picture for {fr['snapshot_id']} in «{settings.clips_root}». "
                     "Set «Folder with clips and frames» in Connection settings to the folder with the frames.")
        k = fr["snapshot_id"]
        n = st.number_input("People in the frame", min_value=0, max_value=200, value=0, step=1, key=f"n_{k}")
        b_save, b_undo = st.columns(2)
        if b_save.button("Save and next", type="primary", key=f"fsave_{k}"):
            ok, msg = gl.save_frame_label(conn, fr["video_id"], fr["snapshot_id"], labeler, int(n))
            if ok:
                st.session_state["gold_last_frame"] = (fr["video_id"], fr["snapshot_id"])
                st.rerun()
            else:
                st.error(msg)
        lf = st.session_state.get("gold_last_frame")
        if lf and b_undo.button("Undo last", key=f"fundo_{k}"):
            gl.delete_frame_label(conn, *lf, labeler)
            st.session_state["gold_last_frame"] = None
            st.rerun()
elif mode == MODES[2]:
    # ---- gender for crops this labeler has already labeled (T54)
    todo = [c for c in gl.next_gender_crops(conn, labeler, video_id, limit=len(skipped) + 1, dataset=dataset)
            if c["crop_id"] not in skipped][:1]
    if not todo:
        st.success("Gender is set for all your labeled crops of this video." + (
            " Skipped ones come back after a page reload." if skipped else ""))
    else:
        crop = todo[0]
        k = crop["crop_id"]
        left, right = st.columns([1.2, 1])
        img = image_path(crop["full_path"])
        if img:
            left.image(str(img), caption=f"{crop['crop_id']} · box height {crop['box_h']:.0f}px")
        else:
            left.error(f"No picture for {crop['crop_id']} in «{settings.clips_root}».")
        with right:
            st.caption(GENDER_NOTE)
            gender = st.selectbox("Gender (perceived)", [CHOOSE] + list(GENDER_LABELS), key=f"ggender_{k}",
                                  format_func=lambda v: GENDER_LABELS.get(v, v))
            b_save, b_skip = st.columns(2)
            if b_save.button("Save and next", type="primary", key=f"gsave_{k}"):
                if gender == CHOOSE:
                    st.error("Choose a gender («unknown» is allowed).")
                else:
                    ok, msg = gl.save_gender_label(conn, crop["video_id"], crop["snapshot_id"], crop["person_idx"],
                                                   labeler, gender)
                    if ok:
                        st.rerun()
                    else:
                        st.error(msg)
            if b_skip.button("Skip", key=f"gskip_{k}"):
                skipped.add(k)
                st.rerun()
else:
    # ---- crops without a majority: show all answers and record the final decision (T59)
    st.warning("This mode shows the other labelers' answers, on purpose: use it only to settle disagreements, "
               "not to label.")
    todo = [c for c in s4.disagreements(conn, dataset, video_id, limit=len(skipped) + 1)
            if c["crop_id"] not in skipped][:1]
    if not todo:
        st.success("No crops left without a majority in this video." + (
            " Skipped ones come back after a page reload." if skipped else ""))
    else:
        crop = todo[0]
        k = crop["crop_id"]
        left, right = st.columns([1.2, 1])
        img = image_path(crop["full_path"])
        if img:
            left.image(str(img), caption=f"{crop['crop_id']} · box height {crop['box_h'] or 0:.0f}px")
        else:
            left.error(f"No picture for {crop['crop_id']} in «{settings.clips_root}».")
        left.dataframe([{"Labeler": x["labeler"], "Color": x["color"], "Color 2": x["color_2"] or "-",
                         "Type": x["type"], "Visible": x["visible"], "Gender": x["gender"] or "-"}
                        for x in crop["labels"]], hide_index=True, width="stretch")
        first = crop["labels"][0]
        with right:
            def pick(label, options, value, key):
                return st.selectbox(label, options, index=options.index(value) if value in options else 0, key=key)
            color = pick("Final main color", list(gl.COLORS), crop["color"] or first["color"], f"rcolor_{k}")
            color_2 = st.selectbox("Final second color (optional)", [NONE2] + [c for c in gl.COLORS if c != "unknown"],
                                   key=f"rcolor2_{k}")
            typ = pick("Final type", list(gl.TYPES), crop["type"] or first["type"], f"rtype_{k}")
            vis = pick("Final visibility", list(VISIBLE_LABELS), crop["visible"] or first["visible"], f"rvis_{k}")
            genders = [x["gender"] for x in crop["labels"] if x["gender"]]
            gender = pick("Final gender", list(GENDER_LABELS), max(set(genders), key=genders.count) if genders else None,
                          f"rgender_{k}")
            note = st.text_input("Note (optional)", key=f"rnote_{k}")
            b_save, b_skip = st.columns(2)
            if b_save.button("Save decision", type="primary", key=f"rsave_{k}"):
                ok, msg = s4.save_resolution(conn, crop["video_id"], crop["snapshot_id"], crop["person_idx"], labeler,
                                             color, typ, vis, gender, None if color_2 == NONE2 else color_2,
                                             note.strip() or None)
                if ok:
                    st.rerun()
                else:
                    st.error(msg)
            if b_skip.button("Skip", key=f"rskip_{k}"):
                skipped.add(k)
                st.rerun()