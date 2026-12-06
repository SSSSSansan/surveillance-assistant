"""Streamlit page «Methods» (T26): which method answers best, and which one the chat uses now.
Run from the project root: py -m streamlit run agent/app.py  (the page appears in the top menu).
Numbers are computed from the gold labels and the benchmark files in the repository (agent/quality_helpers.py)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent import quality_helpers as qh  # noqa: E402
from agent import quality_view as qv  # noqa: E402
from agent import ui_theme  # noqa: E402

ui_theme.setup_page(st, "Methods", "methods")
st.markdown('<div class="page-title"><span class="ico">&#9776;</span>Methods</div>', unsafe_allow_html=True)

try:
    videos = qv.gold_videos(ROOT)
except Exception as e:  # noqa: BLE001  (gold files missing or broken)
    st.error(f"Could not read the gold labels: {e}")
    st.stop()
if not videos:
    st.info("No gold labels found in eval/gold_real. Label crops on the Labeling page and export them first.")
    st.stop()

pick = st.selectbox("Video", ["All videos"] + videos)
video_id = None if pick == "All videos" else pick

st.markdown('<div class="rtitle">Clothing: methods against the gold labels</div>', unsafe_allow_html=True)
qv.render_comparison(st, ROOT, video_id, title=False)

st.markdown('<div class="rtitle">People count: modes against the human count</div>', unsafe_allow_html=True)
counts, cinfo = qh.count_rows(ROOT, video_id)
if counts:
    st.markdown(qh.table_html(counts, qh.COUNT_COLS), unsafe_allow_html=True)
    st.caption(f"{cinfo['frames']} labeled frames. Under/Over = share of frames where the model counted fewer/more "
               "people than the human. No winner is declared: the frame set is small.")
else:
    st.caption("No data: no people-count runs (server_runs2/count_*.jsonl) match the labeled frames.")

agree = qh.agreement_rows(ROOT)
if agree:
    st.markdown('<div class="rtitle">Labeler agreement</div>', unsafe_allow_html=True)
    st.dataframe([{"Pair": x["pair"], "Field": x["field"], "Objects": x["n"], "Agree": f"{x['agree']:.1%}",
                   "Cohen's kappa": f"{x['kappa']:.3f}"} for x in agree], hide_index=True, width="stretch")

models = []
if os.environ.get("DATABASE_URL"):                  # trained models live in the database (table `models`)
    try:
        from agent import tools  # noqa: E402
        from database import stage4_loader  # noqa: E402
        _conn = tools._connect()
        try:
            models = stage4_loader.list_models(_conn)
        finally:
            _conn.close()
    except Exception as e:  # noqa: BLE001  (no database, no table, no driver)
        st.caption(f"Trained models could not be read from the database ({type(e).__name__}).")
qv.render_models(st, models)