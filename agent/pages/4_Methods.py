"""Streamlit page «Methods» (T26): which method answers best, and which one the chat uses now.
Run from the project root: py -m streamlit run agent/app.py  (the page is in the sidebar).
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
st.markdown('<div class="page-title">Methods</div><div class="page-sub">How accurate the models are, checked against '
            'labels made by people.</div>', unsafe_allow_html=True)

try:
    videos = qv.gold_videos(ROOT)
except Exception as e:  # noqa: BLE001  (gold files missing or broken)
    st.error(f"Could not read the gold labels: {e}")
    st.stop()
if not videos:
    st.info("No gold labels found in eval/gold_real.")
    st.stop()

t_final, t_bench, t_count, t_agree, t_models = st.tabs(
    ["Results", "Prompt comparison", "People count", "Labelers", "Trained models"])

with t_final:
    qv.render_final(st, ROOT)

with t_bench:
    pick = st.selectbox("Video", ["All videos"] + videos, format_func=ui_theme.video_label)
    qv.render_benchmark(st, ROOT, None if pick == "All videos" else pick)

with t_count:
    counts, cinfo = qh.count_rows(ROOT, None)
    if counts:
        st.markdown(f'<div class="rpanel" style="overflow-x:auto">{qh.table_html(counts, qh.COUNT_COLS)}</div>',
                    unsafe_allow_html=True)
        st.caption(f"{cinfo['frames']} labeled frames. MAE: by how many people the model is off on average. Under/Over: share "
                   "of frames where the model counted fewer/more people than the human. The frame set is small, so no "
                   "winner is declared.")
    else:
        st.caption("No data: no people-count runs (server_runs2/count_*.jsonl) match the labeled frames.")

with t_agree:
    agree = qh.agreement_rows(ROOT)
    if agree:
        st.dataframe([{"Pair": x["pair"], "Field": x["field"], "Objects": x["n"], "Agree": f"{x['agree']:.1%}",
                       "Cohen's kappa": f"{x['kappa']:.3f}"} for x in agree], hide_index=True, width="stretch")
        st.caption("How often two people gave the same answer. No model can be expected to agree with people much more "
                   "than they agree with each other.")
    else:
        st.caption("No data: there are no objects labeled by two people.")

with t_models:
    models = []
    if os.environ.get("DATABASE_URL"):              # trained models live in the database (table `models`)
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
