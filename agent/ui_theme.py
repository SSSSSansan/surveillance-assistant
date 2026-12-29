"""UI theme for the Streamlit pages: light blue design, sidebar with navigation, chat, settings.

All colours live in PALETTES. The default palette is "light" (white panels on a soft blue background).
A dark variant is available with the environment variable UI_THEME=dark. To change colours, edit only the palette dict
(and .streamlit/config.toml, which colours Streamlit's own widgets). Logo and its animation: agent/brand.py.

The module does not import streamlit at load time (Streamlit is passed into the functions), so it can be tested
without Streamlit.
"""
import os
import re
from dataclasses import dataclass

from agent import brand, config

APP_NAME = "Surveillance Assistant"
DEMO = "Demo data"
PG = "PostgreSQL"
ALL_VIDEOS = "All videos"

# (key, label, page path relative to agent/app.py, icon). Labeling (pages/3_Labeling.py) is not in the menu on purpose.
NAV = [("assistant", "Assistant", "app.py", ":material/forum:"),
       ("timeline", "Timeline", "pages/5_Timeline.py", ":material/view_timeline:"),
       ("archive", "Archive", "pages/1_Archive.py", ":material/photo_library:"),
       ("report", "Report", "pages/2_Report.py", ":material/summarize:"),
       ("methods", "Methods", "pages/4_Methods.py", ":material/leaderboard:")]

PALETTES = {
    "light": {   # background #F5F8FC, cards #FFFFFF, primary #3978E8, accent #38BDF8, ink #1E293B
        "bg": "#F5F8FC", "shell": "rgba(255,255,255,.72)", "card": "#FFFFFF",
        "text": "#1E293B", "muted": "#64748B", "border": "rgba(57,120,232,.16)",
        "primary": "#3978E8", "accent": "#38BDF8", "soft": "rgba(57,120,232,.10)", "chip": "#E6EFFD",
        "shadow": "rgba(57,120,232,.14)", "ok": "#22C55E",
        "blob1": "rgba(56,189,248,.80)", "blob2": "rgba(57,120,232,.62)", "blob3": "rgba(167,139,250,.62)",
        "blob4": "rgba(244,114,182,.38)", "blob5": "rgba(45,212,191,.38)",
    },
    "dark": {    # UI_THEME=dark
        "bg": "#0F172A", "shell": "rgba(30,41,59,.62)", "card": "#1E293B",
        "text": "#E2E8F0", "muted": "#94A3B8", "border": "rgba(148,163,184,.22)",
        "primary": "#5B93F0", "accent": "#38BDF8", "soft": "rgba(91,147,240,.16)", "chip": "rgba(148,163,184,.16)",
        "shadow": "rgba(0,0,0,.35)", "ok": "#4ADE80",
        "blob1": "rgba(56,189,248,.28)", "blob2": "rgba(57,120,232,.36)", "blob3": "rgba(167,139,250,.28)",
        "blob4": "rgba(244,114,182,.16)", "blob5": "rgba(45,212,191,.14)",
    },
}


def palette(name=None):
    name = (name or os.environ.get("UI_THEME") or "light").strip().lower()
    return PALETTES.get(name, PALETTES["light"])


def build_css(p=None):
    p = p or palette()
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@700&display=swap');
:root {{
  --bg:{p['bg']}; --shell:{p['shell']}; --card:{p['card']}; --text:{p['text']}; --muted:{p['muted']};
  --border:{p['border']}; --primary:{p['primary']}; --accent:{p['accent']}; --soft:{p['soft']};
  --chip:{p['chip']}; --shadow:{p['shadow']}; --ok:{p['ok']};
  --grad: linear-gradient(135deg, {p['primary']} 0%, {p['accent']} 100%);
}}
.stApp {{ color: var(--text); background:
    radial-gradient(50% 45% at 95% 0%, {p['blob1']} 0%, transparent 65%),
    radial-gradient(50% 50% at 0% 100%, {p['blob2']} 0%, transparent 65%),
    radial-gradient(45% 45% at 100% 100%, {p['blob3']} 0%, transparent 65%),
    radial-gradient(40% 40% at 0% 0%, {p['blob4']} 0%, transparent 65%),
    radial-gradient(35% 35% at 50% 100%, {p['blob5']} 0%, transparent 65%), var(--bg);
  background-attachment: fixed; }}
#MainMenu, footer, [data-testid="stSidebarNav"] {{ display: none; }}
[data-testid="stHeader"] {{ background: transparent; }}
/* blocks that only carry styles take no space */
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style:only-child) {{ display: none; }}

/* ---- page panel ---- */
.block-container {{ width: calc(100% - 2rem); max-width: 1320px; margin: 1rem auto; padding: 1.7rem 2rem 2rem; background: var(--shell);
  border: 1px solid rgba(255,255,255,.7); border-radius: 28px; box-shadow: 0 20px 60px var(--shadow); }}
.page-title {{ font-size: 1.75rem; font-weight: 700; letter-spacing: -.025em; line-height: 1.2; color: var(--text); margin-bottom: .4rem; }}
.page-sub {{ color: var(--muted); margin: .2rem 0 .5rem; }}
.page-count {{ text-align: right; color: var(--muted); padding-top: .55rem; font-weight: 500; }}

/* ---- sidebar ---- */
[data-testid="stSidebar"] {{ background: transparent; border: 0; }}
[data-testid="stSidebarContent"] {{ margin: 1rem 0 1rem 1rem; height: calc(100% - 2rem); width: calc(100% - 1rem);
  background: var(--shell); border: 1px solid rgba(255,255,255,.7); border-radius: 28px; box-shadow: 0 20px 60px var(--shadow); }}
[data-testid="stSidebarHeader"] {{ height: 2.4rem; margin: 0; padding: .6rem .8rem 0; }}
[data-testid="stSidebarUserContent"] {{ padding: 0 1.1rem 1.2rem; }}
.brand {{ display: flex; align-items: center; gap: 11px; margin-bottom: 1rem; }}
.brand img {{ width: 38px; height: 38px; }}
.app-logo {{ font-size: 1.02rem; font-weight: 700; letter-spacing: -.015em; line-height: 1.2; color: var(--text); }}
.st-key-side_nav {{ gap: .25rem; margin: .6rem 0; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{ width: 100%; padding: .55rem .8rem; border-radius: 13px;
  color: var(--muted); font-weight: 500; background: transparent; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{ background: var(--soft); }}
.st-key-nav_on [data-testid="stPageLink-NavLink"], .st-key-nav_on [data-testid="stPageLink-NavLink"]:hover {{
  background: var(--grad); box-shadow: 0 6px 16px var(--shadow); }}
.st-key-nav_on [data-testid="stPageLink-NavLink"] * {{ color: #fff !important; font-weight: 600; }}
.side-status {{ display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: .84rem; padding: 0 .3rem; }}
.side-status i {{ width: 8px; height: 8px; border-radius: 50%; background: var(--ok); }}
.side-status.off i {{ background: #D97706; }}

/* ---- inputs and buttons ---- */
[data-testid="stMultiSelect"] [data-tag] {{ background: var(--chip); color: var(--primary); }}
[data-testid="stMultiSelect"] [data-tag] * {{ color: var(--primary); }}
.stButton > button, .stDownloadButton > button, [data-testid="stPopover"] button {{ border-radius: 13px;
  border: 1px solid var(--border); background: var(--card); color: var(--text); font-weight: 500; }}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPopover"] button:hover {{
  border-color: var(--primary); color: var(--primary); }}
.stButton > button[kind="primary"] {{ background: var(--grad); border-color: transparent; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ color: #fff; filter: brightness(1.06); }}
[data-testid="stExpander"] details {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; }}
[data-testid="stMetric"] {{ background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 12px 18px; }}
[data-testid="stMetricValue"] {{ font-size: 1.6rem; font-weight: 600; }}
[data-testid="stTabs"] [data-baseweb="tab"] {{ font-weight: 500; }}

/* ---- snapshot cards ---- */
.card {{ display: flex; gap: 18px; background: var(--card); border: 1px solid var(--border); border-radius: 20px; padding: 14px; }}
.card.hit {{ border-color: var(--primary); }}
.card-img {{ flex: 0 0 260px; }}
.card-img img {{ width: 100%; border-radius: 13px; display: block; }}
.card-img .noimg {{ aspect-ratio: 16/9; border-radius: 13px; background: var(--chip); color: var(--muted);
  display: flex; align-items: center; justify-content: center; font-size: .85rem; }}
.card-body {{ flex: 1; min-width: 0; }}
.card-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 4px; }}
.ts {{ color: var(--text); font-weight: 700; font-size: 1.15rem; }}
.meta, .muted {{ color: var(--muted); font-size: .85rem; }}
.badge {{ background: var(--chip); border-radius: 999px; padding: 2px 10px; font-size: .8rem; font-weight: 600; color: var(--primary); }}
.badge.hit {{ background: var(--grad); color: #fff; }}
.card-text {{ line-height: 1.5; font-size: .88rem; color: var(--muted); }}
.card details {{ margin-top: 8px; }}
.card summary {{ cursor: pointer; font-size: .85rem; font-weight: 500; color: var(--primary); }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; margin: 5px 5px 0 0; padding: 2px 10px;
  border-radius: 999px; background: var(--chip); font-size: .8rem; font-weight: 500; }}
.dot {{ width: 9px; height: 9px; border-radius: 50%; border: 1px solid rgba(100,116,139,.45); display: inline-block; }}
.st-key-archive_grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 16px; align-items: start; }}
.st-key-archive_grid .card {{ flex-direction: column; gap: 12px; }}
.st-key-archive_grid .card-img {{ flex: none; }}
@media (max-width: 760px) {{ .card {{ flex-direction: column; }} .card-img {{ flex: none; }}
  .block-container {{ padding: 1.2rem 1rem; }} }}

/* ---- start screen ---- */
.hello h1 {{ font-family: 'Manrope', 'Inter', sans-serif; font-weight: 700; font-size: clamp(2rem, 3.6vw, 3.1rem);
  line-height: 1.15; letter-spacing: -.035em; color: var(--text); padding: 0; margin: 0 0 .8rem; }}
.hello p {{ font-size: 1.1rem; color: var(--muted); margin: 0 0 1.4rem; }}
.hello-pic {{ display: flex; justify-content: flex-end; padding-right: 1rem; }}
.hello-pic img {{ width: 210px; animation: float 7s ease-in-out infinite; }}
.hello-pic img.still {{ display: none; }}
@keyframes float {{ 50% {{ transform: translateY(-10px); }} }}
@media (max-width: 760px) {{ .hello-pic {{ justify-content: flex-start; }} .hello-pic img {{ width: 130px; }} }}
@media (prefers-reduced-motion: reduce) {{ .hello-pic img {{ display: none; }}
  .hello-pic img.still {{ display: block; animation: none; }} }}
.st-key-start_chat button {{ padding: .8rem 2rem; border-radius: 999px; box-shadow: 0 10px 26px rgba(57,120,232,.30); }}
.st-key-start_chat button p {{ font-size: 1.05rem; font-weight: 600; }}

/* ---- chat ---- */
[data-testid="stLayoutWrapper"]:has(> .st-key-chat_messages) {{ height: calc(100vh - 276px) !important; min-height: 240px; flex: none; }}
.st-key-chat_messages {{ height: 100% !important; padding-top: .6rem; }}
[data-testid="stChatMessage"] {{ display: block !important; position: relative; background: transparent; border: 0;
  padding: .3rem 0 .3rem 46px; }}
[data-testid^="stChatMessageAvatar"], [data-testid="stChatMessage"] > img {{ position: absolute; left: 0; top: .3rem;
  width: 34px; height: 34px; margin: 0; border-radius: 50%; }}
[data-testid="stChatMessageContent"] {{ margin: 0; width: fit-content; max-width: min(100%, 880px); padding: 12px 18px;
  background: var(--card); border: 1px solid var(--border); border-radius: 6px 20px 20px 20px; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ padding-left: 0; }}
[data-testid="stChatMessageAvatarUser"] {{ display: none; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  margin-left: auto; max-width: 72%; background: var(--grad); border-color: transparent; border-radius: 20px 20px 6px 20px; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * {{ color: #fff; }}

/* composer: question field, under it the video and the Quick / Deep switch */
.st-key-composer {{ background: var(--card); border: 1px solid var(--border); border-radius: 24px; padding: 10px 14px 12px;
  gap: .4rem; box-shadow: 0 12px 34px var(--shadow); }}
.st-key-composer [data-testid="stChatInput"], .st-key-composer [data-testid="stChatInput"] > div,
.st-key-composer [data-testid="stChatInput"] [data-baseweb] {{ background: transparent !important; border: 0 !important; box-shadow: none !important; }}
[data-testid="stChatInputSubmitButton"] {{ background: var(--grad); color: #fff; border-radius: 50%; }}
</style>
"""


@dataclass
class Settings:
    base_url: str
    model: str
    db_mode: str
    clips_root: str


def video_label(video_id):
    """Readable name of a video: «MEVA · school G421 · 2018-03-15 15:00». An unknown format is shown as it is."""
    v = str(video_id)
    m = re.match(r"(\d{4}-\d\d-\d\d)\.(\d\d)-(\d\d)-\d\d\.[\d-]+\.(\w+)\.(G\d+)", v)
    if m:
        return f"MEVA · {m[4]} {m[5]} · {m[1]} {m[2]}:{m[3]}"
    m = re.match(r"(D\d+)_(\d{4})(\d\d)(\d\d)(\d\d)(\d\d)\d\d_", v)
    if m:
        return f"KBTU · {m[1]} · {m[2]}-{m[3]}-{m[4]} {m[5]}:{m[6]}"
    return v


def _remember(st, key, kept_key, options, default):
    """Streamlit forgets a widget when its page is left. The choice is kept under another key and put back here,
    before the widget is drawn. options=None: any value is valid."""
    ss = st.session_state
    def valid(v):
        return v is not None if options is None else v in options
    # Always assigned, even when the value is unchanged: otherwise it is lost on the second change of page.
    ss[key] = next((v for v in (ss.get(key), ss.get(kept_key)) if valid(v)), default)


def select_video(st, videos, key, where=None, extra=()):
    """Video choice shared by all pages: pick a video in the chat, and Timeline or Archive open the same one."""
    options = list(videos) + list(extra)
    _remember(st, key, "_video", options, options[0])
    video = (where or st).selectbox("Video", options, key=key, format_func=video_label, label_visibility="collapsed")
    st.session_state["_video"] = video
    return video


def new_chat(st):
    st.session_state["chat"] = []
    st.session_state["open_clips"] = []
    st.session_state["started"] = True


def render_settings(st):
    """Connection settings in a pop-up at the bottom of the sidebar."""
    fields = {}
    with st.popover("Settings", icon=":material/settings:", width="stretch"):
        options = [DEMO, PG]
        _remember(st, "cfg_db", "_db_mode", options, PG if os.environ.get("DATABASE_URL") else DEMO)
        db_mode = st.selectbox("Database", options, key="cfg_db")
        for key, label, default, tip in (
                ("cfg_model", "Language model", config.llm_model(), "Name of the model in Ollama or another server."),
                ("cfg_base_url", "Model server", config.llm_base_url(), "OpenAI-compatible API address."),
                ("cfg_clips", "Folder with frames and clips", str(config.clips_root()), None)):
            _remember(st, key, "_" + key, None, default)
            fields[key] = st.text_input(label, key=key, help=tip)
            st.session_state["_" + key] = fields[key]
    st.session_state["_db_mode"] = db_mode
    ready = db_mode == DEMO or bool(os.environ.get("DATABASE_URL"))
    text = "Demo database" if db_mode == DEMO else "PostgreSQL" if ready else "DATABASE_URL is not set"
    st.markdown(f'<div class="side-status{"" if ready else " off"}"><i></i>{text}</div>', unsafe_allow_html=True)
    return Settings(base_url=fields["cfg_base_url"], model=fields["cfg_model"], db_mode=db_mode,
                    clips_root=fields["cfg_clips"])


def render_sidebar(st, active):
    """Logo, «New chat», pages, settings. Returns Settings."""
    with st.sidebar:
        st.markdown(f'<div class="brand"><img src="{brand.data_uri(brand.logo_svg())}" alt="">'
                    f'<span class="app-logo">{APP_NAME}</span></div>', unsafe_allow_html=True)
        clicked = st.button("New chat", key="new_chat", icon=":material/add:", width="stretch", on_click=new_chat, args=(st,))
        with st.container(key="side_nav"):
            for key, label, path, icon in NAV:
                with st.container(key="nav_on" if key == active else f"nav_{key}"):
                    st.page_link(path, label=label, icon=icon, width="stretch")
        settings = render_settings(st)
    if clicked and active != "assistant":
        st.switch_page("app.py")
    return settings


MODE_LABELS = {config.QUICK: "Quick", config.DEEP: "Deep"}
MODE_ICONS = {config.QUICK: ":material/bolt:", config.DEEP: ":material/neurology:"}
MODE_HELP = ("Quick: SigLIP classifier, says «not sure» when its confidence is low. "
             "Deep: Qwen3.5-9B vision-language model. Both read results computed in advance. "
             "The mode only affects questions about clothing.")


def render_mode(st, where=None):
    """Quick / Deep switch of the chat. A click on the active half would clear the choice: it is put back."""
    modes = list(MODE_LABELS)
    _remember(st, "answer_mode", "_answer_mode", modes, config.default_answer_mode())
    mode = (where or st).segmented_control("Clothing answers", modes, key="answer_mode", help=MODE_HELP,
                                           format_func=lambda m: f"{MODE_ICONS[m]} {MODE_LABELS[m]}",
                                           label_visibility="collapsed")
    mode = mode if mode in modes else st.session_state["answer_mode"]
    st.session_state["_answer_mode"] = mode
    return mode


def setup_page(st, title, active):
    """Common start of every page: window settings, styles, sidebar. Returns Settings."""
    st.set_page_config(page_title=f"{title} | {APP_NAME}", page_icon=brand.logo_svg(), layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(build_css(), unsafe_allow_html=True)
    return render_sidebar(st, active)


_DEMO_CONN = None


def demo_conn():
    """One demo SQLite database per process (test data, not production)."""
    global _DEMO_CONN
    if _DEMO_CONN is None:
        from agent.demo_db import make_demo_db
        _DEMO_CONN = make_demo_db(embedder=config.embedder_from_env())
    return _DEMO_CONN