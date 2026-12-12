"""Recalibra dashboard entry point.

Run from the project root (with the API running on port 8000):
    streamlit run ui/app.py --server.port 8501
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ui.components import top_bar  # noqa: E402
from ui.theme import inject_css  # noqa: E402

st.set_page_config(
    page_title="Recalibra",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

PAGES = [
    st.Page(
        "pages/overview.py", title="Upload & Overview", icon=":material/dashboard:", default=True
    ),
    st.Page("pages/experiments.py", title="Experiments & Leaderboard", icon=":material/science:"),
    st.Page("pages/model_detail.py", title="Model Detail", icon=":material/tune:"),
    st.Page("pages/live_monitor.py", title="Live Monitor", icon=":material/monitoring:"),
    st.Page(
        "pages/alerts_retrain.py", title="Alerts & Retrain", icon=":material/notifications_active:"
    ),
    st.Page("pages/explain.py", title="Explain a Prediction", icon=":material/query_stats:"),
    st.Page("pages/simulator.py", title="Traffic Simulator", icon=":material/bolt:"),
]

from ui import api  # noqa: E402

with st.sidebar:
    st.markdown(
        '<div class="rc-brand"><div class="rc-logo">R</div><div>'
        '<div class="rc-brand-name">Recalibra</div>'
        '<div class="rc-brand-tag">Self-healing ML</div></div></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Connection", expanded=False):
        st.text_input(
            "API base URL",
            value=api.DEFAULT_BASE_URL,
            key="api_base_url_override",
            help="Defaults to the API_BASE_URL environment variable.",
        )
        st.text_input(
            "API key",
            value=api.DEFAULT_API_KEY,
            type="password",
            key="api_key_override",
            help="Defaults to RECALIBRA_API_KEY. Leave empty for a local API without a key.",
        )

navigation = st.navigation(PAGES, position="sidebar")
top_bar(navigation.title)
navigation.run()
