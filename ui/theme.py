"""Visual theme: dark control-room CSS for Streamlit and a matching Plotly template.

Palette (from the design brief):
    background #0B0D14, panels #131622 with 1px #1E2235 borders, text #F8FAFC,
    labels #94A3B8, cyan accent #00F5D4 / #2DD4BF, violet #7C3AED / #A855F7,
    status emerald, amber and crimson.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PALETTE = {
    "bg": "#0B0D14",
    "panel": "#131622",
    "border": "#1E2235",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "cyan": "#00F5D4",
    "teal": "#2DD4BF",
    "violet": "#7C3AED",
    "purple": "#A855F7",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "crimson": "#EF4444",
}

TONE_COLOR = {
    "healthy": PALETTE["emerald"],
    "success": PALETTE["emerald"],
    "warning": PALETTE["amber"],
    "critical": PALETTE["crimson"],
    "stable": PALETTE["emerald"],
    "moderate": PALETTE["amber"],
    "significant": PALETTE["crimson"],
    "info": PALETTE["cyan"],
    "violet": PALETTE["purple"],
    "muted": PALETTE["muted"],
    "unknown": PALETTE["muted"],
}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
  color: #F8FAFC;
}
.stApp { background: #0B0D14; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1480px; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
  background: #0E1120;
  border-right: 1px solid #1E2235;
}
section[data-testid="stSidebar"] > div { padding-top: 1.2rem; }
.rc-brand { display: flex; align-items: center; gap: 12px; padding: 4px 8px 18px 8px; }
.rc-logo {
  width: 40px; height: 40px; border-radius: 12px;
  background: linear-gradient(135deg, #00F5D4 0%, #7C3AED 100%);
  box-shadow: 0 0 22px rgba(0,245,212,.35);
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; color: #0B0D14; font-size: 18px;
}
.rc-brand-name { font-size: 18px; font-weight: 700; letter-spacing: .3px; }
.rc-brand-tag { font-size: 11px; color: #94A3B8; letter-spacing: .6px; text-transform: uppercase; }

/* pill navigation (st.navigation links) */
[data-testid="stSidebarNav"] ul { padding: 0; }
[data-testid="stSidebarNavLink"] {
  border-radius: 999px !important;
  margin: 4px 6px !important;
  padding: 10px 16px !important;
  color: #94A3B8 !important;
  border: 1px solid transparent;
  transition: all .18s ease;
}
[data-testid="stSidebarNavLink"]:hover { background: #161A2B !important; color: #F8FAFC !important; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: linear-gradient(90deg, rgba(0,245,212,.16), rgba(124,58,237,.18)) !important;
  color: #F8FAFC !important;
  border: 1px solid rgba(0,245,212,.35);
  box-shadow: 0 0 18px rgba(0,245,212,.12);
}
[data-testid="stSidebarNavLink"] span { font-weight: 600; font-size: 14px; }

/* ---------- top bar ---------- */
.rc-title { font-size: 26px; font-weight: 700; letter-spacing: -.2px; line-height: 1.2; }
.rc-sub { font-size: 12px; color: #94A3B8; margin-top: 2px; }
.rc-section { font-size: 15px; font-weight: 600; margin: 4px 0 10px 0; }
.rc-section-sub { font-size: 12px; color: #94A3B8; margin-top: -8px; margin-bottom: 10px; }
.rc-muted { color: #94A3B8; font-size: 12px; }

.rc-pill {
  display: inline-flex; align-items: center; gap: 8px;
  border-radius: 999px; padding: 6px 14px; font-size: 12px; font-weight: 600;
  background: #131622; border: 1px solid #1E2235; color: #F8FAFC;
}
.rc-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.rc-badge {
  display: inline-block; padding: 3px 10px; border-radius: 999px;
  font-size: 11px; font-weight: 700; letter-spacing: .4px; text-transform: uppercase;
}

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] > div > div > div[data-testid="stVerticalBlock"] {
  gap: .6rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #131622;
  border: 1px solid #1E2235 !important;
  border-radius: 16px !important;
  padding: 6px 4px;
  box-shadow: 0 10px 30px rgba(0,0,0,.25);
}

.rc-strip {
  display: flex; flex-wrap: wrap; gap: 0;
  background: #131622; border: 1px solid #1E2235; border-radius: 16px;
  padding: 14px 6px; margin-bottom: 14px;
}
.rc-kpi { flex: 1 1 150px; padding: 4px 18px; border-right: 1px solid #1E2235; }
.rc-kpi:last-child { border-right: none; }
.rc-kpi-label { color: #94A3B8; font-size: 12px; font-weight: 500; }
.rc-kpi-value { font-size: 24px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.rc-kpi-sub { font-size: 11px; color: #94A3B8; margin-top: 2px; }
.rc-kpi-accent { color: #00F5D4; }

.rc-event { display: flex; gap: 10px; padding: 10px 12px; border-radius: 12px;
  background: #161A2B; border: 1px solid #1E2235; margin-bottom: 8px; }
.rc-event-title { font-size: 13px; font-weight: 600; }
.rc-event-meta { font-size: 11px; color: #94A3B8; margin-top: 2px; }

.rc-row { display: flex; align-items: center; justify-content: space-between;
  padding: 10px 12px; border-radius: 12px; background: #161A2B; border: 1px solid #1E2235; margin-bottom: 8px; }

.rc-alert { border-left: 3px solid; padding: 10px 14px; border-radius: 12px; background: #161A2B; margin-bottom: 10px; }

.rc-ring-label { text-align: center; color: #94A3B8; font-size: 12px; margin-top: -6px; }

/* ---------- buttons, inputs, tables ---------- */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #00F5D4 0%, #2DD4BF 100%) !important;
  color: #0B0D14 !important; border: none !important; font-weight: 700 !important;
  border-radius: 999px !important;
  box-shadow: 0 0 18px rgba(0,245,212,.35);
}
button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {
  background: #161A2B !important; color: #F8FAFC !important;
  border: 1px solid #1E2235 !important; border-radius: 999px !important;
}
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div, textarea {
  background: #0E1120 !important; border-color: #1E2235 !important; border-radius: 12px !important;
}
div[data-testid="stDataFrame"] { border: 1px solid #1E2235; border-radius: 12px; overflow: hidden; }
details { background: #131622 !important; border: 1px solid #1E2235 !important; border-radius: 12px !important; }
div[data-testid="stAlert"] { border-radius: 12px; }
</style>
"""


def inject_css() -> None:
    """Inject the global theme once per page run and register the Plotly template."""
    st.markdown(_CSS, unsafe_allow_html=True)
    register_plotly_theme()


def register_plotly_theme() -> None:
    """Make every Plotly figure use the dark control-room look by default."""
    template = go.layout.Template(
        layout=dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, Segoe UI, sans-serif", color=PALETTE["muted"], size=12),
            colorway=[
                PALETTE["cyan"],
                PALETTE["purple"],
                PALETTE["amber"],
                PALETTE["emerald"],
                PALETTE["crimson"],
            ],
            xaxis=dict(
                gridcolor=PALETTE["border"],
                zerolinecolor=PALETTE["border"],
                linecolor=PALETTE["border"],
            ),
            yaxis=dict(
                gridcolor=PALETTE["border"],
                zerolinecolor=PALETTE["border"],
                linecolor=PALETTE["border"],
            ),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=PALETTE["muted"])),
            hoverlabel=dict(
                bgcolor=PALETTE["panel"],
                font=dict(color=PALETTE["text"]),
                bordercolor=PALETTE["border"],
            ),
        )
    )
    pio.templates["recalibra"] = template
    pio.templates.default = "recalibra"


def badge(text: str, tone: str) -> str:
    """Coloured status pill as HTML."""
    color = TONE_COLOR.get(tone, PALETTE["muted"])
    return (
        f'<span class="rc-badge" style="color:{color};background:{color}1A;'
        f'border:1px solid {color}66">{text}</span>'
    )


def dot(tone: str) -> str:
    """Coloured status dot as HTML."""
    color = TONE_COLOR.get(tone, PALETTE["muted"])
    return f'<span class="rc-dot" style="background:{color};box-shadow:0 0 10px {color}"></span>'


def section(title: str, subtitle: str = "") -> None:
    """Section heading used inside cards and pages."""
    st.markdown(f'<div class="rc-section">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="rc-section-sub">{subtitle}</div>', unsafe_allow_html=True)
