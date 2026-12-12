"""Shared layout pieces: top bar, metric strip, activity rail and small helpers."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import streamlit as st

from ui import api
from ui.theme import PALETTE, TONE_COLOR, badge, dot


def _datasets() -> list[dict[str, Any]]:
    data, _ = api.safe(api.cget, "/datasets")
    return data or []


def top_bar(title: str) -> int | None:
    """Header row: active module, dataset picker with search, and system status.

    Returns the selected dataset id (also stored in session state as ``dataset_id``).
    """
    left, picker, search, status = st.columns([3.0, 2.4, 2.2, 1.6], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="rc-title">{title}</div><div class="rc-sub">Recalibra · self-healing ML control room</div>',
            unsafe_allow_html=True,
        )
    query = search.text_input(
        "Search datasets",
        placeholder="Search datasets…",
        label_visibility="collapsed",
        key="dataset_search",
    )
    datasets = _datasets()
    filtered = [d for d in datasets if query.strip().lower() in d["name"].lower()]
    options = [d["id"] for d in filtered]
    names = {d["id"]: f"#{d['id']} · {d['name']} ({d['task_type']})" for d in filtered}
    with picker:
        choice = st.selectbox(
            "Dataset",
            options=options or [None],
            format_func=lambda value: names.get(value, "No dataset yet — upload one"),
            key="dataset_pick",
            label_visibility="collapsed",
        )
    with status:
        st.markdown(system_pill(), unsafe_allow_html=True)
    st.session_state["dataset_id"] = choice
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    return choice


def system_pill() -> str:
    """Green pill when the API and database answer, red otherwise."""
    status, error = api.safe(api.cget, "/system/status")
    if error or not status:
        return badge("API offline", "critical")
    db_ok = status.get("database") == "ok"
    tone = "healthy" if db_ok else "critical"
    label = "System online" if db_ok else "Database error"
    return f'<span class="rc-pill">{dot(tone)} {label}</span>'


def current_dataset_id() -> int | None:
    """Dataset chosen in the top bar (or the newest dataset when none is set)."""
    chosen = st.session_state.get("dataset_id")
    if chosen is not None:
        return int(chosen)
    datasets = _datasets()
    return int(datasets[0]["id"]) if datasets else None


def require_dataset() -> int | None:
    """Show a friendly hint and return None when no dataset exists yet."""
    dataset_id = current_dataset_id()
    if dataset_id is None:
        st.info("No dataset yet. Start with **Upload & Overview** to add a CSV or XLSX file.")
    return dataset_id


def metric_strip(items: list[tuple[str, str, str | None]]) -> None:
    """Horizontal KPI strip with thin separators, like the reference design."""
    cells = []
    for index, (label, value, sub) in enumerate(items):
        accent = " rc-kpi-accent" if index == 0 else ""
        sub_html = f'<div class="rc-kpi-sub">{sub}</div>' if sub else ""
        cells.append(
            f'<div class="rc-kpi"><div class="rc-kpi-label">{label}</div>'
            f'<div class="rc-kpi-value{accent}">{value}</div>{sub_html}</div>'
        )
    st.markdown(f'<div class="rc-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def fmt(value: Any, digits: int = 3, suffix: str = "") -> str:
    """Format a number for display; None becomes a dash."""
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}{suffix}"


def ago(timestamp: Any) -> str:
    """Relative time such as '5 min ago'."""
    if timestamp is None:
        return ""
    moment = pd.to_datetime(timestamp, utc=True)
    seconds = max(0, (datetime.now(UTC) - moment.to_pydatetime()).total_seconds())
    if seconds < 60:
        return f"{int(seconds)} s ago"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} d ago"


SEVERITY_TONE = {"critical": "critical", "warning": "warning", "success": "success", "info": "info"}


def event_rail(events: list[dict[str, Any]], limit: int = 12) -> None:
    """Live activity feed with coloured status dots."""
    if not events:
        st.caption("No activity yet. Train a model or send traffic to see events here.")
        return
    html = []
    for event in events[:limit]:
        tone = SEVERITY_TONE.get(event["severity"], "muted")
        html.append(
            f'<div class="rc-event">{dot(tone)}<div><div class="rc-event-title">{event["title"]}</div>'
            f'<div class="rc-event-meta">{event["kind"].upper()} · {ago(event["at"])}</div></div></div>'
        )
    st.markdown("".join(html), unsafe_allow_html=True)


def champion_rows(board: list[dict[str, Any]]) -> None:
    """Champion vs challenger status rows for the right rail."""
    if not board:
        st.caption("No models yet.")
        return
    for row in board[:6]:
        tag = row["tag"] or "archived"
        tone = {"champion": "healthy", "challenger": "violet"}.get(tag, "muted")
        st.markdown(
            f'<div class="rc-row"><div style="display:flex;gap:10px;align-items:center">{dot(tone)}'
            f'<div><div class="rc-event-title">{row["algo"]} · v{row["version_id"]}</div>'
            f'<div class="rc-event-meta">{row["metric_name"]} {fmt(row["cv_mean"])}</div></div></div>'
            f"{badge(tag, tone)}</div>",
            unsafe_allow_html=True,
        )


def alert_card(alert: dict[str, Any]) -> str:
    """HTML card for one alert with a severity colour bar."""
    color = TONE_COLOR.get(alert["severity"], PALETTE["muted"])
    return (
        f'<div class="rc-alert" style="border-left-color:{color}">'
        f"{badge(alert['severity'], alert['severity'])}"
        f'<div class="rc-event-title" style="margin-top:6px">{alert["title"]}</div>'
        f'<div class="rc-event-meta">{ago(alert["created_at"])} · alert #{alert["id"]}</div></div>'
    )


def wait_for_job(
    dataset_id: int, before_ids: set[int], timeout: float = 600.0
) -> dict[str, Any] | None:
    """Poll retrain history until a new job is done or failed. Returns the job or None."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs, _ = api.safe(api.get, "/retrain/jobs", dataset_id=dataset_id)
        for job in jobs or []:
            if job["id"] not in before_ids and job["status"] in {"done", "failed"}:
                return job
        time.sleep(2.0)
    return None


def retrain_job_ids(dataset_id: int) -> set[int]:
    """IDs of the retrain jobs that exist right now."""
    jobs, _ = api.safe(api.get, "/retrain/jobs", dataset_id=dataset_id)
    return {job["id"] for job in jobs or []}
