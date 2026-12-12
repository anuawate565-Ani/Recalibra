"""Module 5 - Alerts & Retrain: alerts, retrain trigger, human approval and rollback."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import api
from ui.components import alert_card, fmt, require_dataset, retrain_job_ids, wait_for_job
from ui.theme import badge, section

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

alerts, error = api.safe(api.cget, "/alerts", dataset_id=dataset_id, open_only=True)
jobs, job_error = api.safe(api.cget, "/retrain/jobs", dataset_id=dataset_id)
if error or job_error:
    st.error(error or job_error)
    st.stop()
jobs = jobs or []
latest_job = jobs[0] if jobs else None
pending = next((j for j in jobs if j["decision"] == "pending_confirmation"), None)

left, right = st.columns([1.2, 1], gap="large")

with left:
    with st.container(border=True):
        section("Active alerts", f"{len(alerts or [])} open · duplicates suppressed for 24 h")
        if not alerts:
            st.success("No open alerts. Everything looks healthy.")
        for alert in alerts or []:
            st.markdown(alert_card(alert), unsafe_allow_html=True)
            if st.button("Resolve", key=f"resolve_{alert['id']}"):
                try:
                    api.post(f"/alerts/{alert['id']}/resolve")
                    api.refresh()
                    st.rerun()
                except api.ApiError as exc:
                    st.error(exc.detail)

    with st.container(border=True):
        section("Retrain history", "Every challenger the system or a human started")
        if jobs:
            frame = pd.DataFrame(
                [
                    {
                        "job": j["id"],
                        "status": j["status"],
                        "decision": j["decision"] or "—",
                        "champion": j["champion_version"],
                        "challenger": j["challenger_version"],
                        "reason": j["reason"],
                        "error": j["error_message"] or "",
                    }
                    for j in jobs
                ]
            )
            st.dataframe(frame, hide_index=True, height=260)
        else:
            st.caption("No retrain jobs yet.")

with right:
    with st.container(border=True):
        section(
            "Manual retrain",
            "Trains a challenger from the champion's algorithm. It never promotes by itself.",
        )
        reason = st.text_input("Reason", value="manual retrain", max_chars=120)
        if st.button("Trigger retrain", type="primary", width="stretch"):
            before = retrain_job_ids(dataset_id)
            try:
                api.post("/retrain", json={"dataset_id": dataset_id, "reason": reason})
                with st.status("Retraining challenger…", expanded=True) as status:
                    job = wait_for_job(dataset_id, before, timeout=600)
                    if job is None:
                        status.update(
                            label="Still running. Check the history table later.", state="running"
                        )
                    elif job["status"] == "failed":
                        status.update(
                            label=f"Retrain failed: {job['error_message']}", state="error"
                        )
                    else:
                        status.update(
                            label=f"Retrain finished · decision {job['decision']}", state="complete"
                        )
                api.refresh()
                st.rerun()
            except api.ApiError as exc:
                st.error(exc.detail)

    with st.container(border=True):
        section(
            "Human approval",
            "Challenger vs champion on the same holdout. Explicit confirmation required.",
        )
        if pending is None:
            if latest_job and latest_job["status"] == "failed":
                st.warning(f"Last retrain failed: {latest_job['error_message']}")
            elif latest_job and latest_job["decision"] == "rejected":
                st.warning("The last challenger did not pass the promotion gates.")
                report = latest_job.get("report") or {}
                for reason_text in report.get("gates", {}).get("reasons", []):
                    st.caption(f"• {reason_text}")
            else:
                st.caption("No challenger is waiting for approval.")
        else:
            report = pending.get("report") or {}
            champ = report.get("champion", {})
            chall = report.get("challenger", {})
            c1, c2 = st.columns(2)
            c1.metric("Champion holdout", fmt(champ.get("holdout_metric"), 4))
            c2.metric(
                "Challenger holdout",
                fmt(chall.get("holdout_metric"), 4),
                delta=fmt(report.get("gates", {}).get("improvement"), 4),
            )
            st.markdown(
                badge("gates passed", "healthy")
                + " "
                + badge(f"holdout {report.get('holdout_rows', '?')} rows", "info"),
                unsafe_allow_html=True,
            )
            st.caption(
                f"Challenger p95 {fmt(chall.get('p95_latency_ms'), 2, ' ms')} · size {fmt(chall.get('size_mb'), 3, ' MB')}"
            )
            confirmed = st.checkbox(
                "I reviewed the holdout comparison and approve this challenger", key="approve_check"
            )
            if st.button(
                "Approve & promote challenger",
                type="primary",
                disabled=not confirmed,
                width="stretch",
            ):
                try:
                    api.post(
                        f"/models/{pending['challenger_version']}/promote", json={"confirm": True}
                    )
                    api.refresh()
                    st.toast("Challenger promoted to champion", icon="🚀")
                    st.rerun()
                except api.ApiError as exc:
                    st.error(exc.detail)

    with st.container(border=True):
        section("Rollback", "Restore the previously superseded champion in one step")
        undo = st.checkbox("I understand this changes the live champion", key="rollback_check")
        if st.button("Rollback to previous champion", disabled=not undo, width="stretch"):
            try:
                result = api.post(f"/datasets/{dataset_id}/rollback")
                api.refresh()
                st.success(f"Restored model version {result['restored_version_id']}")
            except api.ApiError as exc:
                st.error(exc.detail)
