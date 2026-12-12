"""Module 7 - Traffic Simulator: normal or drifted traffic, feedback, and the full self-healing story."""

from __future__ import annotations

import streamlit as st

from ui import api
from ui.components import fmt, require_dataset, retrain_job_ids, wait_for_job
from ui.theme import badge, section

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

with st.container(border=True):
    section(
        "Send traffic",
        "Requests go through the real champion, get logged, and can receive ground truth",
    )
    mode = st.segmented_control(
        "Traffic type", ["Normal", "Drifted"], default="Normal", key="sim_mode"
    )
    drifted = mode == "Drifted"
    c1, c2, c3 = st.columns(3)
    count = c1.slider("Requests", 20, 1000, 200, step=20)
    factor = c2.slider("Drift strength (×)", 1.0, 5.0, 2.5, step=0.5, disabled=not drifted)
    feedback = c3.slider("Ground-truth feedback", 0.0, 1.0, 0.5, step=0.1)
    concept = st.toggle(
        "Concept shift: drifted labels change too (real concept drift)",
        value=True,
        disabled=not drifted,
    )
    b1, b2 = st.columns(2)
    send = b1.button("Send traffic", type="primary", width="stretch")
    story = b2.button("Run the full self-healing story", width="stretch")

if send:
    try:
        result = api.post(
            "/simulator/traffic",
            json={
                "dataset_id": dataset_id,
                "n": count,
                "drifted": drifted,
                "drift_factor": factor,
                "feedback_rate": feedback,
            },
        )
        api.refresh()
        st.session_state["last_traffic"] = result
        st.toast(f"Sent {result['sent']} requests · {result['feedback_stored']} labeled", icon="⚡")
    except api.ApiError as exc:
        st.error(exc.detail)

if story:
    with st.status("Running the end-to-end story…", expanded=True) as status:
        try:
            st.write("1 · Healthy traffic (200 requests, 50% labeled)")
            api.post(
                "/simulator/traffic",
                json={"dataset_id": dataset_id, "n": 200, "drifted": False, "feedback_rate": 0.5},
            )
            api.post(f"/monitor/{dataset_id}/check")
            st.write("2 · Drifted traffic (300 requests, 60% labeled)")
            api.post(
                "/simulator/traffic",
                json={
                    "dataset_id": dataset_id,
                    "n": 300,
                    "drifted": True,
                    "drift_factor": 2.5,
                    "feedback_rate": 0.6,
                },
            )
            report = api.post(f"/monitor/{dataset_id}/check")
            st.write(f"   Health {fmt(report['health_score'], 1)} · status {report['status']}")
            st.write("3 · Retraining a challenger in the background")
            before = retrain_job_ids(dataset_id)
            api.post("/retrain", json={"dataset_id": dataset_id, "reason": "simulator story"})
            job = wait_for_job(dataset_id, before, timeout=600)
            if job is None:
                status.update(label="Retrain still running. See Alerts & Retrain.", state="running")
            elif job["status"] == "failed":
                status.update(label=f"Retrain failed: {job['error_message']}", state="error")
            else:
                st.write(f"   Decision: {job['decision']}. A human must approve promotion.")
                status.update(
                    label="Story complete. Approve the challenger in Alerts & Retrain.",
                    state="complete",
                )
            api.refresh()
        except api.ApiError as exc:
            status.update(label=f"Stopped: {exc.detail}", state="error")

last = st.session_state.get("last_traffic")
if last:
    with st.container(border=True):
        section("Last batch")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sent", last["sent"])
        c2.metric("Labeled", last["feedback_stored"])
        c3.metric("Champion", f"v{last['champion_version_id']}")
        c4.markdown(
            badge(
                "drifted" if last["drifted"] else "normal",
                "critical" if last["drifted"] else "healthy",
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Open **Live Monitor** to see health move, or **Explain a Prediction** with a sample request id:"
        )
        st.code(", ".join(last["sample_request_ids"]) or "—")
