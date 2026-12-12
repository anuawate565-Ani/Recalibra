"""Module 4 - Live Monitor: health gauge, penalties, trend, per-feature PSI and the live rail."""

from __future__ import annotations

import streamlit as st

from ui import api, charts
from ui.components import champion_rows, event_rail, fmt, metric_strip, require_dataset
from ui.theme import badge, section

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

head_left, head_right = st.columns([3, 1.4], vertical_alignment="center")
with head_left:
    st.markdown("##### Model health, drift and live events")
with head_right:
    if st.button("Run drift check now", type="primary", width="stretch"):
        try:
            api.post(f"/monitor/{dataset_id}/check")
            api.refresh()
            st.toast("Drift check finished", icon="📡")
        except api.ApiError as exc:
            st.error(exc.detail)

summary, error = api.safe(api.cget, f"/monitor/{dataset_id}/summary")
if error:
    st.error(error)
    st.stop()
reports, _ = api.safe(api.cget, f"/monitor/{dataset_id}/reports", limit=200)
events, _ = api.safe(api.cget, f"/monitor/{dataset_id}/events", limit=30)
board, _ = api.safe(api.cget, "/leaderboard", dataset_id=dataset_id)
reports = reports or []
latest = reports[-1] if reports else None

main, rail = st.columns([3.3, 1.1], gap="large")

with main:
    champion_label = (
        f"{summary['champion_algo']} · v{summary['champion_version_id']}"
        if summary["champion_version_id"]
        else "none"
    )
    metric_strip(
        [
            ("Datasets", str(summary["datasets_total"]), "in the registry"),
            ("Training runs", str(summary["experiments_total"]), "for this dataset"),
            ("Max PSI", fmt(summary["max_psi"], 3), "warn 0.10 · critical 0.25"),
            ("Latency p95", fmt(summary["latency_p95_ms"], 2, " ms"), "last 500 requests"),
            ("Active champion", champion_label, f"{summary['predictions_total']:,} predictions"),
        ]
    )

    if latest is None:
        st.info(
            "No drift checks yet. Send traffic in the Traffic Simulator, then press *Run drift check now*."
        )
    else:
        with st.container(border=True):
            top_left, top_right = st.columns([3, 1])
            with top_left:
                section(
                    "Model health trend",
                    "Health score from every drift check (0–100, higher is better)",
                )
            with top_right:
                st.markdown(
                    f"<div style='text-align:right'>{badge(latest['status'], latest['status'])}</div>",
                    unsafe_allow_html=True,
                )
            st.plotly_chart(charts.health_trend(reports), config={"displayModeBar": False})

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1, st.container(border=True):
            section("Health score", "Penalty weights 0.4 data · 0.2 prediction · 0.4 performance")
            st.plotly_chart(charts.gauge(latest["health_score"]), config={"displayModeBar": False})
        with c2:
            with st.container(border=True):
                section("Penalty breakdown", "0 = no drift, 100 = threshold crossed")
                st.plotly_chart(
                    charts.penalty_bars(
                        latest["data_penalty"], latest["pred_penalty"], latest["perf_penalty"]
                    ),
                    config={"displayModeBar": False},
                )
                weights = latest["details"].get("effective_weights", {})
                if weights:
                    st.caption(
                        f"Weights used: data {weights['data']:.2f} · prediction {weights['prediction']:.2f} · performance {weights['performance']:.2f}"
                    )
        with c3, st.container(border=True):
            section("Feature drift summary", "Retrain gate readiness from labeled feedback")
            drifted = [k for k, v in latest["psi"].items() if v is not None and v > 0.25]
            st.metric("Features over 0.25 PSI", str(len(drifted)))
            trend = [r["health_score"] for r in reports[-20:]]
            st.plotly_chart(charts.sparkline(trend), config={"displayModeBar": False})
            readiness = min(1.0, (latest["n_labeled"] or 0) / 50.0)
            st.plotly_chart(
                charts.ring_progress(readiness, "gate ready"), config={"displayModeBar": False}
            )
            st.caption(f"{latest['n_labeled']} labeled predictions · retrain gate needs 50")

        with st.container(border=True):
            section(
                "Per-feature PSI",
                "Bars cross the amber line at 0.10 (warning) and red at 0.25 (critical)",
            )
            st.plotly_chart(charts.psi_bars(latest["psi"]), config={"displayModeBar": False})
            notes = latest["details"].get("notes", [])
            for note in notes[:4]:
                st.caption(f"ⓘ {note}")

with rail:
    with st.container(border=True):
        section("Live activity", "Alerts, checks, retrains and training")
        event_rail(events or [], limit=14)
    with st.container(border=True):
        section("Champion vs challenger")
        champion_rows(board or [])
    with st.container(border=True):
        section("Quick actions")
        st.caption("Send traffic or retrain from the Traffic Simulator and Alerts & Retrain pages.")
        if latest and latest["status"] == "critical":
            st.markdown(badge("retrain recommended", "critical"), unsafe_allow_html=True)
        elif latest:
            st.markdown(badge("no retrain needed", "healthy"), unsafe_allow_html=True)
        st.markdown(
            f"<div class='rc-muted' style='margin-top:8px'>Dedupe window 24 h · alerts open: {summary['open_alerts']}</div>",
            unsafe_allow_html=True,
        )
