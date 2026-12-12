"""Module 2 - Experiments & Leaderboard: configure and start training, compare versions."""

from __future__ import annotations

import streamlit as st

from ui import api
from ui.charts import leaderboard_bars
from ui.components import badge, fmt, require_dataset
from ui.theme import section

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

dataset, error = api.safe(api.cget, f"/datasets/{dataset_id}")
if error:
    st.error(error)
    st.stop()

task = dataset["task_type"]
algos = (
    ["logistic", "random_forest", "xgboost", "lightgbm"]
    if task == "classification"
    else ["ridge", "random_forest", "xgboost", "lightgbm"]
)

with st.container(border=True):
    section(
        "Training run", f"Task: {task}. Runs in the background; the leaderboard refreshes itself."
    )
    with st.form("train_form"):
        c1, c2, c3 = st.columns([3, 1.2, 1.2])
        models = c1.multiselect("Algorithms", algos, default=algos)
        cv_folds = c2.slider("CV folds", 2, 10, 5)
        tuning = c3.toggle("Optuna tuning", value=True)
        c4, c5 = st.columns(2)
        trials = c4.slider("Trials per algorithm", 5, 100, 30, disabled=not tuning)
        timeout = c5.slider("Timeout per algorithm (s)", 30, 900, 300, step=30, disabled=not tuning)
        go_button = st.form_submit_button("Start training run", type="primary")
    if go_button:
        if not models:
            st.error("Pick at least one algorithm.")
        else:
            body = {
                "dataset_id": dataset_id,
                "models": models,
                "cv_folds": cv_folds,
                "tuning_enabled": tuning,
            }
            if tuning:
                body.update({"trials": trials, "timeout_sec": timeout})
            try:
                api.post("/experiments", json=body)
                api.refresh()
                st.toast("Training queued", icon="🧪")
            except api.ApiError as exc:
                st.error(exc.detail)


@st.fragment(run_every="4s")
def live_board() -> None:
    """Auto-refreshing run status and leaderboard."""
    runs, _ = api.safe(api.cget, "/experiments", dataset_id=dataset_id)
    board, board_error = api.safe(api.cget, "/leaderboard", dataset_id=dataset_id)
    if runs:
        latest = runs[0]
        left, right = st.columns([3, 1])
        left.progress(float(latest["progress"]), text=f"Run #{latest['id']} · {latest['status']}")
        if latest["status"] == "failed":
            right.markdown(badge("failed", "critical"), unsafe_allow_html=True)
            st.error(latest.get("error_message") or "Run failed")
        elif latest["status"] == "done":
            right.markdown(badge("done", "healthy"), unsafe_allow_html=True)
    else:
        st.caption("No training runs yet for this dataset.")
    if board_error:
        st.error(board_error)
        return
    if not board:
        return
    metric = board[0]["metric_name"]
    lead_left, lead_right = st.columns([2.2, 1])
    with lead_left, st.container(border=True):
        section(
            "Champion vs challenger", f"Primary metric: {metric} (higher is better unless RMSE)"
        )
        st.plotly_chart(leaderboard_bars(board, metric), config={"displayModeBar": False})
    with lead_right:
        with st.container(border=True):
            champion = next((r for r in board if r["tag"] == "champion"), None)
            section("Current champion")
            if champion:
                st.metric(
                    champion["algo"],
                    fmt(champion["cv_mean"], 4),
                    delta=f"± {fmt(champion['cv_std'], 4)}",
                )
                st.caption(
                    f"Version {champion['version_id']} · p95-ready latency {fmt(champion['latency_ms'], 3, ' ms')}"
                )
            else:
                st.caption("No champion yet.")
    with st.container(border=True):
        section("Leaderboard")
        import pandas as pd

        frame = pd.DataFrame(board)[
            [
                "version_id",
                "algo",
                "tag",
                "cv_mean",
                "cv_std",
                "test_score",
                "latency_ms",
                "size_kb",
                "train_time_sec",
                "mlflow_run_id",
            ]
        ]
        st.dataframe(frame, hide_index=True)


live_board()
