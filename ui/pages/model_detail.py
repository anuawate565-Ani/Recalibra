"""Module 3 - Model Detail: KPIs, lineage, hyper-parameters and feature importance."""

from __future__ import annotations

import streamlit as st

from ui import api
from ui.charts import importance_bars
from ui.components import fmt, metric_strip, require_dataset
from ui.theme import section

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

board, error = api.safe(api.cget, "/leaderboard", dataset_id=dataset_id)
if error:
    st.error(error)
    st.stop()
if not board:
    st.info("Train this dataset first in **Experiments & Leaderboard**.")
    st.stop()

options = {
    r["version_id"]: f"{r['algo']} · {r['tag'] or 'archived'} · v{r['version_id']}" for r in board
}
default_index = next((i for i, r in enumerate(board) if r["tag"] == "champion"), 0)
chosen = st.selectbox("Model version", list(options), index=default_index, format_func=options.get)

detail, error = api.safe(api.cget, f"/models/{chosen}")
if error:
    st.error(error)
    st.stop()

version = detail["version"]
metric_name = version["metric_name"]
metric_strip(
    [
        (f"Test {metric_name}", fmt(version["test_score"], 4), "holdout (never trained on)"),
        ("CV mean", fmt(version["cv_mean"], 4), f"± {fmt(version['cv_std'], 4)}"),
        (
            "p95 latency",
            fmt(detail.get("latency_p95_ms"), 2, " ms"),
            f"mean {fmt(version['latency_ms'], 2, ' ms')}",
        ),
        ("Model size", fmt(version["size_kb"], 1, " KB"), "serialized pipeline"),
        ("Train time", fmt(version["train_time_sec"], 1, " s"), f"algo {version['algo']}"),
    ]
)

left, right = st.columns([1.1, 1], gap="large")
with left, st.container(border=True):
    section(
        "Feature importance",
        "Share of model importance per raw feature (one-hot columns summed back)",
    )
    st.plotly_chart(importance_bars(detail["feature_importance"]), config={"displayModeBar": False})
with right:
    with st.container(border=True):
        section("Hyper-parameters")
        st.json(detail["params"] or {"note": "defaults"}, expanded=True)
    with st.container(border=True):
        section("Validation and test metrics")
        metrics = detail.get("metrics", {})
        rows = []
        for split in ("val", "test", "holdout"):
            for key, value in (metrics.get(split) or {}).items():
                rows.append({"split": split, "metric": key, "value": round(float(value), 5)})
        if rows:
            import pandas as pd

            st.dataframe(pd.DataFrame(rows), hide_index=True, height=260)
        else:
            st.caption("No stored metrics for this version.")

with st.container(border=True):
    section(
        "Lineage",
        "Where this model came from: dataset hash, features, dropped columns, split, git commit",
    )
    lineage = detail.get("lineage", {})
    st.json(lineage, expanded=False)
