"""Module 1 - Upload & Overview: upload data, see the profile, target and preview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import api
from ui.components import event_rail, fmt, metric_strip, require_dataset
from ui.theme import section

st.markdown("##### Upload a dataset")
left, right = st.columns([3, 1.3], gap="large")

with left, st.container(border=True):
    section("New dataset", "CSV or XLSX. Validated, profiled and turned into a drift baseline.")
    with st.form("upload_form", clear_on_submit=False):
        upload = st.file_uploader("File", type=["csv", "xlsx"], label_visibility="collapsed")
        c1, c2, c3 = st.columns([2, 2, 1.4])
        name = c1.text_input("Dataset name", placeholder="e.g. telco_churn")
        target = c2.text_input("Target column", placeholder="e.g. churn")
        task = c3.selectbox("Task", ["auto", "classification", "regression"])
        submitted = st.form_submit_button("Upload & validate", type="primary")
    if submitted:
        if upload is None or not name.strip() or not target.strip():
            st.error("Choose a file and fill in the dataset name and target column.")
        else:
            data = {"name": name.strip(), "target": target.strip()}
            if task != "auto":
                data["task_type"] = task
            files = {
                "file": (
                    upload.name,
                    upload.getvalue(),
                    upload.type or "application/octet-stream",
                )
            }
            try:
                created = api.post("/datasets", files=files, data=data)
                api.refresh()
                st.session_state["dataset_id"] = created["id"]
                st.toast(f"Dataset #{created['id']} is ready", icon="✅")
                st.rerun()
            except api.ApiError as exc:
                st.error(f"Upload rejected: {exc.detail}")
            except Exception as exc:  # network or unexpected
                st.error(f"Upload failed: {exc}")

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

dataset, error = api.safe(api.cget, f"/datasets/{dataset_id}")
if error:
    st.error(error)
    st.stop()

profile = dataset.get("profile", {})
summary = profile.get("target_summary", {})
if dataset["task_type"] == "classification":
    classes = summary.get("classes", {})
    target_text = f"{len(classes)} classes"
else:
    target_text = f"mean {fmt(summary.get('mean'), 2)}"

with left:
    metric_strip(
        [
            ("Rows", f"{dataset['rows']:,}", f"{profile.get('duplicate_rows', 0)} duplicates"),
            ("Columns", str(dataset["cols"]), f"{len(profile.get('columns', []))} profiled"),
            ("Task", dataset["task_type"].title(), "detected at upload"),
            ("Target", dataset["target"], target_text),
            (
                "Encoding",
                str(profile.get("encoding", "—")),
                f"delimiter {profile.get('delimiter', '—')}",
            ),
        ]
    )

    for warning in profile.get("warnings", []):
        st.warning(warning, icon="⚠️")

    tabs = st.tabs(["Column profile", "Data preview", "Target distribution"])
    with tabs[0]:
        columns = pd.DataFrame(profile.get("columns", []))
        if not columns.empty:
            columns = columns[["name", "kind", "missing_pct", "n_unique", "sample"]]
            columns["sample"] = columns["sample"].apply(lambda values: ", ".join(values))
            st.dataframe(columns, hide_index=True, height=360)
    with tabs[1]:
        preview, preview_error = api.safe(api.cget, f"/datasets/{dataset_id}/preview", rows=50)
        if preview_error:
            st.error(preview_error)
        else:
            st.dataframe(pd.DataFrame(preview["rows"]), hide_index=True, height=380)
    with tabs[2]:
        if dataset["task_type"] == "classification":
            from ui.charts import donut

            classes = summary.get("classes", {})
            fig = donut(
                list(classes),
                list(classes.values()),
                ["#00F5D4", "#7C3AED", "#F59E0B", "#10B981", "#EF4444", "#A855F7"],
                f"{sum(classes.values()):,}",
                height=280,
            )
            st.plotly_chart(fig, config={"displayModeBar": False})
        else:
            st.json(summary)

with right:
    with st.container(border=True):
        section("Recent activity", "Latest events for this dataset")
        events, _ = api.safe(api.cget, f"/monitor/{dataset_id}/events", limit=8)
        event_rail(events or [])
    with st.container(border=True):
        section("Next steps")
        st.markdown(
            "1. Train candidates in **Experiments**\n"
            "2. Inspect the winner in **Model Detail**\n"
            "3. Send traffic in **Traffic Simulator**\n"
            "4. Watch drift in **Live Monitor**"
        )
