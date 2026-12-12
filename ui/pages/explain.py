"""Module 6 - Explain a Prediction: pick a request, read the summary, see the SHAP waterfall."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import api, charts
from ui.components import fmt, require_dataset
from ui.theme import badge, section

dataset_id = require_dataset()
if dataset_id is None:
    st.stop()

recent, error = api.safe(api.cget, "/predictions/recent", dataset_id=dataset_id, limit=50)
if error:
    st.error(error)
    st.stop()

with st.container(border=True):
    section("Choose a prediction", "Pick a recent request or paste any request id")
    c1, c2 = st.columns([3, 1])
    labels = {
        r[
            "request_id"
        ]: f"{r['request_id'][:10]}… · prediction {r['prediction']:.0f} · {pd.to_datetime(r['created_at']).strftime('%H:%M:%S')}"
        for r in (recent or [])
    }
    picked = c1.selectbox(
        "Recent predictions",
        options=list(labels) or [""],
        format_func=lambda k: labels.get(k, "none yet"),
    )
    manual = c1.text_input(
        "…or paste a request id", value="", placeholder="32-character request id"
    )
    top_k = c2.slider("Features to show", 3, 15, 8)
    run = c2.button("Explain prediction", type="primary", width="stretch")

target_id = manual.strip() or picked
if not target_id:
    st.info("Send a prediction first (Traffic Simulator or /predict) to explain it here.")
    st.stop()

explanation, error = api.safe(api.cget, f"/explain/{target_id}", top_k=top_k)
if error:
    st.error(error)
    st.stop()

left, right = st.columns([1.1, 1], gap="large")
with left:
    with st.container(border=True):
        section("Plain-English summary")
        verdict = str(explanation["prediction"])
        tone = "healthy" if verdict in {"1", "1.0"} else "info"
        st.markdown(
            f"Prediction {badge(verdict, tone)}  ·  probability **{fmt(explanation['probability'], 3)}**  ·  method `{explanation['method']}`",
            unsafe_allow_html=True,
        )
        st.markdown("\n".join(f"- {line}" for line in explanation["summary"]))
        st.caption(
            "Positive values push the score up, negative values push it down. Classification uses log-odds."
        )
        for warning in explanation.get("warnings", []):
            st.caption(f"ⓘ {warning}")
    with st.container(border=True):
        section("Contributions", "Largest first")
        frame = pd.DataFrame(explanation["contributions"])[["label", "value", "contribution"]]
        st.dataframe(frame, hide_index=True)
with right, st.container(border=True):
    section("SHAP waterfall", "How the base value becomes the model output")
    fig = charts.shap_waterfall(
        explanation["base_value"], explanation["contributions"], explanation["output_value"]
    )
    st.plotly_chart(fig, config={"displayModeBar": False})
