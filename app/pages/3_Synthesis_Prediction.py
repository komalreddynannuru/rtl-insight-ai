"""Page 4: Engine 2 — RTL Synthesis Performance Prediction."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, get_synthesis_engine
from app.components.ui import inject_theme, plot_explanation_bar, render_hero, render_ood_banner
from backend.report_generation import build_json_bytes

st.set_page_config(page_title="Synthesis Prediction — RTL Insight AI", page_icon="⚡", layout="wide")
inject_theme()
render_hero(
    "Engine 2: Synthesis Performance Prediction",
    "Per-target ML estimates trained on CircuitNet 3.0 canonical unmutated designs with p10–p90 residual bands",
)

eng = get_synthesis_engine()
if not eng.is_available():
    st.error("**Model Not Available** — Engine 2 artifacts failed to load or are missing in `models/synthesis_prediction/`.")
    err_msg = eng.get_status().get("load_error")
    if err_msg:
        st.code(err_msg)
    st.stop()

active = get_active_analysis()
if not active or not active.get("ok"):
    st.info("No active design loaded. Upload an RTL file on **RTL Upload and Validation** first.")
    st.stop()

res = active["synthesis_result"]
st.caption(f"Active Design: **{active['design_name']}** | Engine Version: `{res.get('model_version', 'N/A')}`")

if res.get("status") == "parse_failed_not_predicted":
    st.error(res.get("message", "Parse failed."))
    st.stop()
if res.get("status") != "ok":
    st.error(f"Engine 2 unavailable: {res.get('message', res.get('status'))}")
    st.stop()

st.warning(f"**Technology & Limitation Disclosure:** {res.get('disclaimer')}")
render_ood_banner(res.get("ood"), "Engine 2 OOD Check")

preds = res.get("predictions") or {}
rows = []
for tgt, info in preds.items():
    iv = info.get("interval_p10_p90") or {}
    rows.append(
        {
            "Target": info["display_name"],
            "Key": tgt,
            "Predicted": info["predicted_value"],
            "p10 Lower": iv.get("lower"),
            "p90 Upper": iv.get("upper"),
            "Model": info.get("model_name"),
            "5-Fold CV R²": info.get("cv_r2"),
            "Unit / Status": info.get("unit"),
        }
    )

st.subheader("Predicted Synthesis Metrics (Dataset-Native Units)")
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# Explicitly disclose unsupported targets
unsup = res.get("unsupported_targets") or {}
if unsup:
    for ut, reason in unsup.items():
        st.info(f"**Unsupported target `{ut}`:** {reason}")

# Error-bar chart for selected target family
st.markdown("---")
st.subheader("Inspect Prediction Explanation & Residual Band")
if preds:
    chosen = st.selectbox(
        "Select target metric to inspect SHAP / feature contributions",
        options=list(preds.keys()),
        format_func=lambda k: f"{preds[k]['display_name']} ({preds[k]['predicted_value']})",
    )
    info = preds[chosen]
    iv = info["interval_p10_p90"]
    c1, c2 = st.columns([1, 1.8])
    with c1:
        val = float(info["predicted_value"])
        lo = float(iv["lower"])
        hi = float(iv["upper"])
        fig_iv = go.Figure(
            go.Scatter(
                x=[info["display_name"]],
                y=[val],
                mode="markers",
                marker=dict(size=14, color="#1b4965"),
                error_y=dict(type="data", symmetric=False, array=[hi - val], arrayminus=[val - lo], thickness=3, width=10, color="#2c7fb8"),
            )
        )
        fig_iv.update_layout(
            title=f"{info['display_name']} + p10–p90 Band",
            yaxis_title=info["unit"][:40],
            height=320,
            template="plotly_white",
        )
        st.plotly_chart(fig_iv, width="stretch")
        st.caption(iv.get("note", ""))
    with c2:
        fig_exp = plot_explanation_bar(info["explanation"], f"{info['display_name']} Contributions")
        if fig_exp:
            st.plotly_chart(fig_exp, width="stretch")
        st.caption(info["explanation"].get("disclaimer", ""))

st.download_button(
    "Download Synthesis Predictions (JSON)",
    data=build_json_bytes(res),
    file_name=f"{active['design_name']}_synthesis_report.json",
    mime="application/json",
)
