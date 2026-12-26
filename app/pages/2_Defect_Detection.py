"""Page 3: Engine 1 — RTL Defect Detection."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, get_defect_engine
from app.components.ui import inject_theme, plot_explanation_bar, render_hero, render_ood_banner
from backend.report_generation import build_json_bytes, build_single_analysis_csv_bytes

st.set_page_config(page_title="Defect Detection — RTL Insight AI", page_icon="🛡️", layout="wide")
inject_theme()
render_hero(
    "Engine 1: RTL Defect Detection",
    "Synthetic-mutation similarity analysis, heuristic suspicious patterns, SHAP explainability & OOD checks",
)

eng = get_defect_engine()
if not eng.is_available():
    st.error("**Model Not Available** — Engine 1 artifacts failed to load or are missing in `models/defect_detection/`.")
    err_msg = eng.get_status().get("load_error")
    if err_msg:
        st.code(err_msg)
    st.stop()

active = get_active_analysis()
if not active or not active.get("ok"):
    st.info("No active design loaded. Upload an RTL file on **RTL Upload and Validation** first.")
    st.stop()

res = active["defect_result"]
st.caption(f"Active Design: **{active['design_name']}** | Engine Version: `{res.get('model_version', 'N/A')}`")

if res.get("status") == "parse_failed_not_defect_scored":
    st.error(res.get("message", "Parse failed."))
    st.stop()
if res.get("status") != "ok":
    st.error(f"Engine 1 unavailable: {res.get('message', res.get('status'))}")
    st.stop()

st.warning(f"**Important Disclosure:** {res.get('disclaimer')}")

col1, col2 = st.columns(2)
bp = res.get("binary_prediction")
if bp:
    with col1:
        st.subheader("Binary Pattern Similarity")
        st.metric("Predicted Class", bp["label"], help="Similarity to VeriBugBench v1.0 synthetic mutations vs. clean baselines")
        st.caption(f"Model: `{bp['model_name']}` | Raw score: `{bp['raw_mutant_score']}` *(uncalibrated — 26.7:1 imbalance)*")
        st.info(bp["uncertainty_note"])
        render_ood_banner(bp.get("ood"), "Engine 1 OOD Check")

fp = res.get("fault_family_prediction")
if fp:
    with col2:
        st.subheader("Grouped Fault-Family Scores (6 Classes)")
        st.metric("Top Relative Family", fp["predicted_family"])
        scores = fp.get("class_scores") or {}
        if scores:
            sdf = pd.DataFrame([{"Fault Family": k, "Relative Score": v} for k, v in scores.items()])
            fig = px.bar(sdf, x="Relative Score", y="Fault Family", orientation="h", color="Relative Score", color_continuous_scale="Blues")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=20), template="plotly_white", yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch")
        st.caption(fp["uncertainty_note"])

# Explanations
st.markdown("---")
st.subheader("Explainable AI (SHAP / Fallback Feature Contributions)")
ec1, ec2 = st.columns(2)
if bp and bp.get("explanation"):
    with ec1:
        fig_b = plot_explanation_bar(bp["explanation"], "Binary Model Contributions")
        if fig_b:
            st.plotly_chart(fig_b, width="stretch")
if fp and fp.get("explanation"):
    with ec2:
        fig_m = plot_explanation_bar(fp["explanation"], "Fault-Family Contributions")
        if fig_m:
            st.plotly_chart(fig_m, width="stretch")
st.caption("Feature importance and SHAP values describe **model behavior**, not causation or confirmed hardware defects.")

# Heuristic suspicious patterns
st.markdown("---")
st.subheader("Rule-Based Suspicious Coding Patterns (NOT ML / NOT Confirmed Bugs)")
pats = active["parse_result"].get("suspicious_patterns") or []
if pats:
    st.dataframe(pd.DataFrame(pats)[["line", "severity", "pattern", "snippet", "message"]], width="stretch", hide_index=True)
else:
    st.success("No heuristic suspicious coding patterns flagged within the supported subset.")

# Downloads
st.markdown("---")
d1, d2 = st.columns(2)
with d1:
    st.download_button(
        "Download Defect Analysis (JSON)",
        data=build_json_bytes(res),
        file_name=f"{active['design_name']}_defect_report.json",
        mime="application/json",
    )
with d2:
    st.download_button(
        "Download Combined Summary (CSV)",
        data=build_single_analysis_csv_bytes(active["design_name"], active["parse_result"], res, active["synthesis_result"], active["quality_result"]),
        file_name=f"{active['design_name']}_summary.csv",
        mime="text/csv",
    )
