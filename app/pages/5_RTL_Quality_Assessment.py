"""Page 6: RTL Quality Assessment, Improvement Assistant & Risk Analysis."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis
from app.components.ui import inject_theme, render_hero

st.set_page_config(page_title="RTL Quality Assessment — RTL Insight AI", page_icon="✅", layout="wide")
inject_theme()
render_hero(
    "RTL Quality Assessment, Improvement Assistant & Risk Analysis",
    "Transparent rule-based indicators separated cleanly from ML uncertainty, plus non-destructive suggestions",
)

active = get_active_analysis()
if not active or not active.get("ok"):
    st.info("No active design loaded. Upload an RTL file on **RTL Upload and Validation** first.")
    st.stop()

qa = active["quality_result"]
ra = qa["risk_analysis"]

m1, m2, m3 = st.columns(3)
m1.metric("Overall Quality Category", qa["overall_category"])
m2.metric("Transparent Checklist Index", f"{qa['transparent_checklist_index']} / {qa['max_index']}")
m3.metric("Design-Review Priority", ra["review_priority"])

st.caption(qa["score_disclaimer"])
st.warning(f"**Risk Analysis Disclaimer:** {ra['disclaimer']}")

st.subheader("Individual Assessment Indicators (Rule-Based vs. ML Uncertainty)")
ind_df = pd.DataFrame(qa["indicators"])
st.dataframe(ind_df, width="stretch", hide_index=True)

fig = px.bar(
    ind_df,
    x="score",
    y="indicator",
    color="type",
    orientation="h",
    title="Indicator Score Breakdown (Points Earned)",
    template="plotly_white",
)
fig.update_layout(height=300, yaxis=dict(autorange="reversed"))
st.plotly_chart(fig, width="stretch")

st.subheader("Review-Priority Drivers")
for d in ra["drivers"]:
    st.markdown(f"- {d}")

with st.expander("View Transparent Scoring Methodology (Exact Rules & Weights)"):
    st.dataframe(pd.DataFrame(qa["methodology"]), width="stretch", hide_index=True)

st.markdown("---")
st.subheader("RTL Improvement Assistant (Rule-Based — Never Overwrites Uploaded RTL)")
suggestions = qa.get("improvement_suggestions") or []
if not suggestions:
    st.success("No rule-based improvement suggestions triggered within the supported subset.")
else:
    for i, s in enumerate(suggestions, 1):
        with st.expander(f"{i}. [{s['severity'].upper()}] {s['title']} (line {s.get('line') or 'N/A'})", expanded=(i <= 3)):
            st.caption(f"Source: `{s['source']}` | {s['verification_note']}")
            if s.get("original_snippet"):
                st.markdown("**Original Source Line:**")
                st.code(s["original_snippet"], language="verilog")
            st.markdown(f"**Potential Issue:** {s['explanation']}")
            st.markdown(f"**Suggested Consideration:** {s['suggestion']}")
            if s.get("illustrative_pattern"):
                st.markdown("**Illustrative Pattern (NOT auto-applied, NOT verified):**")
                st.code(s["illustrative_pattern"], language="verilog")
