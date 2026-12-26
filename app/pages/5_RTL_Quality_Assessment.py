"""Page 6: RTL Quality Scorecard, Improvement Assistant & Review Priority."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, render_sidebar_status
from app.components.ui import inject_theme, render_empty_design_prompt, render_hero

st.set_page_config(page_title="Quality & Improvements — RTL Insight AI", page_icon="✅", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "RTL Quality Scorecard & Improvement Assistant",
    "Understand your design's overall readiness, review priorities, and practical line-by-line suggestions.",
)

active = get_active_analysis()
if not active or not active.get("ok"):
    render_empty_design_prompt("Select a design to view its quality scorecard and coding improvement hints.")
    st.stop()

qa = active["quality_result"]
ra = qa["risk_analysis"]
score = int(qa["transparent_checklist_index"])

m1, m2, m3 = st.columns(3)
m1.metric("Overall Quality", qa["overall_category"])
m2.metric("Checklist Score", f"{score} / {qa['max_index']}")
m3.metric("Review Priority", ra["review_priority"])

st.progress(min(100, max(0, score)) / 100.0)

# Score Breakdown
st.subheader("Quality Breakdown")
ind_df = pd.DataFrame(qa["indicators"]).rename(
    columns={
        "indicator": "Check Area",
        "type": "Method",
        "value": "Measured Value",
        "score": "Points",
        "max_score": "Max",
        "note": "Notes",
    }
)
ind_df["Method"] = ind_df["Method"].replace({"rule_based": "Rule-Based", "ml_uncertainty": "Training Match"})

c_tbl, c_fig = st.columns([1.3, 1])
with c_tbl:
    st.dataframe(ind_df, width="stretch", hide_index=True)
with c_fig:
    fig = px.bar(
        ind_df,
        x="Points",
        y="Check Area",
        color="Method",
        orientation="h",
        title="Points Earned per Area",
        template="plotly_white",
        color_discrete_map={"Rule-Based": "#1b4965", "Training Match": "#0d9488"},
    )
    fig.update_layout(height=280, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=20))
    st.plotly_chart(fig, width="stretch")

# Review Priority Drivers
st.subheader("Why This Review Priority Was Assigned")
for d in ra["drivers"]:
    st.markdown(f"- {d}")

# Improvement Assistant
st.markdown("---")
st.subheader("RTL Improvement Assistant")
st.caption("Suggestions are advisory rule-based hints only — your original uploaded code is never modified.")

suggestions = qa.get("improvement_suggestions") or []
if not suggestions:
    st.success("Looks great! No rule-based coding improvements were triggered in this file.")
else:
    for i, s in enumerate(suggestions, 1):
        loc = f"Line {s['line']}" if s.get("line") else "File-level"
        with st.expander(f"{i}. {s['title']} ({loc})", expanded=(i <= 3)):
            st.markdown(f"**Why this matters:** {s['explanation']}")
            st.markdown(f"**Recommended check:** {s['suggestion']}")
            if s.get("original_snippet") and s.get("illustrative_pattern"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Your Code Line**")
                    st.code(s["original_snippet"], language="verilog")
                with col_b:
                    st.markdown("**Illustrative Pattern (Unverified)**")
                    st.code(s["illustrative_pattern"], language="verilog")
            elif s.get("original_snippet"):
                st.code(s["original_snippet"], language="verilog")
            st.caption(s["verification_note"])

with st.expander("How the Checklist Score & Review Priority Are Calculated"):
    st.markdown(f"- {qa['score_disclaimer']}")
    st.markdown(f"- {ra['disclaimer']}")
    st.dataframe(pd.DataFrame(qa["methodology"]), width="stretch", hide_index=True)
