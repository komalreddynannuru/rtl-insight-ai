"""Page 3: Code Health & Pattern Review (Engine 1 — Beginner-Friendly)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, get_defect_engine, render_sidebar_status
from app.components.ui import (
    inject_theme,
    plot_explanation_bar,
    render_empty_design_prompt,
    render_familiarity_badge,
    render_hero,
)
from backend.report_generation import build_json_bytes, build_single_analysis_csv_bytes

FRIENDLY_FAMILY_NAMES = {
    "expression": "Expression & Operator Logic",
    "statement_branch": "Control Flow & Branching",
    "pointer_index": "Signal Indexing & Pointers",
    "clock_edge": "Clock & Sensitivity Edges",
    "partselect_slice": "Bit-Slices & Part-Selects",
    "assign_io": "Assignments & Port Mapping",
}

st.set_page_config(page_title="Code Health & Patterns — RTL Insight AI", page_icon="🛡️", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Code Health & Pattern Review",
    "Spot common RTL coding pitfalls with line-level rule checks and AI-driven structural pattern insights.",
)

eng = get_defect_engine()
if not eng.is_available():
    st.info("**Defect pattern engine is currently unavailable in this environment.** Rule-based checks are still active on the Upload & Quality pages.")
    err_msg = eng.get_status().get("load_error")
    if err_msg:
        with st.expander("Technical Details"):
            st.code(err_msg)
    st.stop()

active = get_active_analysis()
if not active or not active.get("ok"):
    render_empty_design_prompt("Select a design to review coding patterns and defect similarity.")
    st.stop()

res = active["defect_result"]
st.caption(f"Reviewing **{active['design_name']}**")

if res.get("status") == "parse_failed_not_defect_scored":
    st.warning(
        "**Syntax check did not pass:** Fix the syntax errors listed on **Upload & Analyze** first. "
        "Syntax issues are kept separate from logical defect analysis."
    )
    st.stop()
if res.get("status") != "ok":
    st.info(f"Pattern analysis unavailable: {res.get('message', res.get('status'))}")
    st.stop()

# 1. Rule-Based Coding Hints First (Most Actionable for Any User)
st.subheader("Rule-Based Code Review Hints")
pats = active["parse_result"].get("suspicious_patterns") or []
if pats:
    pdf = pd.DataFrame(pats)[["line", "severity", "snippet", "message"]].rename(
        columns={"line": "Line", "severity": "Priority", "snippet": "Code Line", "message": "Explanation"}
    )
    st.dataframe(pdf, width="stretch", hide_index=True)
else:
    st.success("No rule-based coding pitfalls were flagged in this design.")

st.markdown("---")

# 2. AI Pattern Similarity & Fault-Family Breakdown
st.subheader("AI Pattern Analysis (Advisory)")
col1, col2 = st.columns(2)
bp = res.get("binary_prediction")
if bp:
    with col1:
        friendly_lbl = (
            "Review-Worthy Pattern Match" if bp["predicted_class"] == 1 else "Clean Baseline Match"
        )
        st.metric("Pattern Profile", friendly_lbl)
        render_familiarity_badge(bp.get("ood"), "Pattern Training Match")

fp = res.get("fault_family_prediction")
if fp:
    with col2:
        top_fam = FRIENDLY_FAMILY_NAMES.get(fp["predicted_family"], fp["predicted_family"])
        st.metric("Closest Pattern Category", top_fam)
        scores = fp.get("class_scores") or {}
        if scores:
            sdf = pd.DataFrame(
                [
                    {
                        "Category": FRIENDLY_FAMILY_NAMES.get(k, k),
                        "Relative Affinity": round(v * 100, 1),
                    }
                    for k, v in scores.items()
                ]
            )
            fig = px.bar(
                sdf,
                x="Relative Affinity",
                y="Category",
                orientation="h",
                color="Relative Affinity",
                color_continuous_scale="Teal",
            )
            fig.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=15, b=20),
                template="plotly_white",
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed"),
                xaxis_title="Relative Category Affinity (%)",
            )
            st.plotly_chart(fig, width="stretch")

# 3. Feature Explanations
st.markdown("---")
st.subheader("What Structural Traits Influenced the Model?")
ec1, ec2 = st.columns(2)
if bp and bp.get("explanation"):
    with ec1:
        fig_b = plot_explanation_bar(bp["explanation"], "Key Traits — Pattern Profile")
        if fig_b:
            st.plotly_chart(fig_b, width="stretch")
if fp and fp.get("explanation"):
    with ec2:
        fig_m = plot_explanation_bar(fp["explanation"], "Key Traits — Category Selection")
        if fig_m:
            st.plotly_chart(fig_m, width="stretch")

with st.expander("How to Interpret These Results (Scope & Methodology)"):
    st.markdown(
        f"""
        - **Advisory Only:** {res.get('disclaimer')}
        - **Model Behavior vs. Proof:** Feature contribution charts show which RTL characteristics influenced the model; they do not prove a hardware bug exists.
        - **Model Reference:** Binary model `{bp.get('model_name') if bp else 'N/A'}` • Category model `{fp.get('model_name') if fp else 'N/A'}` (version `{res.get('model_version', 'N/A')}`).
        """
    )

# Downloads
d1, d2 = st.columns(2)
with d1:
    st.download_button(
        "Download Pattern Report (JSON)",
        data=build_json_bytes(res),
        file_name=f"{active['design_name']}_defect_report.json",
        mime="application/json",
        width="stretch",
    )
with d2:
    st.download_button(
        "Download Full Summary (CSV)",
        data=build_single_analysis_csv_bytes(
            active["design_name"],
            active["parse_result"],
            res,
            active["synthesis_result"],
            active["quality_result"],
        ),
        file_name=f"{active['design_name']}_summary.csv",
        mime="text/csv",
        width="stretch",
    )
