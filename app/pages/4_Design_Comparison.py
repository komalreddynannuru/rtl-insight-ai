"""Page 5: RTL Design Comparison."""
from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import run_full_analysis
from app.components.ui import inject_theme, render_hero
from backend.design_comparison import compare_designs
from backend.report_generation import build_comparison_pdf_bytes, build_csv_bytes

st.set_page_config(page_title="Design Comparison — RTL Insight AI", page_icon="⚖️", layout="wide")
inject_theme()
render_hero(
    "RTL Design Comparison",
    "Upload multiple .v / .sv designs to compare structural complexity, review priority, defect similarity & synthesis estimates",
)

files = st.file_uploader(
    "Upload 2 or more Verilog/SystemVerilog files to compare",
    type=["v", "sv"],
    accept_multiple_files=True,
)

if files and st.button("Compare Designs", type="primary"):
    bundles = []
    with st.spinner(f"Analyzing {len(files)} designs..."):
        for f in files:
            res = run_full_analysis(f.getvalue(), f.name, save_to_history=False)
            if res["ok"]:
                bundles.append(res)
            else:
                st.error(f"Rejected `{f.name}`: {'; '.join(res.get('errors', []))}")
    if bundles:
        st.session_state["comparison_result"] = compare_designs(bundles)

cmp_res = st.session_state.get("comparison_result")
if cmp_res:
    for w in cmp_res.get("compatibility_warnings", []):
        st.warning(w)

    st.subheader("Structural, Quality & Review Comparison")
    sdf = cmp_res["structural_df"]
    st.dataframe(sdf, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_c = px.bar(sdf, x="Design", y="Complexity", color="Review Priority", title="Structural Complexity Comparison", template="plotly_white")
        st.plotly_chart(fig_c, width="stretch")
    with c2:
        fig_q = px.bar(sdf, x="Design", y="Checklist Index", color="Parse Status", title="Transparent Checklist Index (0–100)", template="plotly_white")
        fig_q.update_yaxes(range=[0, 105])
        st.plotly_chart(fig_q, width="stretch")

    sydf = cmp_res["synthesis_df"]
    if not sydf.empty and cmp_res.get("direct_synth_comparison_allowed", False):
        st.subheader("Predicted Synthesis Metrics (Dataset-Native Units)")
        st.dataframe(sydf, width="stretch", hide_index=True)
        metric_cols = [c for c in sydf.columns if c != "Design"]
        chosen_m = st.selectbox("Select metric to chart", options=metric_cols)
        fig_m = px.bar(sydf, x="Design", y=chosen_m, title=f"Relative Comparison: {chosen_m} (CircuitNet 3.0 native units)", template="plotly_white", color="Design")
        st.plotly_chart(fig_m, width="stretch")

    st.markdown("---")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Comparison Table (CSV)",
            data=build_csv_bytes(sdf),
            file_name="rtl_design_comparison.csv",
            mime="text/csv",
        )
    with d2:
        st.download_button(
            "Download Comparison Report (PDF)",
            data=build_comparison_pdf_bytes(cmp_res),
            file_name="rtl_design_comparison.pdf",
            mime="application/pdf",
        )
else:
    st.info("Upload two or more `.v`/`.sv` files above and click **Compare Designs**.")
