"""Page 5: RTL Design Comparison (Beginner-Friendly)."""
from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import (
    EXAMPLES_DIR,
    load_example_analysis,
    render_sidebar_status,
    run_full_analysis,
)
from app.components.ui import inject_theme, render_hero
from backend.design_comparison import compare_designs
from backend.report_generation import build_comparison_pdf_bytes, build_csv_bytes

st.set_page_config(page_title="Compare Designs — RTL Insight AI", page_icon="⚖️", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Compare Multiple RTL Designs",
    "Put two or more Verilog/SystemVerilog designs side-by-side to compare complexity, code health, and estimated hardware metrics.",
)

c_up, c_ex = st.columns([1.6, 1])
with c_up:
    files = st.file_uploader(
        "Upload 2 or more .v / .sv files",
        type=["v", "sv"],
        accept_multiple_files=True,
    )
    if files and st.button("Compare Uploaded Designs", type="primary", width="stretch"):
        bundles = []
        with st.spinner(f"Analyzing {len(files)} designs..."):
            for f in files:
                res = run_full_analysis(f.getvalue(), f.name, save_to_history=False)
                if res["ok"]:
                    bundles.append(res)
                else:
                    st.error(f"Skipped `{f.name}`: {'; '.join(res.get('errors', []))}")
        if bundles:
            st.session_state["comparison_result"] = compare_designs(bundles)

with c_ex:
    st.markdown("**Or compare the built-in examples in one click:**")
    st.caption("Compares `counter8.v`, `style_review.v`, and `alu_slice.sv` side-by-side.")
    if st.button("Compare Built-in Examples", width="stretch"):
        demo_names = ["counter8.v", "style_review.v", "alu_slice.sv"]
        bundles = []
        with st.spinner("Comparing built-in sample designs..."):
            for fn in demo_names:
                if (EXAMPLES_DIR / fn).exists():
                    r = load_example_analysis(fn, save_to_history=False)
                    if r.get("ok"):
                        bundles.append(r)
        if bundles:
            st.session_state["comparison_result"] = compare_designs(bundles)

cmp_res = st.session_state.get("comparison_result")
if cmp_res:
    st.markdown("---")
    st.subheader("Structural & Quality Comparison")
    sdf = cmp_res["structural_df"]
    st.dataframe(sdf, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_c = px.bar(
            sdf,
            x="Design",
            y="Complexity",
            color="Review Priority",
            title="Structural Complexity",
            template="plotly_white",
        )
        st.plotly_chart(fig_c, width="stretch")
    with c2:
        fig_q = px.bar(
            sdf,
            x="Design",
            y="Checklist Index",
            color="Design",
            title="Quality Checklist Score (0–100)",
            template="plotly_white",
        )
        fig_q.update_yaxes(range=[0, 105])
        fig_q.update_layout(showlegend=False)
        st.plotly_chart(fig_q, width="stretch")

    sydf = cmp_res["synthesis_df"]
    if not sydf.empty and cmp_res.get("direct_synth_comparison_allowed", False):
        st.subheader("Estimated Synthesis Comparison")
        st.dataframe(sydf, width="stretch", hide_index=True)
        metric_cols = [c for c in sydf.columns if c != "Design"]
        chosen_m = st.selectbox("Choose a metric to chart", options=metric_cols)
        fig_m = px.bar(
            sydf,
            x="Design",
            y=chosen_m,
            title=f"Relative Comparison: {chosen_m}",
            template="plotly_white",
            color="Design",
        )
        fig_m.update_layout(showlegend=False)
        st.plotly_chart(fig_m, width="stretch")

    if cmp_res.get("compatibility_warnings"):
        with st.expander("Comparison Conditions & Compatibility Notes"):
            for w in cmp_res["compatibility_warnings"]:
                st.markdown(f"- {w}")

    st.markdown("---")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Comparison Table (CSV)",
            data=build_csv_bytes(sdf),
            file_name="rtl_design_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download Comparison Report (PDF)",
            data=build_comparison_pdf_bytes(cmp_res),
            file_name="rtl_design_comparison.pdf",
            mime="application/pdf",
            width="stretch",
        )
else:
    st.info("Upload two or more `.v`/`.sv` files on the left, or click **Compare Built-in Examples** to see a live comparison.")
