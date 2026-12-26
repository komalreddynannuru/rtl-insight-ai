"""Page 8: Downloadable Reports & Local History (Beginner-Friendly)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, get_history_store, render_sidebar_status
from app.components.ui import inject_theme, render_empty_design_prompt, render_hero
from backend.report_generation import (
    build_csv_bytes,
    build_individual_pdf_bytes,
    build_json_bytes,
    build_single_analysis_csv_bytes,
)

st.set_page_config(page_title="Reports & History — RTL Insight AI", page_icon="📄", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Reports & Analysis History",
    "Download shareable PDF, CSV, and JSON reports or manage your local analysis history (raw RTL code is never stored).",
)

active = get_active_analysis()
st.subheader("Export Report for Active Design")
if active and active.get("ok"):
    st.caption(f"Ready to export for **{active['design_name']}**")
    d1, d2, d3 = st.columns(3)
    with d1:
        pdf_bytes = build_individual_pdf_bytes(
            active["design_name"],
            active["parse_result"],
            active["defect_result"],
            active["synthesis_result"],
            active["quality_result"],
        )
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"{active['design_name']}_analysis_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with d2:
        csv_bytes = build_single_analysis_csv_bytes(
            active["design_name"],
            active["parse_result"],
            active["defect_result"],
            active["synthesis_result"],
            active["quality_result"],
        )
        st.download_button(
            "Download CSV Summary",
            data=csv_bytes,
            file_name=f"{active['design_name']}_analysis_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        payload = {
            "design_name": active["design_name"],
            "parse_result": active["parse_result"],
            "defect_result": active["defect_result"],
            "synthesis_result": active["synthesis_result"],
            "quality_result": active["quality_result"],
        }
        st.download_button(
            "Download Full JSON Bundle",
            data=build_json_bytes(payload),
            file_name=f"{active['design_name']}_analysis_bundle.json",
            mime="application/json",
            width="stretch",
        )
else:
    render_empty_design_prompt("Select a design to generate an individual PDF or CSV report.")

st.markdown("---")
st.subheader("Saved Analysis History")
store = get_history_store()
items = store.list_analyses(limit=200)

if not items:
    st.info("No saved analyses yet. Enable **Save summary to Analysis History** when analyzing an uploaded file.")
else:
    hdf = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Design": r["design_id"],
                "Analyzed (UTC)": r["timestamp_utc"][:16].replace("T", " "),
                "Syntax": "Valid" if r["parse_status"] == "ok" else r["parse_status"],
                "Checklist Score": r["checklist_index"],
                "Review Priority": r["review_priority"],
            }
            for r in items
        ]
    )
    st.dataframe(hdf, width="stretch", hide_index=True)

    st.download_button(
        "Export History Table (CSV)",
        data=build_csv_bytes(hdf),
        file_name="rtl_insight_ai_history.csv",
        mime="text/csv",
    )

    c1, c2 = st.columns(2)
    with c1:
        del_id = st.selectbox("Select record ID to inspect or remove", options=[r["id"] for r in items])
        rec = store.get_analysis(int(del_id))
        if rec:
            with st.expander(f"Inspect record #{del_id} summary"):
                st.json(rec["summary"])
        if st.button(f"Delete Record #{del_id}"):
            store.delete_analysis(int(del_id))
            st.success(f"Deleted record #{del_id}.")
            st.rerun()
    with c2:
        st.markdown("**Clear History**")
        if st.checkbox("Confirm clearing all saved history records"):
            if st.button("Clear All History", type="secondary"):
                cnt = store.clear_all()
                st.success(f"Cleared {cnt} record(s).")
                st.rerun()
