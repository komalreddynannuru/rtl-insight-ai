"""Page 8: Reports and Analysis History."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, get_history_store
from app.components.ui import inject_theme, render_hero
from backend.report_generation import (
    build_csv_bytes,
    build_individual_pdf_bytes,
    build_json_bytes,
    build_single_analysis_csv_bytes,
)

st.set_page_config(page_title="Reports & History — RTL Insight AI", page_icon="📄", layout="wide")
inject_theme()
render_hero(
    "Reports & Analysis History",
    "Download PDF/CSV/JSON reports for the active design and manage local SQLite history (no raw RTL source stored)",
)

active = get_active_analysis()
st.subheader("Active Design Reports")
if active and active.get("ok"):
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
            "Download Individual Report (PDF)",
            data=pdf_bytes,
            file_name=f"{active['design_name']}_analysis_report.pdf",
            mime="application/pdf",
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
            "Download Individual Report (CSV)",
            data=csv_bytes,
            file_name=f"{active['design_name']}_analysis_report.csv",
            mime="text/csv",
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
            "Download Full Bundle (JSON)",
            data=build_json_bytes(payload),
            file_name=f"{active['design_name']}_analysis_bundle.json",
            mime="application/json",
        )
else:
    st.info("No active design in session. Upload one on **RTL Upload and Validation** to export an individual PDF/CSV.")

st.markdown("---")
st.subheader("Saved Analysis History (SQLite — Metadata & Predictions Only)")
store = get_history_store()
items = store.list_analyses(limit=200)

if not items:
    st.info("Analysis history is empty.")
else:
    hdf = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Design": r["design_id"],
                "Timestamp (UTC)": r["timestamp_utc"][:19].replace("T", " "),
                "SHA-256 (prefix)": r["sha256"][:12],
                "Parse": r["parse_status"],
                "Defect Ver": r["defect_model_version"] or "N/A",
                "Synth Ver": r["synth_model_version"] or "N/A",
                "Checklist Index": r["checklist_index"],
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
        del_id = st.selectbox("Select record ID to inspect or delete", options=[r["id"] for r in items])
        rec = store.get_analysis(int(del_id))
        if rec:
            with st.expander(f"Inspect record #{del_id} summary JSON"):
                st.json(rec["summary"])
        if st.button(f"Delete Record #{del_id}"):
            store.delete_analysis(int(del_id))
            st.success(f"Deleted record #{del_id}.")
            st.rerun()
    with c2:
        st.markdown("**Clear All History**")
        if st.checkbox("Confirm delete ALL saved analysis records"):
            if st.button("Clear All History", type="secondary"):
                cnt = store.clear_all()
                st.success(f"Cleared {cnt} record(s).")
                st.rerun()
