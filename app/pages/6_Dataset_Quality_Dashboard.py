"""Page 7: Dataset Quality Dashboard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.ui import inject_theme, render_hero

st.set_page_config(page_title="Dataset Quality — RTL Insight AI", page_icon="📊", layout="wide")
inject_theme()
render_hero(
    "Dataset Quality Dashboard",
    "Measured cleaning, parsing, duplicate, missing-value, outlier & leakage-free split audits (zero fabricated metrics)",
)

reports_dir = ROOT / "datasets" / "reports"
json_files = sorted(reports_dir.glob("*_audit_report.json")) if reports_dir.exists() else []

if not json_files:
    st.info("No dataset audit reports found in `datasets/reports/`.")
    st.stop()

all_rows = []
loaded = {}
for jf in json_files:
    d = json.loads(jf.read_text(encoding="utf-8"))
    loaded[jf.name] = d
    all_rows.append(
        {
            "Report File": jf.name,
            "Dataset": d.get("dataset_name"),
            "Original": d.get("original_record_count"),
            "Validated": d.get("validated_count"),
            "Unverified": d.get("unverified_count"),
            "Excluded": d.get("excluded_count"),
            "Exact Dupes": d.get("exact_duplicate_count"),
            "Corrupted RTL": d.get("corrupted_unreadable_rtl_count"),
            "Parse Rate": f"{d.get('rtl_parse_success_rate', 0) * 100:.2f}%" if d.get("rtl_parse_success_rate") is not None else "Not Evaluated",
        }
    )

st.subheader("Audit Summary Across Audited Datasets")
st.dataframe(pd.DataFrame(all_rows), width="stretch", hide_index=True)

selected_name = st.selectbox("Inspect detailed audit report", options=list(loaded.keys()))
detail = loaded[selected_name]

c1, c2 = st.columns(2)
with c1:
    status_df = pd.DataFrame(
        [
            {"Status": "Validated", "Count": detail.get("validated_count", 0)},
            {"Status": "Unverified", "Count": detail.get("unverified_count", 0)},
            {"Status": "Excluded", "Count": detail.get("excluded_count", 0)},
        ]
    )
    fig = px.bar(status_df, x="Status", y="Count", color="Status", title="Record Validation Breakdown", template="plotly_white",
                 color_discrete_map={"Validated": "#2a9d8f", "Unverified": "#e9c46a", "Excluded": "#e76f51"})
    st.plotly_chart(fig, width="stretch")

with c2:
    reasons = detail.get("audit_reason_counts") or {}
    if reasons:
        rdf = pd.DataFrame([{"Reason": k, "Count": v} for k, v in reasons.items()])
        fig2 = px.bar(rdf, x="Count", y="Reason", orientation="h", title="Audit Reasons", template="plotly_white")
        fig2.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig2, width="stretch")

if detail.get("label_distribution"):
    st.subheader("Label Distribution")
    ldf = pd.DataFrame([{"Label": str(k), "Count": v} for k, v in detail["label_distribution"].items()])
    st.plotly_chart(px.pie(ldf, names="Label", values="Count", title="Label Distribution (Raw Audited)"), width="stretch")

if detail.get("outlier_stats"):
    st.subheader("Outlier Diagnostics (Tukey IQR*3.0 — Informational)")
    st.dataframe(pd.DataFrame.from_dict(detail["outlier_stats"], orient="index").reset_index().rename(columns={"index": "Column"}), width="stretch", hide_index=True)

if detail.get("split_info"):
    st.subheader("Leakage-Prevention Split Check")
    st.json(detail["split_info"])

st.markdown("---")
st.subheader("Markdown Quality & Evaluation Reports")
docs_dir = ROOT / "docs"
md_files = sorted(list(docs_dir.glob("*.md")) + list((docs_dir / "data_quality_reports").glob("*.md")))
if md_files:
    chosen_md = st.selectbox("View documentation report", options=md_files, format_func=lambda p: str(p.relative_to(ROOT)))
    with st.expander(f"Preview: {chosen_md.name}", expanded=False):
        st.markdown(chosen_md.read_text(encoding="utf-8", errors="replace"))
