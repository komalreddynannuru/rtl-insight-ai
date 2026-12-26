"""Page 7: Dataset Quality & Provenance Dashboard (Beginner-Friendly)."""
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

from app.components.state import render_sidebar_status
from app.components.ui import inject_theme, render_hero

st.set_page_config(page_title="Dataset Quality — RTL Insight AI", page_icon="📊", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Dataset Quality & Data Governance",
    "See exactly how training datasets were inspected, cleaned, parsed, deduplicated, and split without data leakage.",
)

reports_dir = ROOT / "datasets" / "reports"
json_files = sorted(reports_dir.glob("*_audit_report.json")) if reports_dir.exists() else []

if not json_files:
    st.info("No dataset audit summaries are present yet.")
    st.stop()

all_rows = []
loaded = {}
for jf in json_files:
    d = json.loads(jf.read_text(encoding="utf-8"))
    loaded[jf.name] = d
    all_rows.append(
        {
            "Audit File": jf.name,
            "Dataset": d.get("dataset_name"),
            "Original Records": d.get("original_record_count"),
            "Training-Eligible": d.get("validated_count"),
            "Held Out (Unverified)": d.get("unverified_count"),
            "Removed (Excluded)": d.get("excluded_count"),
            "Duplicates Removed": d.get("exact_duplicate_count"),
            "Parse Success": (
                f"{d.get('rtl_parse_success_rate', 0) * 100:.1f}%"
                if d.get("rtl_parse_success_rate") is not None
                else "Not Evaluated"
            ),
        }
    )

# Clean headline numbers across main engine audits
sum_df = pd.DataFrame(all_rows)
st.subheader("Audited Dataset Overview")
st.dataframe(sum_df, width="stretch", hide_index=True)

# Pick dataset for visual breakdown
st.markdown("---")
selected_name = st.selectbox(
    "Select a dataset audit to inspect visually",
    options=list(loaded.keys()),
    format_func=lambda k: f"{loaded[k].get('dataset_name', k)} ({k})",
)
detail = loaded[selected_name]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Original Records", detail.get("original_record_count", 0))
m2.metric("Training-Eligible", detail.get("validated_count", 0))
m3.metric("Duplicates Filtered", detail.get("exact_duplicate_count", 0))
m4.metric(
    "Parse Success",
    f"{detail.get('rtl_parse_success_rate', 0) * 100:.1f}%"
    if detail.get("rtl_parse_success_rate") is not None
    else "N/A",
)

c1, c2 = st.columns(2)
with c1:
    status_df = pd.DataFrame(
        [
            {"Category": "Validated (Training-Eligible)", "Count": detail.get("validated_count", 0)},
            {"Category": "Unverified (Held Out)", "Count": detail.get("unverified_count", 0)},
            {"Category": "Excluded (Dupes / Errors)", "Count": detail.get("excluded_count", 0)},
        ]
    )
    fig = px.bar(
        status_df,
        x="Category",
        y="Count",
        color="Category",
        title="Data Cleaning Funnel",
        template="plotly_white",
        color_discrete_map={
            "Validated (Training-Eligible)": "#0d9488",
            "Unverified (Held Out)": "#d97706",
            "Excluded (Dupes / Errors)": "#64748b",
        },
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")

with c2:
    reasons = detail.get("audit_reason_counts") or {}
    if reasons:
        rdf = pd.DataFrame([{"Outcome": k.replace("_", " ").capitalize(), "Count": v} for k, v in reasons.items()])
        fig2 = px.bar(rdf, x="Count", y="Outcome", orientation="h", title="Audit Outcome Breakdown", template="plotly_white")
        fig2.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig2, width="stretch")

if detail.get("label_distribution"):
    st.subheader("Label Distribution")
    ldf = pd.DataFrame([{"Label": str(k), "Count": v} for k, v in detail["label_distribution"].items()])
    st.plotly_chart(px.pie(ldf, names="Label", values="Count", title="Label Balance in Audited Dataset"), width="stretch")

with st.expander("Outlier Diagnostics, Leakage Check & Detailed Markdown Reports"):
    if detail.get("outlier_stats"):
        st.markdown("**Outlier Diagnostics (Tukey IQR × 3.0 — Informational)**")
        st.dataframe(
            pd.DataFrame.from_dict(detail["outlier_stats"], orient="index").reset_index().rename(columns={"index": "Column"}),
            width="stretch",
            hide_index=True,
        )
    if detail.get("split_info"):
        st.markdown("**Leakage-Prevention Verification**")
        st.json(detail["split_info"])

    docs_dir = ROOT / "docs"
    md_files = sorted(list(docs_dir.glob("*.md")) + list((docs_dir / "data_quality_reports").glob("*.md")))
    if md_files:
        chosen_md = st.selectbox("Read full documentation report", options=md_files, format_func=lambda p: str(p.relative_to(ROOT)))
        st.markdown(chosen_md.read_text(encoding="utf-8", errors="replace"))
