"""RTL Insight AI — Streamlit Dashboard (Page 1: Home Dashboard)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import (
    get_active_analysis,
    get_defect_engine,
    get_history_store,
    get_synthesis_engine,
)
from app.components.ui import inject_theme, render_hero

st.set_page_config(
    page_title="RTL Insight AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
render_hero(
    "RTL Insight AI",
    "Explainable, Data-Quality-Aware Platform for RTL Defect Detection & Synthesis Performance Prediction",
)

defect_status = get_defect_engine().get_status()
synth_status = get_synthesis_engine().get_status()
store = get_history_store()
recent = store.list_analyses(limit=5)

# Row 1: Engine Status Cards
c1, c2 = st.columns(2)
with c1:
    ok_d = defect_status["available"]
    cls_d = "status-ok" if ok_d else "status-err"
    badge_d = '<span class="badge badge-ok">TRAINED & READY</span>' if ok_d else '<span class="badge badge-err">MODEL NOT AVAILABLE</span>'
    st.markdown(
        f"""
        <div class="status-card {cls_d}">
          <strong>Engine 1: RTL Defect Detection</strong> &nbsp; {badge_d}<br/>
          <small>
            Version: {defect_status.get('version') or 'N/A'} |
            Binary: {'Ready' if defect_status.get('binary_available') else 'Missing'} |
            Fault-Family Multi-Class: {'Ready' if defect_status.get('multiclass_available') else 'Missing'}<br/>
            Dataset: VeriBugBench v1.0 (synthetic inverse mutations only; 0 real-world bugs)
          </small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if defect_status.get("load_error"):
        st.caption(f"⚠️ Engine 1 load notice: `{defect_status['load_error']}`")

with c2:
    ok_s = synth_status["available"]
    cls_s = "status-ok" if ok_s else "status-err"
    badge_s = '<span class="badge badge-ok">TRAINED & READY</span>' if ok_s else '<span class="badge badge-err">MODEL NOT AVAILABLE</span>'
    tgts = ", ".join(synth_status.get("supported_targets") or []) or "None"
    st.markdown(
        f"""
        <div class="status-card {cls_s}">
          <strong>Engine 2: Synthesis Performance Prediction</strong> &nbsp; {badge_s}<br/>
          <small>
            Version: {synth_status.get('version') or 'N/A'} |
            Targets ({len(synth_status.get('supported_targets') or [])}): {tgts}<br/>
            Dataset: CircuitNet 3.0 canonical subset (silicon <code>area</code> unavailable; dataset-native units)
          </small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if synth_status.get("load_error"):
        st.caption(f"⚠️ Engine 2 load notice: `{synth_status['load_error']}`")

# Row 2: Dataset Audit Snapshot
st.subheader("Audited Dataset Status")
report_specs = [
    ("VeriBugBench v1.0 (Engine 1)", ROOT / "datasets" / "reports" / "veribugbench_v1_phase3_audit_report.json"),
    ("CircuitNet 3.0 (Engine 2 — 1,999 canonical)", ROOT / "datasets" / "reports" / "circuitnet3_canon600_audit_report.json"),
]
ds_rows = []
for label, rp in report_specs:
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        ds_rows.append(
            {
                "Dataset": label,
                "Original": d.get("original_record_count"),
                "Validated": d.get("validated_count"),
                "Unverified": d.get("unverified_count"),
                "Excluded": d.get("excluded_count"),
                "Parse Rate": f"{d.get('rtl_parse_success_rate', 0) * 100:.1f}%" if d.get("rtl_parse_success_rate") is not None else "N/A",
            }
        )
    else:
        ds_rows.append({"Dataset": label, "Original": "Not Evaluated", "Validated": "N/A", "Unverified": "N/A", "Excluded": "N/A", "Parse Rate": "N/A"})
st.dataframe(pd.DataFrame(ds_rows), width="stretch", hide_index=True)

# Row 3: Quick Status & Notifications
col_l, col_r = st.columns([1.2, 1])
with col_l:
    st.subheader("Recent Analysis History")
    if recent:
        rdf = pd.DataFrame(
            [
                {
                    "ID": r["id"],
                    "Design": r["design_id"],
                    "UTC Time": r["timestamp_utc"][:19].replace("T", " "),
                    "Parse": r["parse_status"],
                    "Index": r["checklist_index"],
                    "Review Priority": r["review_priority"],
                }
                for r in recent
            ]
        )
        st.dataframe(rdf, width="stretch", hide_index=True)
    else:
        st.info("No analyses recorded yet. Go to **RTL Upload and Validation** to analyze a `.v` or `.sv` file.")

with col_r:
    st.subheader("Important Scientific Notifications")
    st.warning(
        "**Engine 1 Limitation:** Trained solely on synthetic single-fault mutations "
        "(VeriBugBench v1.0, 26.7:1 imbalance). Static counts show modest CV signal "
        "(binary ROC-AUC `0.586`, multi-class macro-F1 `0.242`). Predictions are **never** "
        "confirmed functional hardware bugs."
    )
    st.info(
        "**Engine 2 Limitation:** Trained on 1,780 validated CircuitNet 3.0 canonical designs using "
        "static RTL features (`R²` ranges `+0.10` to `+0.58`). Exact PDK, `.lib`, clock "
        "period, units, and silicon `area` are unavailable. Not equivalent to EDA signoff."
    )
    active = get_active_analysis()
    if active and active.get("ok"):
        st.success(f"Active design loaded in session: **{active['design_name']}**")

st.markdown("---")
st.caption("RTL Insight AI runs 100% locally on free, open-source Python tools with zero commercial EDA dependencies.")
