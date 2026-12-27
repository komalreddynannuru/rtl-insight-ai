"""RTL Insight AI — Home Dashboard (Beginner-Friendly & Accessible)."""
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
    BUILTIN_EXAMPLES,
    EXAMPLES_DIR,
    get_active_analysis,
    get_defect_engine,
    get_history_store,
    get_synthesis_engine,
    load_example_analysis,
    render_sidebar_status,
    set_active_analysis,
)
from app.components.ui import inject_theme, render_hero

st.set_page_config(
    page_title="RTL Insight AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
render_sidebar_status()

render_hero(
    "RTL Insight AI",
    "Understand your Verilog & SystemVerilog designs in seconds — syntax checks, coding best practices, and early synthesis estimates in plain English.",
)

defect_status = get_defect_engine().get_status()
synth_status = get_synthesis_engine().get_status()
store = get_history_store()
recent = store.list_analyses(limit=5)

# 1. Guided 3-Step Workflow
st.subheader("How It Works")
s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(
        """
        <div class="step-box">
          <div class="step-num">1</div><br/>
          <strong>Upload or Pick a Sample</strong><br/>
          <small>Go to <em>RTL Upload and Validation</em> or pick one of the built-in examples below to analyze any <code>.v</code> or <code>.sv</code> file safely.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s2:
    st.markdown(
        """
        <div class="step-box">
          <div class="step-num">2</div><br/>
          <strong>Review Patterns & Estimates</strong><br/>
          <small>Explore coding hints, plain-English AI feature explanations, early power/cell/timing estimates, and quality checklists.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s3:
    st.markdown(
        """
        <div class="step-box">
          <div class="step-num">3</div><br/>
          <strong>Compare, Adapt &amp; Export</strong><br/>
          <small>Compare designs, adapt AI models on your verified RTL data, and export clean PDF, CSV, or JSON reports.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# 2. One-Click Quick Start
st.subheader("Try a Sample Design Immediately")
q_cols = st.columns(4)
for col, (fname, info) in zip(q_cols, BUILTIN_EXAMPLES.items()):
    if (EXAMPLES_DIR / fname).exists():
        with col:
            st.markdown(
                f'<div class="soft-card"><strong>{info["label"]}</strong><br/><small>{info["desc"]}</small></div>',
                unsafe_allow_html=True,
            )
            if st.button(f"Analyze {fname}", key=f"home_try_{fname}", width="stretch"):
                res = load_example_analysis(fname, save_to_history=False)
                if res.get("ok"):
                    set_active_analysis(res)
                    st.success(f"Loaded **{fname}**! Open any page in the sidebar to inspect results.")

active = get_active_analysis()
if active and active.get("ok"):
    qa = active["quality_result"]
    st.info(
        f"**Currently Active Design:** `{active['design_name']}` — "
        f"Quality Score **{qa['transparent_checklist_index']}/100** ({qa['overall_category']}) • "
        f"Review Priority: **{qa['risk_analysis']['review_priority']}**. "
        "Use the sidebar pages to inspect detailed results."
    )

st.markdown("---")

# 3. Platform Capabilities Overview
st.subheader("Available Analysis Engines")
c1, c2 = st.columns(2)
with c1:
    ok_d = defect_status["available"]
    pill_d = '<span class="pill pill-green">Ready</span>' if ok_d else '<span class="pill pill-slate">Unavailable</span>'
    st.markdown(
        f"""
        <div class="soft-card soft-card-accent">
          <strong>Code Health & Pattern Check (Engine 1)</strong> &nbsp; {pill_d}<br/>
          <small>
            Combines rule-based Verilog checks with AI classification trained on 16,322 validated designs across 12 audited datasets (BuggyVerilog, HWE-bench real bugs, RTL-Augmented-v3, VeriDebug, VeriBugBench &amp; clean baselines).<br/>
            Explains key structural signals with SHAP visualizations.
          </small>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    ok_s = synth_status["available"]
    pill_s = '<span class="pill pill-green">Ready</span>' if ok_s else '<span class="pill pill-slate">Unavailable</span>'
    n_tgts = len(synth_status.get("supported_targets") or [])
    st.markdown(
        f"""
        <div class="soft-card soft-card-blue">
          <strong>Pre-Synthesis Estimator (Engine 2)</strong> &nbsp; {pill_s}<br/>
          <small>
            Estimates {n_tgts} strictly pre-synthesis logic metrics (standard-cell count, silicon area in µm², critical delay in ns, and static power in nW) trained on 26,968 validated Yosys + Sky130 designs across 10 audited pre-P&amp;R pools (zero post-P&amp;R data).
          </small>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 4. Recent Activity & Clean Audited Dataset Summary
col_l, col_r = st.columns([1.2, 1])
with col_l:
    st.subheader("Recent Analyses")
    if recent:
        rdf = pd.DataFrame(
            [
                {
                    "Design": r["design_id"],
                    "When (UTC)": r["timestamp_utc"][:16].replace("T", " "),
                    "Syntax": "Valid" if r["parse_status"] == "ok" else r["parse_status"],
                    "Score": f"{r['checklist_index']}/100" if r["checklist_index"] is not None else "—",
                    "Priority": r["review_priority"] or "—",
                }
                for r in recent
            ]
        )
        st.dataframe(rdf, width="stretch", hide_index=True)
    else:
        st.caption("No saved history yet. Analyses saved from the Upload page will appear here.")

with col_r:
    st.subheader("Verified Training Datasets")
    ds_rows = []
    for label, rp in [
        ("Engine 1 Multi-Dataset Pool (Real Bugs + Clean + Synthetic)", ROOT / "datasets" / "reports" / "engine1_multi_audit_report.json"),
        ("Engine 2 Multi-Dataset Pool (Pre-Synthesis Yosys/Sky130)", ROOT / "datasets" / "reports" / "engine2_multi_audit_report.json"),
        ("MetRex Core Pre-Synthesis (Yosys/Sky130)", ROOT / "datasets" / "reports" / "metrex_audit_report.json"),
    ]:
        if rp.exists():
            d = json.loads(rp.read_text(encoding="utf-8"))
            ds_rows.append(
                {
                    "Dataset": label,
                    "Validated Samples": d.get("validated_count"),
                    "Parse Success": f"{d.get('rtl_parse_success_rate', 0) * 100:.1f}%",
                }
            )
    if ds_rows:
        st.dataframe(pd.DataFrame(ds_rows), width="stretch", hide_index=True)
        try:
            st.page_link("pages/6_Dataset_Quality_Dashboard.py", label="Open Detailed Dataset Quality Audits", icon="📈")
        except Exception:
            pass

# 5. Methodology & Scope Notes (Cleanly organized, never cluttering the main view)
with st.expander("Methodology, Scientific Scope & Technical Notes"):
    st.markdown(
        """
        - **Advisory & Early-Stage Guidance:** RTL Insight AI provides static RTL analysis and early ML estimates. Predictions are **not** equivalent to formal simulation verification or commercial EDA synthesis signoff.
        - **Engine 1 Scope:** Trained on `16,322` balanced RTL designs across 12 audited datasets (`8,565` clean baselines/fixes vs `7,757` BuggyVerilog curated bugs, real-world HWE-bench commits, RTL-Augmented-v3 bugs, VeriDebug, CirFix & VeriBugBench mutations). Flagged patterns indicate review candidates, not confirmed hardware bugs.
        - **Engine 2 Scope:** Trained on `26,968` validated pre-layout RTL designs synthesized strictly with **Yosys + Skywater 130nm PDK** (`MetRex` + `Pluto` + `Pluto-train` + `PyraNet-Clean` + `BuggyVerilog` fixed + `VerilogEval` + `RTL_PPA_Reviewed` + `RTLLM` + `VeriBugBench` origins + `RTL-Augmented-v3` via `yowasp-yosys`). Reflects pre-layout logic synthesis only (zero post-P&R data).
        - **Privacy:** Uploaded RTL source code is analyzed in session memory only and is **not** stored in the local history database.
        """
    )
    if defect_status.get("load_error") or synth_status.get("load_error"):
        st.markdown("**Diagnostic Loader Notes:**")
        if defect_status.get("load_error"):
            st.caption(f"Engine 1: `{defect_status['load_error']}`")
        if synth_status.get("load_error"):
            st.caption(f"Engine 2: `{synth_status['load_error']}`")
