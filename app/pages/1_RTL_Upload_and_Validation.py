"""Page 2: RTL Upload and Validation (Beginner-Friendly)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import (
    BUILTIN_EXAMPLES,
    EXAMPLES_DIR,
    get_active_analysis,
    get_contribution_store,
    load_example_analysis,
    reload_engines_and_refresh_active,
    render_sidebar_status,
    run_full_analysis,
    set_active_analysis,
)
from app.components.ui import friendly_feature_label, inject_theme, render_hero
from backend.feature_extraction import FEATURE_DESCRIPTIONS, FEATURE_GROUPS
from backend.online_training import ALLOWED_FAULT_FAMILIES, train_engine1_incremental, train_engine2_incremental
from backend.rtl_parser import SUPPORTED_SUBSET, UNSUPPORTED_CONSTRUCTS

st.set_page_config(page_title="Upload & Analyze — RTL Insight AI", page_icon="📤", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Upload & Analyze RTL",
    "Upload any Verilog (.v) or SystemVerilog (.sv) file, or load a built-in example to inspect syntax and circuit structure.",
)

col_up, col_ex = st.columns([1.4, 1])
with col_up:
    uploaded = st.file_uploader(
        "Choose a Verilog (.v) or SystemVerilog (.sv) file (up to 5 MB)",
        type=["v", "sv"],
        accept_multiple_files=False,
    )
    save_hist = st.checkbox("Save summary to Analysis History (raw source code is never stored)", value=True)
    if uploaded is not None and st.button("Analyze Uploaded File", type="primary", width="stretch"):
        with st.spinner("Checking syntax, extracting circuit features, and running AI models..."):
            bundle = run_full_analysis(uploaded.getvalue(), uploaded.name, save_to_history=save_hist)
        if not bundle["ok"]:
            for err in bundle.get("errors", []):
                st.error(err)
        else:
            set_active_analysis(bundle)
            st.success(f"**{bundle['design_name']}** is ready! Explore the other pages in the sidebar or inspect details below.")

with col_ex:
    st.markdown("**Or test instantly with a built-in example:**")
    ex_pick = st.selectbox(
        "Built-in RTL examples",
        options=[fn for fn in BUILTIN_EXAMPLES if (EXAMPLES_DIR / fn).exists()],
        format_func=lambda fn: BUILTIN_EXAMPLES[fn]["label"],
    )
    st.caption(BUILTIN_EXAMPLES[ex_pick]["desc"])
    if st.button("Load & Analyze Example", width="stretch"):
        with st.spinner("Running analysis..."):
            bundle = load_example_analysis(ex_pick, save_to_history=save_hist)
        if bundle.get("ok"):
            set_active_analysis(bundle)
            st.success(f"Loaded **{bundle['design_name']}**!")

active = get_active_analysis()
if active and active.get("ok"):
    pr = active["parse_result"]
    val = active["validation"]
    st.markdown("---")
    status_label = {
        "ok": "Passed",
        "partial_unsupported": "Parsed (Partial SV)",
        "syntax_error": "Syntax Issue Found",
        "empty_or_unreadable": "Unreadable",
    }.get(pr["parse_status"], pr["parse_status"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Syntax Check", status_label)
    m2.metric("Modules Found", pr["features"]["num_modules"])
    m3.metric("Active Code Lines", pr["features"]["code_lines"])
    m4.metric("File Size", f"{val['size_bytes']:,} bytes")

    if pr.get("syntax_errors"):
        st.error(
            "**Syntax issues detected:** Please fix these structural issues before relying on hardware estimates:\n- "
            + "\n- ".join(pr["syntax_errors"])
        )
    if pr.get("unsupported_constructs"):
        st.info(
            "**Note on SystemVerilog constructs:** Some advanced constructs "
            f"(`{'`, `'.join(pr['unsupported_constructs'])}`) are outside the lightweight static subset and were skipped."
        )

    tab_src, tab_mod, tab_feat, tab_spec = st.tabs(
        ["Source Code Preview", "Module Breakdown", "Extracted Features (62)", "Language Support"]
    )
    with tab_src:
        st.caption(f"File: `{active['design_name']}` • Encoding: `{pr['encoding_used']}` • Footprint: `{pr['sha256'][:16]}...`")
        st.code(active["source_text"][:20000], language="verilog", line_numbers=True)
    with tab_mod:
        mods = pr.get("module_summaries") or []
        if mods:
            mdf = pd.DataFrame(mods).rename(
                columns={
                    "module_name": "Module Name",
                    "start_line": "Start Line",
                    "end_line": "End Line",
                    "span_lines": "Lines",
                    "inputs": "Inputs",
                    "outputs": "Outputs",
                    "inouts": "Inouts",
                    "regs_and_logic": "Regs/Logic",
                    "wires": "Wires",
                    "always_blocks": "Always Blocks",
                    "assign_stmts": "Assigns",
                }
            )
            st.dataframe(mdf, width="stretch", hide_index=True)
        else:
            st.info("No complete `module ... endmodule` blocks were found in this file.")
    with tab_feat:
        feats = pr.get("features") or {}
        for gname, cols in FEATURE_GROUPS.items():
            with st.expander(f"{gname.replace('_', ' ').title()} ({len(cols)})", expanded=(gname == "structural")):
                df = pd.DataFrame(
                    [
                        {
                            "Indicator": friendly_feature_label(c),
                            "Value": feats.get(c),
                            "Meaning": FEATURE_DESCRIPTIONS.get(c, ""),
                        }
                        for c in cols
                    ]
                )
                st.dataframe(df, width="stretch", hide_index=True)
    with tab_spec:
        c_sup, c_unsup = st.columns(2)
        with c_sup:
            st.markdown("**Supported Constructs**")
            for s in SUPPORTED_SUBSET:
                st.markdown(f"- {s}")
        with c_unsup:
            st.markdown("**Not Evaluated by Static Parser**")
            for u in UNSUPPORTED_CONSTRUCTS:
                st.markdown(f"- {u}")

    st.markdown("---")
    with st.expander("Teach & Improve AI Models with This Uploaded Design (Optional)", expanded=False):
        st.caption(
            "Have verified synthesis results or verified defect labels for this RTL file? "
            "Submit them below (validated against syntax errors & duplicates) to adapt Engine 1 or Engine 2. "
            "Predictions without real ground truth are never auto-trained to prevent self-confirming errors."
        )
        if pr["parse_status"] in {"syntax_error", "empty_or_unreadable"}:
            st.warning(
                "This file currently has syntax or readability errors, so it cannot be added to training. "
                "Fix the RTL syntax first and re-analyze."
            )
        else:
            cstore = get_contribution_store()
            t_e2, t_e1 = st.tabs(["Engine 2: Pre-Synthesis Ground Truth (Sky130)", "Engine 1: Verified Defect Label"])

            with t_e2:
                with st.form("upload_teach_e2_form"):
                    st.markdown("Enter verified **Yosys + Skywater 130nm** pre-layout measurements (leave blank for any unknown metric):")
                    f1, f2, f3, f4 = st.columns(4)
                    in_cells = f1.number_input("Cell count (>0)", min_value=0.0, value=0.0, step=1.0)
                    in_area = f2.number_input("Area (µm², >0)", min_value=0.0, value=0.0, step=1.0)
                    in_delay = f3.number_input("Delay (ns, >0)", min_value=0.0, value=0.0, step=0.05)
                    in_pwr = f4.number_input("Static power (nW, >0)", min_value=0.0, value=0.0, step=1.0)
                    src_note_e2 = st.text_input("Verification note", value="Yosys + Sky130 pre-synthesis run")
                    c_btn1, c_btn2 = st.columns(2)
                    q_only_e2 = c_btn1.form_submit_button("Add to Training Queue", width="stretch")
                    train_now_e2 = c_btn2.form_submit_button("Add & Retrain Engine 2 Now", type="primary", width="stretch")

                if q_only_e2 or train_now_e2:
                    payload_t = {
                        "cell_count": in_cells if in_cells > 0 else None,
                        "area_um2": in_area if in_area > 0 else None,
                        "delay_ns": in_delay if in_delay > 0 else None,
                        "static_power_nw": in_pwr if in_pwr > 0 else None,
                    }
                    rec = cstore.add_engine2_sample(
                        design_name=active["design_name"],
                        parse_dict=pr,
                        targets=payload_t,
                        verification_source=src_note_e2 or "User-verified pre-synthesis run",
                    )
                    if rec["validation_status"] != "Validated":
                        st.warning(f"Excluded by Data Quality Gate: `{rec['rejection_reason']}`")
                    elif train_now_e2:
                        with st.spinner("Adapting Engine 2 XGBoost models safely..."):
                            tres = train_engine2_incremental(cstore, mode="fast_incremental")
                        if tres.get("ok"):
                            reload_engines_and_refresh_active()
                            st.success(
                                f"Engine 2 updated ({tres['mode_used']}) on {len(tres['updated_targets'])} target(s)! "
                                "Active predictions across all pages have been refreshed."
                            )
                        else:
                            st.error(tres.get("message", "Training failed."))
                    else:
                        st.success(f"Validated & queued sample #{rec['id']} for Engine 2 training. Open **Train and Improve Models** to review or train.")

            with t_e1:
                with st.form("upload_teach_e1_form"):
                    lbl_choice = st.radio(
                        "Verified classification",
                        options=[0, 1],
                        format_func=lambda x: "Verified Defect-Free (Clean)" if x == 0 else "Verified Defect / Buggy Pattern",
                        horizontal=True,
                    )
                    fam_choice = st.selectbox(
                        "Fault family (if defective)",
                        options=["(none)"] + ALLOWED_FAULT_FAMILIES,
                    )
                    src_note_e1 = st.text_input("Verification method", value="Simulation / formal / RTL review")
                    c1_b1, c1_b2 = st.columns(2)
                    q_only_e1 = c1_b1.form_submit_button("Add to Defect Queue", width="stretch")
                    train_now_e1 = c1_b2.form_submit_button("Add & Retrain Engine 1 Now", type="primary", width="stretch")

                if q_only_e1 or train_now_e1:
                    rec1 = cstore.add_engine1_sample(
                        design_name=active["design_name"],
                        parse_dict=pr,
                        defect_label=int(lbl_choice),
                        fault_family=None if (lbl_choice == 0 or fam_choice == "(none)") else fam_choice,
                        verification_source=src_note_e1 or "Verified RTL review",
                    )
                    if rec1["validation_status"] != "Validated":
                        st.warning(f"Excluded by Data Quality Gate: `{rec1['rejection_reason']}`")
                    elif train_now_e1:
                        with st.spinner("Adapting Engine 1 defect models safely..."):
                            tres1 = train_engine1_incremental(cstore, mode="fast_incremental")
                        if tres1.get("ok"):
                            reload_engines_and_refresh_active()
                            st.success(
                                f"Engine 1 updated ({tres1['mode_used']}) using {tres1['total_contributed_used']} validated sample(s)! "
                                "Active predictions across all pages have been refreshed."
                            )
                        else:
                            st.error(tres1.get("message", "Training failed."))
                    else:
                        st.success(f"Validated & queued sample #{rec1['id']} for Engine 1 training. Open **Train and Improve Models** to review or train.")
