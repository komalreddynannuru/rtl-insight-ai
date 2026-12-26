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
    load_example_analysis,
    render_sidebar_status,
    run_full_analysis,
    set_active_analysis,
)
from app.components.ui import friendly_feature_label, inject_theme, render_hero
from backend.feature_extraction import FEATURE_DESCRIPTIONS, FEATURE_GROUPS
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
