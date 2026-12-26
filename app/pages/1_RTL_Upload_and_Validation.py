"""Page 2: RTL Upload and Validation."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import (
    get_active_analysis,
    run_full_analysis,
    set_active_analysis,
)
from app.components.ui import inject_theme, render_hero
from backend.feature_extraction import FEATURE_DESCRIPTIONS, FEATURE_GROUPS
from backend.rtl_parser import SUPPORTED_SUBSET, UNSUPPORTED_CONSTRUCTS

st.set_page_config(page_title="RTL Upload & Validation — RTL Insight AI", page_icon="📤", layout="wide")
inject_theme()
render_hero(
    "RTL Upload & Validation",
    "Safely validate .v / .sv files, inspect parsing status, module breakdown, and extracted static features",
)

uploaded = st.file_uploader(
    "Upload a Verilog (.v) or SystemVerilog (.sv) RTL file (max 5 MB)",
    type=["v", "sv"],
    accept_multiple_files=False,
)
save_hist = st.checkbox("Record summary metadata in local Analysis History (raw RTL source is NOT stored)", value=True)

if uploaded is not None:
    if st.button("Validate & Run Analysis", type="primary"):
        with st.spinner("Validating, parsing, and running available AI engines..."):
            bundle = run_full_analysis(uploaded.getvalue(), uploaded.name, save_to_history=save_hist)
        if not bundle["ok"]:
            for err in bundle.get("errors", []):
                st.error(err)
        else:
            set_active_analysis(bundle)
            st.success(
                f"Analyzed **{bundle['design_name']}** successfully"
                + (f" (saved as History ID #{bundle['history_id']})." if bundle.get("history_id") else ".")
            )

active = get_active_analysis()
if active and active.get("ok"):
    pr = active["parse_result"]
    val = active["validation"]
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Parse Status", pr["parse_status"])
    m2.metric("Modules", pr["features"]["num_modules"])
    m3.metric("Code Lines", pr["features"]["code_lines"])
    m4.metric("File Size", f"{val['size_bytes']:,} B")

    for w in val.get("warnings", []):
        st.warning(w)
    if pr.get("syntax_errors"):
        st.error("**Syntax / Structural Errors (NOT classified as functional bugs):**\n- " + "\n- ".join(pr["syntax_errors"]))
    if pr.get("unsupported_constructs"):
        st.warning("**Unsupported Constructs Detected:** `" + "`, `".join(pr["unsupported_constructs"]) + "`")

    tab_src, tab_mod, tab_feat, tab_spec = st.tabs(
        ["RTL Source Preview", "Module Breakdown", "Extracted Features (62)", "Supported Subset"]
    )
    with tab_src:
        st.caption(f"Encoding: `{pr['encoding_used']}` | SHA-256: `{pr['sha256']}` (source kept in session memory only)")
        st.code(active["source_text"][:20000], language="verilog", line_numbers=True)
    with tab_mod:
        mods = pr.get("module_summaries") or []
        if mods:
            st.dataframe(pd.DataFrame(mods), width="stretch", hide_index=True)
        else:
            st.info("No complete module/endmodule blocks extracted.")
    with tab_feat:
        feats = pr.get("features") or {}
        for gname, cols in FEATURE_GROUPS.items():
            with st.expander(f"{gname.replace('_', ' ').title()} ({len(cols)} features)", expanded=(gname == "structural")):
                df = pd.DataFrame(
                    [
                        {"Feature": c, "Value": feats.get(c), "Description": FEATURE_DESCRIPTIONS.get(c, "")}
                        for c in cols
                    ]
                )
                st.dataframe(df, width="stretch", hide_index=True)
    with tab_spec:
        st.markdown("**Supported Verilog/SystemVerilog Subset:**")
        for s in SUPPORTED_SUBSET:
            st.markdown(f"- {s}")
        st.markdown("**Explicitly Unsupported Constructs:**")
        for u in UNSUPPORTED_CONSTRUCTS:
            st.markdown(f"- {u}")
else:
    st.info("Upload a `.v` or `.sv` file and click **Validate & Run Analysis** to begin.")
