"""Page 9: Train & Improve Models with Verified Uploaded RTL Designs."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import (
    get_active_analysis,
    get_contribution_store,
    get_defect_engine,
    get_synthesis_engine,
    reload_engines_and_refresh_active,
    render_sidebar_status,
)
from app.components.ui import inject_theme, render_hero
from backend.online_training import (
    ALLOWED_FAULT_FAMILIES,
    ContributedDatasetStore,
    reset_engine_to_base,
    train_engine1_incremental,
    train_engine2_incremental,
)
from backend.online_training.incremental_trainer import (
    VERIBUGBENCH_PROCESSED_CSV,
    has_base_backup,
)
from backend.synthesis_prediction.config import METREX_PROCESSED_CSV, VERIFIED_TARGETS

st.set_page_config(page_title="Train & Improve Models — RTL Insight AI", page_icon="🧠", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Train & Improve AI Models",
    "Teach Engine 1 and Engine 2 from your own verified Verilog/SystemVerilog designs using strict syntax, duplicate, and leakage guards.",
)

store = get_contribution_store()
defect_eng = get_defect_engine()
synth_eng = get_synthesis_engine()
counts = store.summary_counts()

# 1. Plain-English How It Works banner cards
g1, g2, g3 = st.columns(3)
with g1:
    st.markdown(
        """
        <div class="soft-card soft-card-accent">
          <strong>1. Verified Labels Only</strong><br/>
          <small>Models only train on verified Yosys/Sky130 metrics or verified defect labels—never unlabelled guesses.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
with g2:
    st.markdown(
        """
        <div class="soft-card soft-card-blue">
          <strong>2. Automatic Quality Gate</strong><br/>
          <small>Every uploaded file is parsed, checked for syntax errors, deduplicated via normalized SHA-256, and guarded against eval-set leakage.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
with g3:
    st.markdown(
        """
        <div class="soft-card">
          <strong>3. Safe Adaptation &amp; Reset</strong><br/>
          <small>Uses replay anchors so models never forget general RTL behavior, with 1-click reset back to base pretrained models anytime.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Live Queue KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Engine 2 Validated Queue", counts["engine2"]["validated"])
k2.metric("Engine 2 Pending Retrain", counts["engine2"]["untrained"])
k3.metric("Engine 1 Validated Queue", counts["engine1"]["validated"])
k4.metric("Engine 1 Pending Retrain", counts["engine1"]["untrained"])

tab_single, tab_batch, tab_train = st.tabs(
    [
        "1. Submit Single Uploaded RTL",
        "2. Batch Upload (.v/.sv + CSV)",
        "3. Run Training, Metrics & Queue",
    ]
)

# ------------------------------------------------------------------ TAB 1: SINGLE UPLOAD
with tab_single:
    st.subheader("Submit One Verified RTL Design")
    src_mode = st.radio(
        "Choose RTL source",
        options=["Upload a new .v / .sv file", "Use currently active design from session"],
        horizontal=True,
    )

    pr_dict = None
    design_label = None
    if src_mode == "Upload a new .v / .sv file":
        up_file = st.file_uploader("Upload Verilog (.v) or SystemVerilog (.sv)", type=["v", "sv"], key="train_single_up")
        if up_file is not None:
            ok_p, bundle_p, errs_p = ContributedDatasetStore.parse_rtl_for_training(up_file.getvalue(), up_file.name)
            if not ok_p:
                st.error("; ".join(errs_p))
            else:
                pr_dict = bundle_p["parse_result"]
                design_label = pr_dict["source_name"]
                st.caption(
                    f"Parsed `{design_label}` • status: `{pr_dict['parse_status']}` • "
                    f"modules: {pr_dict['features']['num_modules']} • code lines: {pr_dict['features']['code_lines']}"
                )
    else:
        active = get_active_analysis()
        if active and active.get("ok"):
            pr_dict = active["parse_result"]
            design_label = active["design_name"]
            st.caption(
                f"Active design: `{design_label}` • status: `{pr_dict['parse_status']}` • "
                f"code lines: {pr_dict['features']['code_lines']}"
            )
        else:
            st.info("No active design loaded in session yet. Switch to upload above or load an example in the sidebar.")

    if pr_dict and design_label:
        if pr_dict.get("parse_status") in {"syntax_error", "empty_or_unreadable"}:
            st.warning("This RTL has syntax/readability errors and will be excluded from model training until fixed.")
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                with st.form("single_e2_train_form"):
                    st.markdown("**Engine 2 — Verified Pre-Synthesis Labels (Yosys / Sky130)**")
                    c_a, c_b = st.columns(2)
                    val_cells = c_a.number_input("Cell count (>0)", min_value=0.0, value=0.0, step=1.0)
                    val_area = c_b.number_input("Area (µm², >0)", min_value=0.0, value=0.0, step=1.0)
                    val_delay = c_a.number_input("Critical delay (ns, >0)", min_value=0.0, value=0.0, step=0.05)
                    val_pwr = c_b.number_input("Static power (nW, >0)", min_value=0.0, value=0.0, step=1.0)
                    vsrc_e2 = st.text_input("Verification source", value="Yosys + Sky130 pre-synthesis run", key="single_vsrc_e2")
                    sub_e2 = st.form_submit_button("Validate & Queue for Engine 2", type="primary", width="stretch")

                if sub_e2:
                    res = store.add_engine2_sample(
                        design_name=design_label,
                        parse_dict=pr_dict,
                        targets={
                            "cell_count": val_cells if val_cells > 0 else None,
                            "area_um2": val_area if val_area > 0 else None,
                            "delay_ns": val_delay if val_delay > 0 else None,
                            "static_power_nw": val_pwr if val_pwr > 0 else None,
                        },
                        verification_source=vsrc_e2 or "User-verified synthesis",
                    )
                    if res["validation_status"] == "Validated":
                        st.success(f"Queued `{design_label}` (#{res['id']}) as Validated for Engine 2! Go to Tab 3 to retrain.")
                    else:
                        st.warning(f"Excluded by Data Quality Gate: `{res['rejection_reason']}`")

            with c_right:
                with st.form("single_e1_train_form"):
                    st.markdown("**Engine 1 — Verified Defect Classification Label**")
                    lbl = st.radio(
                        "Verified status",
                        options=[0, 1],
                        format_func=lambda x: "Verified Defect-Free (Clean)" if x == 0 else "Verified Defect / Buggy Pattern",
                        horizontal=True,
                    )
                    fam = st.selectbox("Fault family (when defective)", options=["(none)"] + ALLOWED_FAULT_FAMILIES)
                    vsrc_e1 = st.text_input("Verification method", value="Simulation / formal / RTL review", key="single_vsrc_e1")
                    sub_e1 = st.form_submit_button("Validate & Queue for Engine 1", type="primary", width="stretch")

                if sub_e1:
                    res = store.add_engine1_sample(
                        design_name=design_label,
                        parse_dict=pr_dict,
                        defect_label=int(lbl),
                        fault_family=None if (lbl == 0 or fam == "(none)") else fam,
                        verification_source=vsrc_e1 or "Verified review",
                    )
                    if res["validation_status"] == "Validated":
                        st.success(f"Queued `{design_label}` (#{res['id']}) as Validated for Engine 1! Go to Tab 3 to retrain.")
                    else:
                        st.warning(f"Excluded by Data Quality Gate: `{res['rejection_reason']}`")

# ------------------------------------------------------------------ TAB 2: BATCH UPLOAD
with tab_batch:
    st.subheader("Batch Upload Verified RTL Files + Label CSV")
    st.caption(
        "Upload multiple `.v`/`.sv` files, download a pre-filled CSV template matching your filenames, "
        "fill in your verified Engine 2 (`cell_count`, `area_um2`, `delay_ns`, `static_power_nw`) and/or "
        "Engine 1 (`defect_label` 0 or 1, optional `fault_family`) columns, and submit."
    )
    batch_rtl = st.file_uploader(
        "1. Select multiple RTL files (.v / .sv)",
        type=["v", "sv"],
        accept_multiple_files=True,
        key="batch_rtl_files",
    )

    if batch_rtl:
        tmpl_df = pd.DataFrame(
            [
                {
                    "filename": Path(f.name).name,
                    "cell_count": "",
                    "area_um2": "",
                    "delay_ns": "",
                    "static_power_nw": "",
                    "defect_label": "",
                    "fault_family": "",
                    "verification_source": "Yosys/Sky130 or Simulation Verified",
                }
                for f in batch_rtl
            ]
        )
        st.download_button(
            "Download Pre-Filled Label CSV Template",
            data=tmpl_df.to_csv(index=False).encode("utf-8"),
            file_name="rtl_verified_labels_template.csv",
            mime="text/csv",
        )

    csv_file = st.file_uploader("2. Upload filled verified label CSV", type=["csv"], key="batch_label_csv")

    if batch_rtl and csv_file and st.button("Audit & Stage Matching Batch Records", type="primary"):
        try:
            lbl_df = pd.read_csv(io.BytesIO(csv_file.getvalue()))
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            lbl_df = None

        if lbl_df is not None:
            if "filename" not in lbl_df.columns:
                st.error("CSV must contain a `filename` column matching your uploaded `.v`/`.sv` filenames.")
            else:
                by_name = {Path(f.name).name: f.getvalue() for f in batch_rtl}
                e2_ok = e2_exc = e1_ok = e1_exc = unmatched = 0
                for _, row in lbl_df.iterrows():
                    fname = str(row["filename"]).strip()
                    if fname not in by_name:
                        unmatched += 1
                        continue
                    ok_p, b_p, _ = ContributedDatasetStore.parse_rtl_for_training(by_name[fname], fname)
                    if not ok_p:
                        unmatched += 1
                        continue
                    pr_b = b_p["parse_result"]
                    vsrc = str(row.get("verification_source") or "Batch verified CSV upload")

                    has_e2_any = any(pd.notna(row.get(t)) and str(row.get(t)).strip() != "" for t in VERIFIED_TARGETS)
                    if has_e2_any:
                        t_map = {
                            t: (None if pd.isna(row.get(t)) or str(row.get(t)).strip() == "" else row.get(t))
                            for t in VERIFIED_TARGETS
                        }
                        r2 = store.add_engine2_sample(
                            design_name=fname, parse_dict=pr_b, targets=t_map, verification_source=vsrc
                        )
                        if r2["validation_status"] == "Validated":
                            e2_ok += 1
                        else:
                            e2_exc += 1

                    raw_dl = row.get("defect_label")
                    if pd.notna(raw_dl) and str(raw_dl).strip() != "":
                        try:
                            dl_int = int(float(raw_dl))
                        except (TypeError, ValueError):
                            dl_int = -1
                        raw_fam = row.get("fault_family")
                        fam_val = None if pd.isna(raw_fam) or str(raw_fam).strip() == "" else str(raw_fam).strip()
                        r1 = store.add_engine1_sample(
                            design_name=fname,
                            parse_dict=pr_b,
                            defect_label=dl_int,
                            fault_family=fam_val,
                            verification_source=vsrc,
                        )
                        if r1["validation_status"] == "Validated":
                            e1_ok += 1
                        else:
                            e1_exc += 1

                st.success(
                    f"Batch audit complete — **Engine 2:** {e2_ok} validated, {e2_exc} excluded | "
                    f"**Engine 1:** {e1_ok} validated, {e1_exc} excluded | Unmatched/unreadable files: {unmatched}."
                )

# ------------------------------------------------------------------ TAB 3: TRAIN & QUEUE
with tab_train:
    st.subheader("Adapt AI Models Independently")
    st.caption(
        "Engine 1 and Engine 2 are always trained separately on their own validated queues. "
        "Active dashboard predictions refresh automatically right after training completes."
    )

    col_e2_ctl, col_e1_ctl = st.columns(2)

    # Engine 2 Control Card
    with col_e2_ctl:
        st.markdown("### Engine 2: Pre-Synthesis Models (MetRex + Sky130)")
        st.caption(f"Current model version: `{synth_eng.get_status().get('version', 'unknown')}`")
        mode_opts_e2 = ["fast_incremental"] + (["full_merge"] if METREX_PROCESSED_CSV.exists() else [])
        sel_mode_e2 = st.selectbox(
            "Training strategy (Engine 2)",
            options=mode_opts_e2,
            format_func=lambda m: (
                "Fast Incremental Adaptation (< 3s, replay anchor + XGBoost warm-start)"
                if m == "fast_incremental"
                else "Full Dataset Merge & Held-Out Benchmark (~35s, 16,801 MetRex train + contributed)"
            ),
            key="e2_train_mode",
        )
        weight_e2 = st.slider("Emphasis weight on new verified designs (Engine 2)", 1.0, 12.0, 5.0, 0.5, key="e2_w")

        b_tr2, b_rst2 = st.columns(2)
        if b_tr2.button("Retrain Engine 2 Now", type="primary", width="stretch", disabled=(counts["engine2"]["validated"] == 0)):
            with st.spinner("Training Engine 2 on validated contributed designs..."):
                out2 = train_engine2_incremental(store, mode=sel_mode_e2, emphasis_weight=weight_e2)
            st.session_state["last_train_report_e2"] = out2
            if out2.get("ok"):
                reload_engines_and_refresh_active()
                st.success(f"Engine 2 updated ({out2['mode_used']}) → `{out2['version']}`")
            else:
                st.error(out2.get("message", "Engine 2 training failed."))

        if b_rst2.button("Reset Engine 2 to Base", width="stretch", disabled=not has_base_backup("synthesis_prediction")):
            r_out = reset_engine_to_base("synthesis_prediction", store=store)
            if r_out.get("ok"):
                reload_engines_and_refresh_active()
                st.session_state.pop("last_train_report_e2", None)
                st.success("Restored original pretrained MetRex Engine 2 models.")
            else:
                st.info(r_out.get("message"))

        rep2 = st.session_state.get("last_train_report_e2")
        if rep2 and rep2.get("ok"):
            rows_cmp = []
            for tgt, td in rep2["target_reports"].items():
                cb = td["contributed_before"]
                ca = td["contributed_after"]
                tb = td.get("heldout_test_before")
                ta = td.get("heldout_test_after")
                rows_cmp.append(
                    {
                        "Target": tgt,
                        "Samples": td["contributed_count"],
                        "Contrib MAE (Before → After)": f"{cb['mae']:.2f} → {ca['mae']:.2f}",
                        "Contrib MAPE% (Before → After)": f"{cb['mape_pct']:.1f}% → {ca['mape_pct']:.1f}%",
                        "MetRex Held-Out R²(log1p)": (
                            f"{tb['r2_log1p']:.4f} → {ta['r2_log1p']:.4f}" if tb and ta else "Not Evaluated (anchor mode)"
                        ),
                    }
                )
            if rows_cmp:
                st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)

    # Engine 1 Control Card
    with col_e1_ctl:
        st.markdown("### Engine 1: Defect Pattern Models (VeriBugBench)")
        st.caption(f"Current model version: `{defect_eng.get_status().get('version', 'unknown')}`")
        mode_opts_e1 = ["fast_incremental"] + (["full_merge"] if VERIBUGBENCH_PROCESSED_CSV.exists() else [])
        sel_mode_e1 = st.selectbox(
            "Training strategy (Engine 1)",
            options=mode_opts_e1,
            format_func=lambda m: (
                "Fast Incremental Adaptation (< 2s, replay anchor + balanced gradient boosting)"
                if m == "fast_incremental"
                else "Full Dataset Merge (~10s, VeriBugBench train + contributed)"
            ),
            key="e1_train_mode",
        )
        weight_e1 = st.slider("Emphasis weight on new verified designs (Engine 1)", 1.0, 12.0, 4.0, 0.5, key="e1_w")

        b_tr1, b_rst1 = st.columns(2)
        if b_tr1.button("Retrain Engine 1 Now", type="primary", width="stretch", disabled=(counts["engine1"]["validated"] == 0)):
            with st.spinner("Training Engine 1 on validated contributed designs..."):
                out1 = train_engine1_incremental(store, mode=sel_mode_e1, emphasis_weight=weight_e1)
            st.session_state["last_train_report_e1"] = out1
            if out1.get("ok"):
                reload_engines_and_refresh_active()
                st.success(f"Engine 1 updated ({out1['mode_used']}) → `{out1['version']}`")
            else:
                st.error(out1.get("message", "Engine 1 training failed."))

        if b_rst1.button("Reset Engine 1 to Base", width="stretch", disabled=not has_base_backup("defect_detection")):
            r1_out = reset_engine_to_base("defect_detection", store=store)
            if r1_out.get("ok"):
                reload_engines_and_refresh_active()
                st.session_state.pop("last_train_report_e1", None)
                st.success("Restored original pretrained VeriBugBench Engine 1 models.")
            else:
                st.info(r1_out.get("message"))

        rep1 = st.session_state.get("last_train_report_e1")
        if rep1 and rep1.get("ok"):
            br = rep1["binary_report"]
            st.markdown(
                f"- **Uploaded Designs Binary Accuracy:** `{br['contributed_acc_before']:.1%}` → **`{br['contributed_acc_after']:.1%}`**"
            )
            ae = br.get("anchor_eval")
            if ae:
                st.markdown(
                    f"- **Anchor / Base Balanced Accuracy:** `{ae['base_bal_acc_before']:.4f}` → **`{ae['base_bal_acc_after']:.4f}`**"
                )
            mcr = rep1.get("multiclass_report")
            if mcr:
                st.markdown(
                    f"- **Fault-Family Accuracy ({mcr['contributed_mutants']} defects):** "
                    f"`{mcr['contributed_acc_before']:.1%}` → **`{mcr['contributed_acc_after']:.1%}`**"
                )

    st.markdown("---")
    st.subheader("Audited Contributed Queue Inspector")
    q_e2_rows = store.list_engine2()
    q_e1_rows = store.list_engine1()

    qt2, qt1 = st.tabs([f"Engine 2 Queue ({len(q_e2_rows)})", f"Engine 1 Queue ({len(q_e1_rows)})"])
    with qt2:
        if q_e2_rows:
            df_q2 = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Design": r["design_name"],
                        "Audit Status": r["validation_status"],
                        "Trained": "Yes" if r["trained_flag"] else "Pending",
                        "Cells": r["cell_count"],
                        "Area (µm²)": r["area_um2"],
                        "Delay (ns)": r["delay_ns"],
                        "Leakage (nW)": r["static_power_nw"],
                        "Notes / Reason": r["rejection_reason"] or r["verification_source"],
                    }
                    for r in q_e2_rows
                ]
            )
            st.dataframe(df_q2, width="stretch", hide_index=True)
            if st.button("Clear Engine 2 Queue"):
                store.clear_engine_queue("synthesis_prediction")
                st.rerun()
        else:
            st.caption("No Engine 2 submissions yet.")

    with qt1:
        if q_e1_rows:
            df_q1 = pd.DataFrame(
                [
                    {
                        "ID": r["id"],
                        "Design": r["design_name"],
                        "Audit Status": r["validation_status"],
                        "Trained": "Yes" if r["trained_flag"] else "Pending",
                        "Label": "Defect (1)" if r["defect_label"] == 1 else "Clean (0)",
                        "Fault Family": r["fault_family"] or "—",
                        "Notes / Reason": r["rejection_reason"] or r["verification_source"],
                    }
                    for r in q_e1_rows
                ]
            )
            st.dataframe(df_q1, width="stretch", hide_index=True)
            if st.button("Clear Engine 1 Queue"):
                store.clear_engine_queue("defect_detection")
                st.rerun()
        else:
            st.caption("No Engine 1 submissions yet.")
