"""Page 4: Early Synthesis Estimates (Engine 2 — Beginner-Friendly)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.state import get_active_analysis, get_synthesis_engine, render_sidebar_status
from app.components.ui import (
    inject_theme,
    plot_explanation_bar,
    render_empty_design_prompt,
    render_familiarity_badge,
    render_hero,
)
from backend.report_generation import build_json_bytes

PLAIN_TARGET_HELP = {
    "total_power": "Estimated total power consumption in CircuitNet 3.0 reference units.",
    "cell_count": "Estimated number of standard logic cells after synthesis.",
    "max_at": "Estimated arrival time of the slowest signal endpoint.",
    "wns": "Worst Negative Slack: negative values indicate paths slower than the reference clock target.",
    "tns": "Total Negative Slack: sum of timing slack across failing paths.",
    "max_cell_delay": "Estimated slowest single-gate arc delay.",
    "mean_cell_delay": "Estimated average gate arc delay across the circuit.",
}

st.set_page_config(page_title="Synthesis Estimates — RTL Insight AI", page_icon="⚡", layout="wide")
inject_theme()
render_sidebar_status()

render_hero(
    "Early Synthesis Performance Estimates",
    "Preview estimated power, logic cell count, and timing behavior before running lengthy EDA synthesis flows.",
)

eng = get_synthesis_engine()
if not eng.is_available():
    st.info("**Synthesis estimation models are currently unavailable in this environment.**")
    err_msg = eng.get_status().get("load_error")
    if err_msg:
        with st.expander("Technical Details"):
            st.code(err_msg)
    st.stop()

active = get_active_analysis()
if not active or not active.get("ok"):
    render_empty_design_prompt("Select a design to estimate early synthesis metrics.")
    st.stop()

res = active["synthesis_result"]
st.caption(f"Estimating hardware metrics for **{active['design_name']}**")

if res.get("status") == "parse_failed_not_predicted":
    st.warning("Fix the syntax issues on **Upload & Analyze** first so synthesis metrics can be estimated.")
    st.stop()
if res.get("status") != "ok":
    st.info(f"Synthesis estimates unavailable: {res.get('message', res.get('status'))}")
    st.stop()

render_familiarity_badge(res.get("ood"), "Circuit Structure Match")

preds = res.get("predictions") or {}

# 1. Clean 4-Card Headline Metrics
k_cols = st.columns(4)
headline = [
    ("total_power", "Estimated Power", "ref. units"),
    ("cell_count", "Estimated Cells", "cells"),
    ("max_cell_delay", "Max Cell Delay", "ref. time"),
    ("mean_cell_delay", "Mean Cell Delay", "ref. time"),
]
for col, (key, title, unit_lbl) in zip(k_cols, headline):
    with col:
        if key in preds:
            v = preds[key]["predicted_value"]
            fmt = f"{v:,.0f}" if key == "cell_count" else f"{v:.3f}"
            st.metric(title, f"{fmt}", help=PLAIN_TARGET_HELP.get(key, ""))
            st.caption(unit_lbl)
        else:
            st.metric(title, "Unavailable")

st.markdown("---")

# 2. Full Breakdown Table
st.subheader("All Supported Metrics & Typical Ranges")
rows = []
for tgt, info in preds.items():
    iv = info.get("interval_p10_p90") or {}
    rows.append(
        {
            "Metric": info["display_name"],
            "Estimate": round(float(info["predicted_value"]), 4),
            "Typical Low (p10)": round(float(iv.get("lower", 0)), 4),
            "Typical High (p90)": round(float(iv.get("upper", 0)), 4),
            "What It Means": PLAIN_TARGET_HELP.get(tgt, ""),
        }
    )
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# 3. Interactive Target Inspector
st.markdown("---")
st.subheader("Explore What Drives Each Estimate")
if preds:
    chosen = st.selectbox(
        "Choose a metric to inspect its expected range and top RTL drivers",
        options=list(preds.keys()),
        format_func=lambda k: f"{preds[k]['display_name']} — {preds[k]['predicted_value']}",
    )
    info = preds[chosen]
    iv = info["interval_p10_p90"]
    c1, c2 = st.columns([1, 1.7])
    with c1:
        val = float(info["predicted_value"])
        lo = float(iv["lower"])
        hi = float(iv["upper"])
        fig_iv = go.Figure(
            go.Scatter(
                x=[info["display_name"]],
                y=[val],
                mode="markers",
                marker=dict(size=15, color="#0d9488"),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[max(0.0, hi - val)],
                    arrayminus=[max(0.0, val - lo)],
                    thickness=3,
                    width=12,
                    color="#1b4965",
                ),
            )
        )
        fig_iv.update_layout(
            title="Estimate & Typical Expected Range",
            yaxis_title="Dataset-Native Units",
            height=320,
            template="plotly_white",
        )
        st.plotly_chart(fig_iv, width="stretch")
    with c2:
        fig_exp = plot_explanation_bar(info["explanation"], f"Top RTL Drivers — {info['display_name']}")
        if fig_exp:
            st.plotly_chart(fig_exp, width="stretch")

with st.expander("About Reference Units, Unavailable Area & Model Scope"):
    st.markdown(
        f"""
        - **Reference Conditions:** {res.get('disclaimer')}
        - **Silicon Area:** Physical silicon area (µm²) is not available because the public CircuitNet 3.0 release excludes standard-cell `.lib` area tables. Estimated **Cell Count** serves as a structural size indicator instead.
        - **Expected Ranges:** Low/High (`p10–p90`) ranges are empirical uncertainty bounds derived from 5-fold cross-validation residuals, not formal signoff guarantees.
        """
    )

st.download_button(
    "Download Synthesis Estimates (JSON)",
    data=build_json_bytes(res),
    file_name=f"{active['design_name']}_synthesis_report.json",
    mime="application/json",
)
