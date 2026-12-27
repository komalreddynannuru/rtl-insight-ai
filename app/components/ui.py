"""Modern, clean, beginner-friendly UI components and Plotly helpers."""
from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

FRIENDLY_FEATURE_NAMES: dict[str, str] = {
    "num_modules": "Module count",
    "num_inputs": "Input ports",
    "num_outputs": "Output ports",
    "num_inouts": "Bidirectional ports",
    "num_ports": "Total ports",
    "num_registers": "Declared registers (reg)",
    "num_wires": "Declared wires",
    "num_logic_vars": "SystemVerilog logic signals",
    "num_always_blocks": "Procedural always blocks",
    "num_assign_stmts": "Continuous assignments",
    "num_blocking_assigns": "Blocking assignments (=)",
    "num_nonblocking_assigns": "Non-blocking assignments (<=)",
    "num_case_stmts": "Case statements",
    "num_if_stmts": "If conditions",
    "num_else_stmts": "Else branches",
    "op_arithmetic": "Arithmetic operators (+, -, *)",
    "op_logical": "Logical operators (&&, ||, !)",
    "op_comparison": "Comparison operators (==, <, >)",
    "op_bitwise": "Bitwise operators (&, |, ^, ~)",
    "op_shift": "Shift operators (<<, >>)",
    "op_ternary_mux": "Mux / ternary operators (?:)",
    "max_declared_width": "Widest signal (bits)",
    "avg_declared_width": "Average signal width (bits)",
    "total_declared_reg_bits": "Total register bits",
    "total_declared_wire_bits": "Total wire bits",
    "total_declared_port_bits": "Total port bits",
    "total_lines": "Total file lines",
    "code_lines": "Active RTL code lines",
    "comment_lines": "Comment lines",
    "max_nesting_depth": "Max control nesting depth",
    "cyclomatic_complexity_approx": "Branching complexity",
    "structural_complexity_score": "Structural complexity score",
    "operator_density": "Operator density per line",
    "reg_to_port_ratio": "Registers per port",
    "nonblocking_ratio": "Non-blocking ratio",
    "has_sequential": "Contains clocked logic",
    "has_combinational": "Contains combinational logic",
    "has_clock_edge": "Clock edge sensitivity",
    "has_async_reset": "Async reset signal",
    "has_fsm_pattern": "State-machine pattern",
    "has_counter_pattern": "Counter pattern",
}


def friendly_feature_label(name: str) -> str:
    return FRIENDLY_FEATURE_NAMES.get(name, name.replace("_", " ").capitalize())


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f2942 0%, #1b4965 55%, #0d9488 100%);
            color: #ffffff;
            padding: 1.6rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.4rem;
            box-shadow: 0 4px 16px rgba(15, 41, 66, 0.12);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0.45rem 0 0 0;
            opacity: 0.94;
            font-size: 1.0rem;
            line-height: 1.45;
            color: #f0f9ff;
        }
        .soft-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
        }
        .soft-card-accent {
            border-left: 4px solid #0d9488;
        }
        .soft-card-blue {
            border-left: 4px solid #1b4965;
        }
        .soft-card-amber {
            border-left: 4px solid #d97706;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .pill-green { background: #dcfce7; color: #166534; }
        .pill-blue { background: #dbeafe; color: #1e40af; }
        .pill-amber { background: #fef3c7; color: #92400e; }
        .pill-slate { background: #e2e8f0; color: #334155; }
        .step-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .step-num {
            display: inline-block;
            background: #1b4965;
            color: #ffffff;
            width: 26px;
            height: 26px;
            line-height: 26px;
            text-align: center;
            border-radius: 50%;
            font-weight: 700;
            font-size: 0.85rem;
            margin-bottom: 0.45rem;
        }
        /* Engaging custom sidebar theme */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1f33 0%, #102a43 52%, #0f2942 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 10px;
            padding: 0.42rem 0.7rem;
            margin-bottom: 0.28rem;
            transition: all 0.16s ease;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
            background: rgba(13, 148, 136, 0.24);
            border-color: rgba(45, 212, 191, 0.55);
            transform: translateX(2px);
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
            background: linear-gradient(90deg, rgba(13, 148, 136, 0.42), rgba(27, 73, 101, 0.55));
            border: 1px solid #2dd4bf;
            box-shadow: 0 2px 10px rgba(13, 148, 136, 0.22);
        }
        [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
            background-color: rgba(255, 255, 255, 0.08);
            border-color: rgba(255, 255, 255, 0.16);
            color: #f8fafc;
        }
        [data-testid="stSidebar"] .stButton button {
            background: linear-gradient(90deg, #0d9488, #1b4965);
            color: #ffffff;
            border: 1px solid rgba(45, 212, 191, 0.4);
            border-radius: 9px;
            font-weight: 600;
        }
        [data-testid="stSidebar"] .stButton button:hover {
            border-color: #5eead4;
            filter: brightness(1.08);
        }
        .sb-brand {
            background: linear-gradient(135deg, rgba(13, 148, 136, 0.26), rgba(27, 73, 101, 0.45));
            border: 1px solid rgba(94, 234, 212, 0.28);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.85rem;
        }
        .sb-brand-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #ffffff !important;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .sb-brand-sub {
            font-size: 0.74rem;
            color: #cbd5e1 !important;
            margin-top: 0.2rem;
        }
        .sb-sec-label {
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #5eead4 !important;
            margin: 0.75rem 0 0.38rem 0.15rem;
        }
        .sb-active-card {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 3px solid #2dd4bf;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            margin: 0.55rem 0 0.7rem 0;
        }
        .sb-kpi-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.45rem;
            margin-top: 0.45rem;
        }
        .sb-kpi-box {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 7px;
            padding: 0.35rem 0.5rem;
        }
        .sb-kpi-val {
            font-size: 0.95rem;
            font-weight: 700;
            color: #ffffff !important;
        }
        .sb-kpi-lbl {
            font-size: 0.68rem;
            color: #94a3b8 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_empty_design_prompt(page_hint: str) -> None:
    """Friendly empty state with 1-click sample buttons so visitors are never stuck."""
    from app.components.state import BUILTIN_EXAMPLES, EXAMPLES_DIR, load_example_analysis, set_active_analysis

    st.info(
        f"**No RTL design is currently loaded.** {page_hint} "
        "You can upload your own `.v` or `.sv` file on **RTL Upload and Validation**, "
        "or try one of our sample designs right now:"
    )
    cols = st.columns(3)
    quick = ["counter8.v", "style_review.v", "alu_slice.sv"]
    for col, fname in zip(cols, quick):
        if (EXAMPLES_DIR / fname).exists():
            with col:
                meta = BUILTIN_EXAMPLES[fname]
                if st.button(f"Try {meta['label']}", key=f"empty_{page_hint}_{fname}", width="stretch"):
                    res = load_example_analysis(fname, save_to_history=False)
                    if res.get("ok"):
                        set_active_analysis(res)
                        st.rerun()


def render_familiarity_badge(ood: dict[str, Any] | None, label: str = "Design Similarity to Training Data") -> None:
    """Present OOD checks calmly and clearly without alarming phrasing."""
    if not ood:
        return
    status = ood.get("ood_status", "unknown")
    if status == "in_distribution":
        st.success(f"**{label}: Good Match** — This design's structure looks similar to examples seen during training.")
    elif status == "borderline":
        st.info(
            f"**{label}: Moderate Match** — This design is slightly smaller, larger, or structured differently "
            "from typical training circuits, so estimates have wider uncertainty."
        )
    else:
        oor = ood.get("out_of_range_features") or []
        detail = f" Notable differences: {', '.join(friendly_feature_label(f) for f in oor[:4])}." if oor else ""
        st.warning(
            f"**{label}: Unusual Design Profile** — This design differs significantly from the training set.{detail} "
            "Use estimates as rough directional guidance only."
        )


def plot_explanation_bar(explanation: dict[str, Any], title: str) -> go.Figure | None:
    contribs = explanation.get("top_contributions") or []
    if not contribs:
        return None
    items = list(reversed(contribs))
    features = [friendly_feature_label(c["feature"]) for c in items]
    vals = [float(c["contribution"]) for c in items]
    colors = ["#0d9488" if v >= 0 else "#d97706" for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=features,
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Model impact: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Relative Impact on Model Output",
        height=320,
        margin=dict(l=20, r=20, t=42, b=35),
        template="plotly_white",
    )
    return fig
