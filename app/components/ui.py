"""Reusable Streamlit styling and Plotly visualization helpers."""
from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(120deg, #102a43 0%, #1b4965 55%, #2c7fb8 100%);
            color: #ffffff;
            padding: 1.4rem 1.8rem;
            border-radius: 12px;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            opacity: 0.92;
            font-size: 0.98rem;
        }
        .status-card {
            background: #f4f7fa;
            border: 1px solid #d9e2ec;
            border-left: 5px solid #1b4965;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.8rem;
        }
        .status-ok { border-left-color: #2a9d8f; }
        .status-warn { border-left-color: #e9c46a; }
        .status-err { border-left-color: #e76f51; }
        .badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .badge-ok { background: #d4f4ee; color: #16655b; }
        .badge-warn { background: #fdf3d0; color: #7c5c00; }
        .badge-err { background: #fbe1db; color: #8c2d19; }
        .badge-info { background: #dceefa; color: #1b4965; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="main-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_ood_banner(ood: dict[str, Any] | None, label: str = "Distribution Check") -> None:
    if not ood:
        return
    status = ood.get("ood_status", "unknown")
    msg = ood.get("message", "")
    oor = ood.get("out_of_range_features") or []
    detail = f" Out-of-range features: `{', '.join(oor[:6])}`" if oor else ""
    if status == "in_distribution":
        st.success(f"**{label}: In-Distribution** — {msg}")
    elif status == "borderline":
        st.warning(f"**{label}: Borderline** — {msg}{detail}")
    else:
        st.error(f"**{label}: Out-of-Distribution** — {msg}{detail}")


def plot_explanation_bar(explanation: dict[str, Any], title: str) -> go.Figure | None:
    contribs = explanation.get("top_contributions") or []
    if not contribs:
        return None
    items = list(reversed(contribs))
    features = [c["feature"] for c in items]
    vals = [float(c["contribution"]) for c in items]
    colors = ["#2c7fb8" if v >= 0 else "#d95f0e" for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=features,
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{title} ({explanation.get('method', '')})",
        xaxis_title="Feature Contribution (Model Behavior, Not Causation)",
        height=320,
        margin=dict(l=20, r=20, t=42, b=35),
        template="plotly_white",
    )
    return fig
