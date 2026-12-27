"""Shared backend service loaders, sample-design loader, and session helpers."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.defect_detection import DefectDetectionEngine
from backend.online_training import ContributedDatasetStore
from backend.quality_assessment import assess_rtl_quality
from backend.report_generation import AnalysisHistoryStore
from backend.rtl_parser import parse_rtl_source, validate_uploaded_bytes
from backend.synthesis_prediction import SynthesisPredictionEngine

EXAMPLES_DIR = ROOT / "examples"

BUILTIN_EXAMPLES: dict[str, dict[str, str]] = {
    "counter8.v": {
        "label": "8-Bit Counter (Clean Verilog)",
        "desc": "Clean synchronous counter with async reset — great baseline example.",
    },
    "style_review.v": {
        "label": "Style Review Example (4 Hints)",
        "desc": "Contains common RTL coding pitfalls to showcase improvement suggestions.",
    },
    "alu_slice.sv": {
        "label": "8-Bit ALU Slice (SystemVerilog)",
        "desc": "Combinational + sequential SystemVerilog ALU using always_comb & always_ff.",
    },
    "broken_syntax.v": {
        "label": "Broken Syntax Example",
        "desc": "Demonstrates safe syntax validation before AI analysis.",
    },
}


@st.cache_resource(show_spinner=False)
def get_defect_engine() -> DefectDetectionEngine:
    return DefectDetectionEngine()


@st.cache_resource(show_spinner=False)
def get_synthesis_engine() -> SynthesisPredictionEngine:
    return SynthesisPredictionEngine()


@st.cache_resource(show_spinner=False)
def get_history_store() -> AnalysisHistoryStore:
    return AnalysisHistoryStore()


@st.cache_resource(show_spinner=False)
def get_contribution_store() -> ContributedDatasetStore:
    return ContributedDatasetStore()


def reload_engines_and_refresh_active() -> None:
    """Clear cached AI engines after retraining and refresh active design predictions."""
    get_defect_engine.clear()
    get_synthesis_engine.clear()
    active = get_active_analysis()
    if active and active.get("ok") and active.get("source_text"):
        refreshed = run_full_analysis(
            active["source_text"].encode("utf-8"),
            active["design_name"],
            save_to_history=False,
        )
        if refreshed.get("ok"):
            set_active_analysis(refreshed)


def run_full_analysis(
    data: bytes,
    filename: str,
    save_to_history: bool = True,
) -> dict[str, Any]:
    """Validate, parse, and independently run both engines + quality assessment."""
    val = validate_uploaded_bytes(data, filename)
    if not val.is_valid:
        return {
            "ok": False,
            "validation": val.to_summary_dict(),
            "errors": val.errors,
            "warnings": val.warnings,
        }

    pr = parse_rtl_source(val.text, source_name=val.sanitized_filename, file_size_bytes=val.size_bytes)
    pr.sha256 = val.sha256
    pr.encoding_used = val.encoding_used
    pr.warnings = val.warnings

    try:
        defect_eng = get_defect_engine()
        defect_res = defect_eng.predict_from_source(val.text, val.sanitized_filename)
    except Exception as exc:
        defect_res = {"status": "engine_error", "message": str(exc)}

    try:
        synth_eng = get_synthesis_engine()
        synth_res = synth_eng.predict_from_source(val.text, val.sanitized_filename)
    except Exception as exc:
        synth_res = {"status": "engine_error", "message": str(exc)}

    quality_res = assess_rtl_quality(pr, defect_res, synth_res)

    history_id = None
    if save_to_history:
        try:
            store = get_history_store()
            history_id = store.save_analysis(
                design_id=val.sanitized_filename,
                sha256=val.sha256,
                parse_status=pr.parse_status,
                defect_result=defect_res,
                synthesis_result=synth_res,
                quality_result=quality_res,
                features_summary={
                    "modules": pr.features.get("num_modules", 0),
                    "code_lines": pr.features.get("code_lines", 0),
                    "ports": pr.features.get("num_ports", 0),
                    "complexity": pr.features.get("structural_complexity_score", 0),
                    "lint_hints": len(pr.suspicious_patterns),
                },
            )
        except Exception:
            history_id = None

    return {
        "ok": True,
        "design_name": val.sanitized_filename,
        "source_text": val.text,
        "validation": val.to_summary_dict(),
        "parse_result": pr.to_dict(),
        "defect_result": defect_res,
        "synthesis_result": synth_res,
        "quality_result": quality_res,
        "history_id": history_id,
    }


def load_example_analysis(filename: str, save_to_history: bool = False) -> dict[str, Any]:
    """Load and analyze one of the built-in sample RTL designs."""
    p = EXAMPLES_DIR / filename
    if not p.exists():
        return {"ok": False, "errors": [f"Sample file not found: {filename}"]}
    return run_full_analysis(p.read_bytes(), p.name, save_to_history=save_to_history)


def get_active_analysis() -> dict[str, Any] | None:
    return st.session_state.get("active_analysis")


def set_active_analysis(bundle: dict[str, Any]) -> None:
    st.session_state["active_analysis"] = bundle


def _safe_page_link(page_rel: str, label: str, icon: str) -> None:
    """Render st.page_link cleanly even during isolated AppTest single-file runs."""
    try:
        st.page_link(page_rel, label=label, icon=icon, width="stretch")
    except Exception:
        pass


def render_sidebar_status() -> None:
    """Engaging custom sidebar focused strictly on AI Models & Results windows."""
    with st.sidebar:
        # 1. Brand header with live model readiness pill
        d_ok = get_defect_engine().is_available()
        s_ok = get_synthesis_engine().is_available()
        online_cnt = int(d_ok) + int(s_ok)
        dot_color = "#2dd4bf" if online_cnt == 2 else ("#fbbf24" if online_cnt == 1 else "#94a3b8")
        st.markdown(
            f"""
            <a href="/" target="_self" style="text-decoration:none;">
              <div class="sb-brand">
                <div class="sb-brand-title">RTL Insight AI</div>
                <div class="sb-brand-sub">
                  <span style="color:{dot_color};">●</span> {online_cnt}/2 AI Engines Ready &bull; Sky130 Pre-Synth
                </div>
              </div>
            </a>
            """,
            unsafe_allow_html=True,
        )

        # 2. Focused Sidebar Navigation: AI Models + Results Only
        st.markdown('<div class="sb-sec-label">AI Models</div>', unsafe_allow_html=True)
        _safe_page_link("pages/2_Defect_Detection.py", "Defect Detection Model", "🛡️")
        _safe_page_link("pages/3_Synthesis_Prediction.py", "Pre-Synthesis PPA Model", "⚡")
        _safe_page_link("pages/8_Train_and_Improve_Models.py", "Train & Improve Models", "🧠")

        st.markdown('<div class="sb-sec-label">Results & Reports</div>', unsafe_allow_html=True)
        _safe_page_link("pages/1_RTL_Upload_and_Validation.py", "RTL Upload & Parse Results", "📤")
        _safe_page_link("pages/5_RTL_Quality_Assessment.py", "Quality & Risk Results", "✅")
        _safe_page_link("pages/4_Design_Comparison.py", "Design Comparison Results", "⚖️")
        _safe_page_link("pages/7_Reports_and_History.py", "Reports & Analysis History", "📄")

        # 3. Live Active Design Scorecard
        st.markdown('<div class="sb-sec-label">Active Design</div>', unsafe_allow_html=True)
        active = get_active_analysis()
        if active and active.get("ok"):
            qa = active.get("quality_result") or {}
            sr = active.get("synthesis_result") or {}
            preds = sr.get("predictions") or {}
            cells_val = (preds.get("cell_count") or {}).get("predicted_value")
            cells_str = f"{cells_val:.1f}" if isinstance(cells_val, (int, float)) else "—"
            score_val = qa.get("transparent_checklist_index", "—")
            prio = (qa.get("risk_analysis") or {}).get("review_priority", "Ready")
            st.markdown(
                f"""
                <div class="sb-active-card">
                  <div style="font-weight:700;font-size:0.9rem;color:#ffffff;word-break:break-all;">
                    {active['design_name']}
                  </div>
                  <div style="font-size:0.73rem;color:#5eead4;margin-top:0.15rem;">{prio}</div>
                  <div class="sb-kpi-grid">
                    <div class="sb-kpi-box">
                      <div class="sb-kpi-val">{score_val}/100</div>
                      <div class="sb-kpi-lbl">Quality Index</div>
                    </div>
                    <div class="sb-kpi-box">
                      <div class="sb-kpi-val">{cells_str}</div>
                      <div class="sb-kpi-lbl">Sky130 Cells</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sb-active-card">
                  <div style="font-weight:600;font-size:0.84rem;color:#f8fafc;">No RTL loaded yet</div>
                  <div style="font-size:0.73rem;color:#94a3b8;margin-top:0.2rem;">
                    Load a quick sample below or open <b>RTL Upload &amp; Parse Results</b>.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 4. Interactive Sample Switcher
        ex_names = [fn for fn in BUILTIN_EXAMPLES if (EXAMPLES_DIR / fn).exists()]
        if ex_names:
            pick = st.selectbox(
                "Quick sample RTL",
                options=ex_names,
                format_func=lambda f: BUILTIN_EXAMPLES[f]["label"],
                key="sidebar_sample_pick",
            )
            if st.button("Analyze Sample", key="sidebar_load_btn", width="stretch"):
                res = load_example_analysis(pick, save_to_history=False)
                if res.get("ok"):
                    set_active_analysis(res)
                    st.rerun()
