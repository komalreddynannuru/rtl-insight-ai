"""Shared backend service loaders and active-design session helpers for Streamlit."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.defect_detection import DefectDetectionEngine
from backend.quality_assessment import assess_rtl_quality
from backend.report_generation import AnalysisHistoryStore
from backend.rtl_parser import parse_rtl_source, validate_uploaded_bytes
from backend.synthesis_prediction import SynthesisPredictionEngine


@st.cache_resource(show_spinner=False)
def get_defect_engine() -> DefectDetectionEngine:
    return DefectDetectionEngine()


@st.cache_resource(show_spinner=False)
def get_synthesis_engine() -> SynthesisPredictionEngine:
    return SynthesisPredictionEngine()


@st.cache_resource(show_spinner=False)
def get_history_store() -> AnalysisHistoryStore:
    return AnalysisHistoryStore()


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

    # Run Engine 1 and Engine 2 independently with graceful fault isolation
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
        "source_text": val.text,  # kept in session memory only, NOT written to SQLite!
        "validation": val.to_summary_dict(),
        "parse_result": pr.to_dict(),
        "defect_result": defect_res,
        "synthesis_result": synth_res,
        "quality_result": quality_res,
        "history_id": history_id,
    }


def get_active_analysis() -> dict[str, Any] | None:
    return st.session_state.get("active_analysis")


def set_active_analysis(bundle: dict[str, Any]) -> None:
    st.session_state["active_analysis"] = bundle
