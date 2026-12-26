"""Independent inference service for Engine 1: RTL Defect Detection.

Degrades gracefully when model files are missing — never crashes and never
fabricates predictions. Explicitly distinguishes syntax errors, heuristic
coding patterns, and ML similarity scores against synthetic mutations.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.defect_detection.config import (
    BINARY_MODEL_FILE,
    BINARY_OOD_FILE,
    BINARY_PREP_FILE,
    DEFECT_ENGINE_DISCLAIMER,
    METADATA_FILE,
    MODEL_DIR,
    MULTICLASS_MODEL_FILE,
    MULTICLASS_OOD_FILE,
    MULTICLASS_PREP_FILE,
)
from backend.explainability import explain_single_prediction
from backend.feature_extraction import validate_feature_vector
from backend.preprocessing import TabularPreprocessor
from backend.rtl_parser import parse_rtl_source
from backend.uncertainty import FeatureOODDetector


class DefectDetectionEngine:
    """Real-time inference wrapper for Engine 1 (Defect Detection)."""

    def __init__(self, model_dir: str | Path = MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self.metadata: dict[str, Any] = {}
        self.binary_model: Any = None
        self.binary_prep: TabularPreprocessor | None = None
        self.binary_ood: FeatureOODDetector | None = None
        self.mc_model: Any = None
        self.mc_le: Any = None
        self.mc_prep: TabularPreprocessor | None = None
        self.mc_ood: FeatureOODDetector | None = None
        self._load_error: str | None = None
        self._load()

    def _load(self) -> None:
        meta_p = self.model_dir / METADATA_FILE
        if not meta_p.exists():
            self._load_error = f"Metadata file not found in {self.model_dir}"
            return
        errors: list[str] = []
        try:
            self.metadata = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception as exc:
            self._load_error = f"metadata.json: {exc}"
            return

        if (self.model_dir / BINARY_MODEL_FILE).exists():
            try:
                self.binary_model = joblib.load(self.model_dir / BINARY_MODEL_FILE)
                self.binary_prep = TabularPreprocessor.load(self.model_dir / BINARY_PREP_FILE)
                self.binary_ood = FeatureOODDetector.load(self.model_dir / BINARY_OOD_FILE)
            except Exception as exc:
                errors.append(f"binary: {exc}")

        if (self.model_dir / MULTICLASS_MODEL_FILE).exists():
            try:
                bundle = joblib.load(self.model_dir / MULTICLASS_MODEL_FILE)
                self.mc_model = bundle["model"]
                self.mc_le = bundle["label_encoder"]
                self.mc_prep = TabularPreprocessor.load(self.model_dir / MULTICLASS_PREP_FILE)
                self.mc_ood = FeatureOODDetector.load(self.model_dir / MULTICLASS_OOD_FILE)
            except Exception as exc:
                errors.append(f"multiclass: {exc}")

        if errors:
            self._load_error = "; ".join(errors)

    def is_available(self) -> bool:
        return self.binary_model is not None or self.mc_model is not None

    def get_status(self) -> dict[str, Any]:
        return {
            "engine": "defect_detection",
            "available": self.is_available(),
            "binary_available": self.binary_model is not None,
            "multiclass_available": self.mc_model is not None,
            "version": self.metadata.get("version"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "dataset": self.metadata.get("dataset"),
            "load_error": self._load_error,
        }

    def predict_from_features(self, features: dict[str, Any], schema_version: str = "1.0.0") -> dict[str, Any]:
        if not self.is_available():
            return {
                "status": "model_not_available",
                "message": "Defect Detection model artifacts are not available. Train Engine 1 first.",
                "load_error": self._load_error,
            }
        ok, errs = validate_feature_vector(features, schema_version)
        if not ok:
            return {"status": "invalid_features", "errors": errs}

        X_raw = pd.DataFrame([features])
        out: dict[str, Any] = {
            "status": "ok",
            "disclaimer": DEFECT_ENGINE_DISCLAIMER,
            "model_version": self.metadata.get("version"),
            "dataset": self.metadata.get("dataset"),
        }

        if self.binary_model is not None and self.binary_prep is not None:
            Xb = self.binary_prep.transform(X_raw)
            pred_b = int(self.binary_model.predict(Xb)[0])
            proba_b = (
                self.binary_model.predict_proba(Xb)[0]
                if hasattr(self.binary_model, "predict_proba")
                else None
            )
            p_mut = float(proba_b[1]) if proba_b is not None and len(proba_b) > 1 else None
            ood_b = self.binary_ood.assess(Xb) if self.binary_ood is not None else None
            exp_b = explain_single_prediction(
                self.binary_model,
                Xb,
                self.binary_prep.selected_columns_,
                raw_features=features,
                target_class_index=pred_b,
            )
            out["binary_prediction"] = {
                "predicted_class": pred_b,
                "label": "synthetic_mutation_like" if pred_b == 1 else "clean_baseline_like",
                "model_name": self.metadata.get("binary_task", {}).get("selected_model"),
                "raw_mutant_score": round(p_mut, 4) if p_mut is not None else None,
                "uncertainty_note": (
                    "Model score is uncalibrated and heavily affected by 26.7:1 synthetic "
                    "class imbalance — NOT a probability of a real-world hardware bug."
                ),
                "ood": ood_b,
                "explanation": exp_b,
            }

        if self.mc_model is not None and self.mc_prep is not None and self.mc_le is not None:
            Xm = self.mc_prep.transform(X_raw)
            pred_m = int(self.mc_model.predict(Xm)[0])
            family = str(self.mc_le.inverse_transform([pred_m])[0])
            proba_m = (
                self.mc_model.predict_proba(Xm)[0]
                if hasattr(self.mc_model, "predict_proba")
                else None
            )
            scores_map = (
                {
                    str(cls): round(float(p), 4)
                    for cls, p in sorted(
                        zip(self.mc_le.classes_, proba_m), key=lambda kv: kv[1], reverse=True
                    )
                }
                if proba_m is not None
                else {}
            )
            ood_m = self.mc_ood.assess(Xm) if self.mc_ood is not None else None
            exp_m = explain_single_prediction(
                self.mc_model,
                Xm,
                self.mc_prep.selected_columns_,
                raw_features=features,
                target_class_index=pred_m,
            )
            out["fault_family_prediction"] = {
                "predicted_family": family,
                "model_name": self.metadata.get("multiclass_task", {}).get("selected_model"),
                "class_scores": scores_map,
                "uncertainty_note": (
                    "Scores reflect relative similarity across 6 synthetic mutation families "
                    "assuming the design resembles a VeriBugBench-style mutant."
                ),
                "ood": ood_m,
                "explanation": exp_m,
            }

        return out

    def predict_from_source(self, source: str, source_name: str = "<uploaded.v>") -> dict[str, Any]:
        """Parse RTL source and run defect analysis (never treats syntax errors as bugs)."""
        pr = parse_rtl_source(source, source_name=source_name)
        base = {
            "source_name": source_name,
            "parse_status": pr.parse_status,
            "syntax_errors": pr.syntax_errors,
            "unsupported_constructs": pr.unsupported_constructs,
            "modules": pr.modules,
            "suspicious_patterns": pr.suspicious_patterns,
        }
        if pr.parse_status in ("syntax_error", "empty_or_unreadable"):
            return {
                **base,
                "status": "parse_failed_not_defect_scored",
                "message": (
                    "RTL file has syntax or readability errors. Fix syntax errors first; "
                    "syntax errors are NOT classified as functional defects."
                ),
            }
        pred = self.predict_from_features(pr.features, pr.schema_version)
        return {**base, **pred}
