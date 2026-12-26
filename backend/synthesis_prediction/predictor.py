"""Independent inference service for Engine 2: Synthesis Performance Prediction.

Degrades gracefully when model files are missing or a specific target model is
absent. Never fabricates unsupported metrics (e.g., silicon 'area').
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.explainability import explain_single_prediction
from backend.feature_extraction import validate_feature_vector
from backend.preprocessing import TabularPreprocessor
from backend.rtl_parser import parse_rtl_source
from backend.synthesis_prediction.config import (
    METADATA_FILE,
    MODEL_DIR,
    OOD_FILE,
    PREP_FILE,
    SYNTHESIS_ENGINE_DISCLAIMER,
    TARGET_METADATA,
    UNSUPPORTED_TARGETS,
)
from backend.uncertainty import FeatureOODDetector


class SynthesisPredictionEngine:
    """Real-time inference wrapper for Engine 2 (Synthesis Prediction)."""

    def __init__(self, model_dir: str | Path = MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self.metadata: dict[str, Any] = {}
        self.target_models: dict[str, Any] = {}
        self.target_preps: dict[str, TabularPreprocessor] = {}
        self.shared_prep: TabularPreprocessor | None = None
        self.ood: FeatureOODDetector | None = None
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

        if (self.model_dir / PREP_FILE).exists() and (self.model_dir / OOD_FILE).exists():
            try:
                self.shared_prep = TabularPreprocessor.load(self.model_dir / PREP_FILE)
                self.ood = FeatureOODDetector.load(self.model_dir / OOD_FILE)
            except Exception as exc:
                errors.append(f"ood_detector: {exc}")

        for target in self.metadata.get("supported_targets", []):
            mp = self.model_dir / f"{target}_model.joblib"
            pp = self.model_dir / f"{target}_preprocessor.joblib"
            if mp.exists() and pp.exists():
                try:
                    self.target_models[target] = joblib.load(mp)
                    self.target_preps[target] = TabularPreprocessor.load(pp)
                except Exception as exc:
                    errors.append(f"{target}: {exc}")

        if errors:
            self._load_error = "; ".join(errors)

    def is_available(self) -> bool:
        return len(self.target_models) > 0

    def get_status(self) -> dict[str, Any]:
        return {
            "engine": "synthesis_prediction",
            "available": self.is_available(),
            "supported_targets": sorted(self.target_models.keys()),
            "unsupported_targets": UNSUPPORTED_TARGETS,
            "version": self.metadata.get("version"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
            "dataset": self.metadata.get("dataset"),
            "load_error": self._load_error,
        }

    def predict_from_features(self, features: dict[str, Any], schema_version: str = "1.0.0") -> dict[str, Any]:
        if not self.is_available():
            return {
                "status": "model_not_available",
                "message": "Synthesis Prediction model artifacts are not available. Train Engine 2 first.",
                "load_error": self._load_error,
            }
        ok, errs = validate_feature_vector(features, schema_version)
        if not ok:
            return {"status": "invalid_features", "errors": errs}

        X_raw = pd.DataFrame([features])
        ood_info = None
        if self.shared_prep is not None and self.ood is not None:
            ood_info = self.ood.assess(self.shared_prep.transform(X_raw))

        predictions: dict[str, Any] = {}
        for target, model in self.target_models.items():
            prep = self.target_preps[target]
            tmeta = TARGET_METADATA.get(target, {})
            tinfo = self.metadata.get("targets", {}).get(target, {})
            Xt = prep.transform(X_raw)
            val = float(model.predict(Xt)[0])
            if tmeta.get("strictly_positive", False):
                val = max(val, 1e-6)

            # Empirical p10/p90 interval from 5-fold OOF residuals
            ri = tinfo.get("residual_interval_p10_p90", {})
            if (
                tinfo.get("use_log1p")
                and tmeta.get("strictly_positive", False)
                and ri.get("rel_residual_p10") is not None
                and ri.get("rel_residual_p90") is not None
            ):
                lo_val = max(0.0, val * (1.0 + float(ri["rel_residual_p10"])))
                hi_val = max(lo_val, val * (1.0 + float(ri["rel_residual_p90"])))
            else:
                lo_val = val + float(ri.get("abs_residual_p10", 0.0))
                hi_val = val + float(ri.get("abs_residual_p90", 0.0))
                if tmeta.get("strictly_positive", False):
                    lo_val = max(0.0, lo_val)

            # Unwrap TransformedTargetRegressor for TreeExplainer when possible
            inner_model = getattr(model, "regressor_", model)
            explanation = explain_single_prediction(
                inner_model,
                Xt,
                prep.selected_columns_,
                raw_features=features,
            )

            predictions[target] = {
                "display_name": tmeta.get("display_name", target),
                "predicted_value": round(val, 5),
                "unit": tmeta.get("unit", "unspecified"),
                "model_name": tinfo.get("selected_model"),
                "cv_r2": tinfo.get("selected_cv_metrics", {}).get("r2"),
                "interval_p10_p90": {
                    "lower": round(lo_val, 5),
                    "upper": round(hi_val, 5),
                    "method": ri.get("method"),
                    "note": "Empirical OOF residual band — not a formal coverage guarantee, especially for OOD inputs.",
                },
                "explanation": explanation,
            }

        return {
            "status": "ok",
            "model_version": self.metadata.get("version"),
            "dataset": self.metadata.get("dataset"),
            "technology_conditions": "CircuitNet 3.0 canonical unmutated synthesis flow (PDK/.lib & clock period omitted)",
            "disclaimer": SYNTHESIS_ENGINE_DISCLAIMER,
            "ood": ood_info,
            "predictions": predictions,
            "unsupported_targets": {
                t: "Unavailable — no verified ground-truth label in CircuitNet 3.0 public release."
                for t in UNSUPPORTED_TARGETS
            },
        }

    def predict_from_source(self, source: str, source_name: str = "<uploaded.v>") -> dict[str, Any]:
        pr = parse_rtl_source(source, source_name=source_name)
        base = {
            "source_name": source_name,
            "parse_status": pr.parse_status,
            "syntax_errors": pr.syntax_errors,
            "unsupported_constructs": pr.unsupported_constructs,
            "modules": pr.modules,
        }
        if pr.parse_status in ("syntax_error", "empty_or_unreadable"):
            return {
                **base,
                "status": "parse_failed_not_predicted",
                "message": "RTL file has syntax or readability errors. Fix syntax errors before predicting synthesis metrics.",
            }
        return {**base, **self.predict_from_features(pr.features, pr.schema_version)}
