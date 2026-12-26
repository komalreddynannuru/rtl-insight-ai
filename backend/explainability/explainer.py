"""Explainable AI helpers for Engine 1 and Engine 2.

Uses SHAP (TreeExplainer / LinearExplainer / generic Explainer) when installed
and compatible, with a transparent local/global fallback using scikit-learn
permutation importance and standardized feature deviations.

NOTE: Feature importance and SHAP values describe MODEL BEHAVIOR only.
They do NOT prove causation or confirm a hardware defect.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from backend.feature_extraction.schema import FEATURE_DESCRIPTIONS

EXPLAINABILITY_DISCLAIMER = (
    "Feature importance and SHAP values describe model behavior on extracted "
    "static RTL features. They do not prove causation or confirm a hardware defect."
)


def compute_global_importance(
    model: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray | pd.Series,
    feature_names: list[str],
    scoring: str,
    random_state: int = 42,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """Compute global feature importance via model attribute or permutation importance."""
    # Prefer permutation importance on held-out eval data (model-agnostic & faithful)
    try:
        perm = permutation_importance(
            model,
            X_eval,
            y_eval,
            n_repeats=5,
            random_state=random_state,
            scoring=scoring,
            n_jobs=1,
        )
        importances = perm.importances_mean
        stds = perm.importances_std
        method = f"permutation_importance ({scoring})"
    except Exception:
        if hasattr(model, "feature_importances_"):
            importances = np.asarray(model.feature_importances_, dtype=float)
            stds = np.zeros_like(importances)
            method = "model_impurity_or_gain_importance"
        else:
            return []

    order = np.argsort(np.abs(importances))[::-1][:top_k]
    out: list[dict[str, Any]] = []
    for idx in order:
        name = feature_names[int(idx)]
        out.append(
            {
                "feature": name,
                "importance": round(float(importances[idx]), 6),
                "std": round(float(stds[idx]), 6),
                "method": method,
                "description": FEATURE_DESCRIPTIONS.get(name, ""),
            }
        )
    return out


def explain_single_prediction(
    model: Any,
    X_row: pd.DataFrame,
    feature_names: list[str],
    raw_features: dict[str, float | int] | None = None,
    target_class_index: int | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Explain a single prediction using SHAP (if available) or z-score/weight fallback."""
    contributions: list[dict[str, Any]] = []
    method = "unavailable"
    base_value: float | None = None

    # 1. Try SHAP TreeExplainer for tree ensembles
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_row)
        ev = explainer.expected_value
        if isinstance(sv, list):
            cidx = target_class_index if target_class_index is not None else 0
            cidx = max(0, min(cidx, len(sv) - 1))
            vals = np.asarray(sv[cidx])[0]
            base_value = float(np.asarray(ev[cidx]).ravel()[0])
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                cidx = target_class_index if target_class_index is not None else 0
                cidx = max(0, min(cidx, arr.shape[2] - 1))
                vals = arr[0, :, cidx]
                base_value = float(np.asarray(ev).ravel()[cidx]) if np.asarray(ev).size > cidx else float(np.asarray(ev).ravel()[0])
            else:
                vals = arr[0]
                base_value = float(np.asarray(ev).ravel()[0])
        method = "shap_tree_explainer"
        order = np.argsort(np.abs(vals))[::-1][:top_k]
        for idx in order:
            fname = feature_names[int(idx)]
            raw_val = raw_features.get(fname) if raw_features else float(X_row.iloc[0, idx])
            contributions.append(
                {
                    "feature": fname,
                    "raw_value": raw_val,
                    "scaled_value": round(float(X_row.iloc[0, idx]), 4),
                    "contribution": round(float(vals[idx]), 6),
                    "direction": "increases_score" if vals[idx] >= 0 else "decreases_score",
                    "description": FEATURE_DESCRIPTIONS.get(fname, ""),
                }
            )
    except Exception:
        # 2. Honest fallback: model global importance * standardized deviation magnitude
        row_vals = X_row.iloc[0].to_numpy(dtype=float)
        if hasattr(model, "feature_importances_"):
            weights = np.asarray(model.feature_importances_, dtype=float)
            proxy = weights * np.abs(row_vals)
            method = "importance_weighted_deviation_fallback"
            order = np.argsort(proxy)[::-1][:top_k]
            for idx in order:
                fname = feature_names[int(idx)]
                raw_val = raw_features.get(fname) if raw_features else float(row_vals[idx])
                contributions.append(
                    {
                        "feature": fname,
                        "raw_value": raw_val,
                        "scaled_value": round(float(row_vals[idx]), 4),
                        "contribution": round(float(proxy[idx]), 6),
                        "direction": "above_training_center" if row_vals[idx] >= 0 else "below_training_center",
                        "description": FEATURE_DESCRIPTIONS.get(fname, ""),
                    }
                )
        else:
            method = "standardized_feature_deviation_fallback"
            order = np.argsort(np.abs(row_vals))[::-1][:top_k]
            for idx in order:
                fname = feature_names[int(idx)]
                raw_val = raw_features.get(fname) if raw_features else float(row_vals[idx])
                contributions.append(
                    {
                        "feature": fname,
                        "raw_value": raw_val,
                        "scaled_value": round(float(row_vals[idx]), 4),
                        "contribution": round(float(abs(row_vals[idx])), 6),
                        "direction": "above_training_center" if row_vals[idx] >= 0 else "below_training_center",
                        "description": FEATURE_DESCRIPTIONS.get(fname, ""),
                    }
                )

    return {
        "method": method,
        "base_value": round(base_value, 6) if base_value is not None else None,
        "top_contributions": contributions,
        "disclaimer": EXPLAINABILITY_DISCLAIMER,
    }
