"""Out-of-distribution (OOD) detection and prediction uncertainty utilities.

Uses IsolationForest + standardized per-feature range checks fitted strictly
on training data. Never invents arbitrary confidence percentages.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class FeatureOODDetector:
    """Lightweight train-only OOD detector for static RTL feature vectors."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.is_fitted = False
        self.columns_: list[str] = []
        self.p01_: dict[str, float] = {}
        self.p99_: dict[str, float] = {}
        self.score_threshold_: float = 0.0
        self.iso_forest_: IsolationForest | None = None

    def fit(self, X_train: pd.DataFrame) -> "FeatureOODDetector":
        if X_train.empty:
            raise ValueError("Cannot fit OOD detector on empty training data.")
        self.columns_ = list(X_train.columns)
        arr = X_train[self.columns_].to_numpy(dtype=np.float64)
        self.p01_ = {c: float(np.percentile(arr[:, i], 1)) for i, c in enumerate(self.columns_)}
        self.p99_ = {c: float(np.percentile(arr[:, i], 99)) for i, c in enumerate(self.columns_)}

        self.iso_forest_ = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )
        self.iso_forest_.fit(arr)
        train_scores = self.iso_forest_.decision_function(arr)
        self.score_threshold_ = float(np.percentile(train_scores, 5))
        self.is_fitted = True
        return self

    def assess(self, X_row: pd.DataFrame) -> dict[str, Any]:
        """Return OOD status, anomaly score, and out-of-range features for 1 row."""
        if not self.is_fitted or self.iso_forest_ is None:
            raise RuntimeError("FeatureOODDetector must be fitted before assess().")
        arr = X_row[self.columns_].to_numpy(dtype=np.float64)
        score = float(self.iso_forest_.decision_function(arr)[0])
        is_iso_ood = score < self.score_threshold_

        oor_features: list[str] = []
        for i, col in enumerate(self.columns_):
            val = float(arr[0, i])
            span = max(1.0, abs(self.p99_[col] - self.p01_[col]))
            if val < self.p01_[col] - 0.5 * span or val > self.p99_[col] + 0.5 * span:
                oor_features.append(col)

        is_ood = bool(is_iso_ood or len(oor_features) >= max(3, int(0.15 * len(self.columns_))))
        if is_ood:
            level = "out_of_distribution"
            message = (
                "Warning: Uploaded RTL feature profile differs substantially from the "
                "training distribution. Treat predictions with extra caution."
            )
        elif len(oor_features) > 0:
            level = "borderline"
            message = (
                f"{len(oor_features)} feature(s) fall outside the typical 1st–99th percentile "
                "training range."
            )
        else:
            level = "in_distribution"
            message = "Feature profile falls within the training distribution range."

        return {
            "ood_status": level,
            "is_ood": is_ood,
            "anomaly_score": round(score, 5),
            "threshold_p05": round(self.score_threshold_, 5),
            "out_of_range_features": oor_features[:10],
            "out_of_range_count": len(oor_features),
            "message": message,
        }

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Refusing to save unfitted FeatureOODDetector.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "FeatureOODDetector":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FeatureOODDetector, got {type(obj).__name__}")
        return obj


def regression_interval_from_ensemble(model: Any, X_row: pd.DataFrame) -> dict[str, Any] | None:
    """Compute empirical tree-ensemble prediction interval (10th–90th percentile)."""
    if not hasattr(model, "estimators_"):
        return None
    estimators = model.estimators_
    # RandomForestRegressor has a flat list of DecisionTreeRegressor
    if isinstance(estimators, list) and len(estimators) >= 5:
        try:
            preds = np.array([float(est.predict(X_row)[0]) for est in estimators], dtype=float)
            return {
                "method": "random_forest_tree_quantiles_p10_p90",
                "lower_p10": round(float(np.percentile(preds, 10)), 6),
                "median_p50": round(float(np.percentile(preds, 50)), 6),
                "upper_p90": round(float(np.percentile(preds, 90)), 6),
                "ensemble_std": round(float(np.std(preds)), 6),
                "note": "Reflects inter-tree variance only; NOT a guaranteed coverage interval.",
            }
        except Exception:
            return None
    return None
