"""Leakage-safe tabular preprocessing fitted strictly on training data.

Each AI engine (Defect Detection & Synthesis Prediction) must instantiate and
persist its own separate TabularPreprocessor object.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from backend.feature_extraction.schema import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION


class TabularPreprocessor:
    """Median-impute, drop train-constant columns, and optionally scale features."""

    def __init__(
        self,
        feature_columns: list[str] | None = None,
        scaler_type: Literal["none", "standard", "robust"] = "robust",
        drop_constant: bool = True,
    ) -> None:
        self.input_columns: list[str] = list(feature_columns or FEATURE_COLUMNS)
        self.scaler_type = scaler_type
        self.drop_constant = drop_constant
        self.schema_version = FEATURE_SCHEMA_VERSION
        self.is_fitted = False
        self.medians_: dict[str, float] = {}
        self.selected_columns_: list[str] = []
        self.dropped_constant_columns_: list[str] = []
        self.centers_: dict[str, float] = {}
        self.scales_: dict[str, float] = {}

    def fit(self, X_train: pd.DataFrame) -> "TabularPreprocessor":
        """Fit imputation medians, constant-column list, and scaling stats on TRAIN ONLY."""
        missing = [c for c in self.input_columns if c not in X_train.columns]
        if missing:
            raise ValueError(f"Missing required training columns: {missing[:10]}")
        if len(X_train) == 0:
            raise ValueError("Cannot fit preprocessor on empty training DataFrame.")

        num_df = X_train[self.input_columns].apply(pd.to_numeric, errors="coerce")
        self.medians_ = {}
        self.dropped_constant_columns_ = []
        self.selected_columns_ = []
        self.centers_ = {}
        self.scales_ = {}

        for col in self.input_columns:
            s = num_df[col].replace([np.inf, -np.inf], np.nan)
            med = float(s.median()) if s.notna().any() else 0.0
            self.medians_[col] = med
            filled = s.fillna(med)
            if self.drop_constant and filled.nunique(dropna=False) <= 1:
                self.dropped_constant_columns_.append(col)
                continue
            self.selected_columns_.append(col)
            if self.scaler_type == "standard":
                center = float(filled.mean())
                scale = float(filled.std(ddof=0))
            elif self.scaler_type == "robust":
                center = float(filled.median())
                q1, q3 = float(filled.quantile(0.25)), float(filled.quantile(0.75))
                scale = q3 - q1
                if scale == 0.0:
                    scale = float(filled.std(ddof=0))
            else:
                center = 0.0
                scale = 1.0
            self.centers_[col] = center
            self.scales_[col] = scale if scale > 1e-12 else 1.0

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply previously fitted train-only transformations to val/test/inference data."""
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted on training data before transform().")
        missing = [c for c in self.selected_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required columns for transform(): {missing[:10]}")

        out_data: dict[str, np.ndarray] = {}
        for col in self.selected_columns_:
            arr = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = self.medians_[col]
            if self.scaler_type != "none":
                arr = (arr - self.centers_[col]) / self.scales_[col]
            out_data[col] = arr
        return pd.DataFrame(out_data, index=X.index)

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Refusing to save an unfitted TabularPreprocessor.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "TabularPreprocessor":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected TabularPreprocessor, got {type(obj).__name__}")
        return obj
