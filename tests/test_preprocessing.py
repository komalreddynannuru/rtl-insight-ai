"""Unit tests for train-only leakage-safe TabularPreprocessor."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.preprocessing import TabularPreprocessor


class TestTabularPreprocessor(unittest.TestCase):
    def test_train_only_fit_and_constant_drop(self):
        X_train = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0, 4.0],
                "b": [10.0, 10.0, 10.0, 10.0],  # constant on train
                "c": [5.0, np.nan, 7.0, 9.0],   # median = 7.0
            }
        )
        X_test = pd.DataFrame(
            {
                "a": [100.0, 200.0],            # extreme test values must NOT affect fit stats
                "b": [99.0, 100.0],
                "c": [np.nan, np.inf],
            }
        )
        prep = TabularPreprocessor(feature_columns=["a", "b", "c"], scaler_type="standard")
        Xt_train = prep.fit_transform(X_train)
        self.assertEqual(prep.selected_columns_, ["a", "c"])
        self.assertEqual(prep.dropped_constant_columns_, ["b"])
        self.assertAlmostEqual(prep.medians_["c"], 7.0)
        self.assertAlmostEqual(Xt_train["a"].mean(), 0.0, places=6)

        Xt_test = prep.transform(X_test)
        # Missing/inf in test imputed using TRAIN median (7.0)
        self.assertAlmostEqual(Xt_test["c"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(Xt_test["c"].iloc[1], 0.0, places=6)
        # Test extreme value scaled using TRAIN mean/std (must NOT be 0!)
        self.assertGreater(Xt_test["a"].iloc[0], 50.0)

    def test_unfitted_and_missing_cols_raise(self):
        prep = TabularPreprocessor(feature_columns=["x", "y"])
        with self.assertRaises(RuntimeError):
            prep.transform(pd.DataFrame({"x": [1], "y": [2]}))
        with self.assertRaises(ValueError):
            prep.fit(pd.DataFrame({"x": [1, 2]}))

    def test_save_and_load_roundtrip(self):
        X_train = pd.DataFrame({"a": [1.0, 3.0, 5.0], "b": [2.0, 4.0, 6.0]})
        prep = TabularPreprocessor(feature_columns=["a", "b"], scaler_type="robust").fit(X_train)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prep.joblib"
            prep.save(p)
            loaded = TabularPreprocessor.load(p)
            pd.testing.assert_frame_equal(prep.transform(X_train), loaded.transform(X_train))


if __name__ == "__main__":
    unittest.main()
