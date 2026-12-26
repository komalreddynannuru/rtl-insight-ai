"""Unit & integration tests for Engine 2: Pre-Synthesis Performance Prediction (MetRex)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.feature_extraction import FEATURE_COLUMNS
from backend.synthesis_prediction import (
    UNSUPPORTED_TARGETS,
    VERIFIED_TARGETS,
    SynthesisPredictionEngine,
)

SAMPLE_RTL = """
module counter8 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    output reg  [7:0] count
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) count <= 8'd0;
        else if (en) count <= count + 8'd1;
    end
endmodule
"""

BROKEN_RTL = "module bad(input a; begin"


class TestSynthesisPredictionEngine(unittest.TestCase):
    def test_missing_model_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            eng = SynthesisPredictionEngine(model_dir=td)
            self.assertFalse(eng.is_available())
            res = eng.predict_from_source(SAMPLE_RTL, "counter8.v")
            self.assertEqual(res["status"], "model_not_available")

    def test_syntax_error_not_predicted(self):
        eng = SynthesisPredictionEngine()
        res = eng.predict_from_source(BROKEN_RTL, "bad.v")
        self.assertEqual(res["status"], "parse_failed_not_predicted")

    def test_trained_presynthesis_targets_and_units(self):
        eng = SynthesisPredictionEngine()
        if not eng.is_available():
            self.skipTest("Engine 2 model not trained yet")
        res = eng.predict_from_source(SAMPLE_RTL, "counter8.v")
        self.assertEqual(res["status"], "ok")
        self.assertIn("disclaimer", res)
        self.assertIn("ood", res)
        preds = res["predictions"]
        for t in VERIFIED_TARGETS:
            self.assertIn(t, preds)
            self.assertGreater(preds[t]["predicted_value"], 0)
            self.assertIn("interval_p10_p90", preds[t])
            self.assertIn("explanation", preds[t])
        for u in UNSUPPORTED_TARGETS:
            self.assertIn(u, res["unsupported_targets"])

    def test_ood_flags_extreme_design(self):
        eng = SynthesisPredictionEngine()
        if not eng.is_available():
            self.skipTest("Engine 2 model not trained yet")
        extreme = {c: 99999.0 for c in FEATURE_COLUMNS}
        res = eng.predict_from_features(extreme, "1.0.0")
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["ood"]["is_ood"])


if __name__ == "__main__":
    unittest.main()
