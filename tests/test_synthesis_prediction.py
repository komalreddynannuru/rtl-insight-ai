"""Unit & integration tests for Engine 2: Synthesis Performance Prediction."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.feature_extraction import FEATURE_COLUMNS
from backend.synthesis_prediction import SynthesisPredictionEngine, UNSUPPORTED_TARGETS

SAMPLE_RTL = """
module LeftShift(
    input signed [31:0] ivalue,
    input [4:0] amount,
    input clk,
    output reg signed [31:0] ovalue
);
    always @(posedge clk) begin
        ovalue <= ivalue << amount;
    end
endmodule
"""

BROKEN_RTL = "module bad(input a; begin"


class TestSynthesisPredictionEngine(unittest.TestCase):
    def test_missing_model_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            eng = SynthesisPredictionEngine(model_dir=td)
            self.assertFalse(eng.is_available())
            res = eng.predict_from_source(SAMPLE_RTL, "shifter.v")
            self.assertEqual(res["status"], "model_not_available")

    def test_syntax_error_not_predicted(self):
        eng = SynthesisPredictionEngine()
        res = eng.predict_from_source(BROKEN_RTL, "bad.v")
        self.assertEqual(res["status"], "parse_failed_not_predicted")

    def test_trained_inference_intervals_and_no_area(self):
        eng = SynthesisPredictionEngine()
        if not eng.is_available():
            self.skipTest("Engine 2 model not trained yet")
        res = eng.predict_from_source(SAMPLE_RTL, "LeftShift.v")
        self.assertEqual(res["status"], "ok")
        self.assertIn("disclaimer", res)
        self.assertIn("ood", res)
        preds = res["predictions"]
        self.assertIn("total_power", preds)
        self.assertIn("cell_count", preds)
        self.assertNotIn("area", preds)
        for t in UNSUPPORTED_TARGETS:
            self.assertIn(t, res["unsupported_targets"])
        p = preds["total_power"]
        self.assertGreater(p["predicted_value"], 0)
        self.assertIn("interval_p10_p90", p)
        self.assertIn("explanation", p)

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
