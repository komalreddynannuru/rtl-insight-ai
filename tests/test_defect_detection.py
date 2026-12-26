"""Unit & integration tests for Engine 1: RTL Defect Detection."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.defect_detection import DefectDetectionEngine
from backend.feature_extraction import FEATURE_COLUMNS

VALID_COUNTER = """
module counter8(input wire clk, input wire rst_n, output reg [7:0] count);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) count <= 8'd0;
        else count <= count + 8'd1;
    end
endmodule
"""

BROKEN_RTL = """
module broken(input wire a, output wire b);
    always @(posedge a) begin
        b = a;
"""


class TestDefectDetectionEngine(unittest.TestCase):
    def test_missing_model_degrades_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            eng = DefectDetectionEngine(model_dir=td)
            self.assertFalse(eng.is_available())
            st = eng.get_status()
            self.assertFalse(st["available"])
            res = eng.predict_from_source(VALID_COUNTER, "counter8.v")
            self.assertEqual(res["status"], "model_not_available")

    def test_syntax_error_not_scored_as_defect(self):
        eng = DefectDetectionEngine()
        res = eng.predict_from_source(BROKEN_RTL, "broken.v")
        self.assertEqual(res["parse_status"], "syntax_error")
        self.assertEqual(res["status"], "parse_failed_not_defect_scored")

    def test_invalid_feature_vector_handled(self):
        eng = DefectDetectionEngine()
        if not eng.is_available():
            self.skipTest("Engine 1 model not trained yet")
        res = eng.predict_from_features({"num_modules": 1}, "1.0.0")
        self.assertEqual(res["status"], "invalid_features")

    def test_trained_engine_inference_and_explanation(self):
        eng = DefectDetectionEngine()
        if not eng.is_available():
            self.skipTest("Engine 1 model not trained yet")
        res = eng.predict_from_source(VALID_COUNTER, "counter8.v")
        self.assertEqual(res["status"], "ok")
        self.assertIn("disclaimer", res)
        if "binary_prediction" in res:
            bp = res["binary_prediction"]
            self.assertIn(bp["predicted_class"], (0, 1))
            self.assertIn("ood", bp)
            self.assertIn("explanation", bp)
            self.assertIn("disclaimer", bp["explanation"])
        if "fault_family_prediction" in res:
            fp = res["fault_family_prediction"]
            self.assertIn("predicted_family", fp)
            self.assertTrue(len(fp["class_scores"]) >= 2)
            self.assertIn("explanation", fp)

    def test_ood_flags_extreme_design(self):
        eng = DefectDetectionEngine()
        if not eng.is_available():
            self.skipTest("Engine 1 model not trained yet")
        extreme = {c: 99999.0 for c in FEATURE_COLUMNS}
        res = eng.predict_from_features(extreme, "1.0.0")
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["binary_prediction"]["ood"]["is_ood"])


if __name__ == "__main__":
    unittest.main()
