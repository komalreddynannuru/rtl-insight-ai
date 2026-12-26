"""Unit & integration tests for Phase 6 advanced features (quality, compare, history, PDF/CSV)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.design_comparison import compare_designs
from backend.quality_assessment import assess_rtl_quality, build_improvement_suggestions
from backend.report_generation import (
    AnalysisHistoryStore,
    build_comparison_pdf_bytes,
    build_individual_pdf_bytes,
    build_single_analysis_csv_bytes,
)
from backend.rtl_parser import parse_rtl_source

STYLE_RTL = """
module s(input wire clk, input wire [1:0] sel, input wire a, output reg y, output reg z);
    always @(posedge clk) begin
        y = a;
    end
    always @(*) begin
        case (sel)
            2'b00: z <= 1'b0;
        endcase
    end
endmodule
"""

CLEAN_RTL = """
// Clean module
// Documented
module c(input wire clk, input wire d, output reg q);
    always @(posedge clk) begin
        q <= d;
    end
endmodule
"""


class TestAdvancedFeatures(unittest.TestCase):
    def test_quality_and_improvement_suggestions(self):
        pr = parse_rtl_source(STYLE_RTL, "style.v")
        qa = assess_rtl_quality(pr, None, None)
        self.assertIn("overall_category", qa)
        self.assertIn("risk_analysis", qa)
        self.assertEqual(len(qa["indicators"]), 5)
        self.assertGreaterEqual(len(qa["improvement_suggestions"]), 2)
        for s in qa["improvement_suggestions"]:
            self.assertEqual(s["source"], "rule_based_heuristic")
            self.assertIn("NOT automatically applied", s["verification_note"])

        pr_clean = parse_rtl_source(CLEAN_RTL, "clean.v")
        qa_clean = assess_rtl_quality(pr_clean, None, None)
        self.assertGreater(qa_clean["transparent_checklist_index"], qa["transparent_checklist_index"])

    def test_design_comparison_and_compat_warning(self):
        p1 = parse_rtl_source(CLEAN_RTL, "clean.v").to_dict()
        p2 = parse_rtl_source(STYLE_RTL, "style.v").to_dict()
        cmp_res = compare_designs(
            [
                {
                    "design_name": "clean.v",
                    "parse_result": p1,
                    "defect_result": None,
                    "synthesis_result": {"status": "ok", "model_version": "1.0", "dataset": "A", "predictions": {"total_power": {"predicted_value": 2.0}}},
                    "quality_result": assess_rtl_quality(parse_rtl_source(CLEAN_RTL)),
                },
                {
                    "design_name": "style.v",
                    "parse_result": p2,
                    "defect_result": None,
                    "synthesis_result": {"status": "ok", "model_version": "2.0", "dataset": "B", "predictions": {"total_power": {"predicted_value": 5.0}}},
                    "quality_result": assess_rtl_quality(parse_rtl_source(STYLE_RTL)),
                },
            ]
        )
        self.assertFalse(cmp_res["direct_synth_comparison_allowed"])
        self.assertEqual(len(cmp_res["structural_df"]), 2)
        self.assertTrue(any("incompatible" in w.lower() for w in cmp_res["compatibility_warnings"]))

    def test_history_store_no_raw_source_and_delete(self):
        with tempfile.TemporaryDirectory() as td:
            store = AnalysisHistoryStore(Path(td) / "hist.db")
            rid = store.save_analysis(
                design_id="clean.v",
                sha256="abc123",
                parse_status="ok",
                quality_result={"overall_category": "High", "transparent_checklist_index": 90, "risk_analysis": {"review_priority": "Low"}},
            )
            items = store.list_analyses()
            self.assertEqual(len(items), 1)
            self.assertNotIn("source_text", str(items[0]))
            self.assertTrue(store.delete_analysis(rid))
            self.assertEqual(len(store.list_analyses()), 0)

    def test_csv_and_pdf_exports(self):
        pr = parse_rtl_source(STYLE_RTL, "style.v")
        qa = assess_rtl_quality(pr)
        csv_b = build_single_analysis_csv_bytes("style.v", pr.to_dict(), None, None, qa)
        self.assertIn(b"checklist_index", csv_b)
        try:
            import reportlab  # noqa: F401
        except ImportError:
            self.skipTest("reportlab not yet installed")
        pdf_b = build_individual_pdf_bytes("style.v", pr.to_dict(), None, None, qa)
        self.assertTrue(pdf_b.startswith(b"%PDF"))
        cmp_res = compare_designs([{"design_name": "style.v", "parse_result": pr.to_dict(), "defect_result": None, "synthesis_result": None, "quality_result": qa}])
        cpdf = build_comparison_pdf_bytes(cmp_res)
        self.assertTrue(cpdf.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
