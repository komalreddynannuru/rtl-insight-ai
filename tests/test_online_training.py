"""Unit tests for data-quality-gated incremental training on uploaded RTL."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.defect_detection import DefectDetectionEngine
from backend.defect_detection.config import MODEL_DIR as REAL_E1_DIR
from backend.online_training import (
    ContributedDatasetStore,
    reset_engine_to_base,
    train_engine1_incremental,
    train_engine2_incremental,
)
from backend.rtl_parser import parse_rtl_source
from backend.synthesis_prediction import SynthesisPredictionEngine
from backend.synthesis_prediction.config import MODEL_DIR as REAL_E2_DIR

SAMPLE_VERILOG = """
module custom_adder8(
    input wire clk,
    input wire rst_n,
    input wire [7:0] a,
    input wire [7:0] b,
    output reg [8:0] sum_out
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            sum_out <= 9'd0;
        else
            sum_out <= a + b;
    end
endmodule
"""

BROKEN_VERILOG = """
module bad_mod(input wire a, output reg y);
    always @(posedge clk) begin
        if (a)
            y = 1'b1;
endmodule
"""


class TestOnlineTraining(unittest.TestCase):
    def test_quality_gates_reject_syntax_duplicates_and_bad_labels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ContributedDatasetStore(Path(td) / "contrib.sqlite")

            pr_bad = parse_rtl_source(BROKEN_VERILOG, source_name="bad.v").to_dict()
            r_bad2 = store.add_engine2_sample(
                design_name="bad.v",
                parse_dict=pr_bad,
                targets={"cell_count": 15.0},
            )
            self.assertEqual(r_bad2["validation_status"], "Excluded")
            self.assertIn("parse_failed", r_bad2["rejection_reason"])

            r_bad1 = store.add_engine1_sample(
                design_name="bad.v",
                parse_dict=pr_bad,
                defect_label=1,
                fault_family="expression",
            )
            self.assertEqual(r_bad1["validation_status"], "Excluded")

            pr_ok = parse_rtl_source(SAMPLE_VERILOG, source_name="custom_adder8.v").to_dict()
            r_nonpos = store.add_engine2_sample(
                design_name="custom_adder8.v",
                parse_dict=pr_ok,
                targets={"cell_count": -5.0},
            )
            self.assertEqual(r_nonpos["validation_status"], "Excluded")

            r_good2 = store.add_engine2_sample(
                design_name="custom_adder8.v",
                parse_dict=pr_ok,
                targets={"cell_count": 42.0, "area_um2": 410.0, "delay_ns": 1.15, "static_power_nw": 180.0},
                strict_heldout_guard=False,
            )
            self.assertEqual(r_good2["validation_status"], "Validated")

            # Near-duplicate / whitespace variant must be rejected
            pr_dup = parse_rtl_source("\n" + SAMPLE_VERILOG + "\n// trailing comment\n", source_name="copy.v").to_dict()
            r_dup = store.add_engine2_sample(
                design_name="copy.v",
                parse_dict=pr_dup,
                targets={"cell_count": 42.0},
                strict_heldout_guard=False,
            )
            self.assertEqual(r_dup["validation_status"], "Excluded")
            self.assertIn("duplicate_normalized_rtl", r_dup["rejection_reason"])

            counts = store.summary_counts()
            self.assertEqual(counts["engine2"]["validated"], 1)
            self.assertEqual(counts["engine1"]["validated"], 0)

    def test_engine2_incremental_training_and_reset(self) -> None:
        if not (REAL_E2_DIR / "metadata.json").exists():
            self.skipTest("Base Engine 2 models not present")

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            mdir = tmp_dir / "e2_models"
            shutil.copytree(REAL_E2_DIR, mdir)
            store = ContributedDatasetStore(tmp_dir / "contrib.sqlite")

            base_eng = SynthesisPredictionEngine(model_dir=mdir)
            before_pred = base_eng.predict_from_source(SAMPLE_VERILOG, "custom_adder8.v")
            self.assertEqual(before_pred["status"], "ok")
            base_cells = before_pred["predictions"]["cell_count"]["predicted_value"]

            pr_ok = parse_rtl_source(SAMPLE_VERILOG, source_name="custom_adder8.v").to_dict()
            target_cells = 65.0
            res_q = store.add_engine2_sample(
                design_name="custom_adder8.v",
                parse_dict=pr_ok,
                targets={"cell_count": target_cells, "area_um2": 580.0, "delay_ns": 1.35, "static_power_nw": 250.0},
                strict_heldout_guard=False,
            )
            self.assertEqual(res_q["validation_status"], "Validated")

            train_out = train_engine2_incremental(
                store, mode="fast_incremental", emphasis_weight=12.0, boost_rounds=25, model_dir=mdir
            )
            self.assertTrue(train_out["ok"], msg=str(train_out))
            self.assertIn("cell_count", train_out["updated_targets"])
            tr_cells = train_out["target_reports"]["cell_count"]
            self.assertLessEqual(tr_cells["contributed_after"]["mae"], tr_cells["contributed_before"]["mae"])

            adapted_eng = SynthesisPredictionEngine(model_dir=mdir)
            self.assertIn("+adapted", str(adapted_eng.get_status().get("version")))

            rst = reset_engine_to_base("synthesis_prediction", store=store, model_dir=mdir)
            self.assertTrue(rst["ok"])
            restored_eng = SynthesisPredictionEngine(model_dir=mdir)
            after_reset = restored_eng.predict_from_source(SAMPLE_VERILOG, "custom_adder8.v")
            self.assertAlmostEqual(
                after_reset["predictions"]["cell_count"]["predicted_value"], base_cells, places=4
            )

    def test_engine1_incremental_training_and_reset(self) -> None:
        if not (REAL_E1_DIR / "metadata.json").exists():
            self.skipTest("Base Engine 1 models not present")

        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            mdir = tmp_dir / "e1_models"
            shutil.copytree(REAL_E1_DIR, mdir)
            store = ContributedDatasetStore(tmp_dir / "contrib.sqlite")

            pr_clean = parse_rtl_source(SAMPLE_VERILOG, source_name="clean_adder.v").to_dict()
            buggy_src = SAMPLE_VERILOG.replace("sum_out <= a + b;", "sum_out = a - b;")
            pr_bug = parse_rtl_source(buggy_src, source_name="buggy_adder.v").to_dict()

            store.add_engine1_sample(design_name="clean_adder.v", parse_dict=pr_clean, defect_label=0)
            store.add_engine1_sample(
                design_name="buggy_adder.v",
                parse_dict=pr_bug,
                defect_label=1,
                fault_family="expression",
            )

            train_out = train_engine1_incremental(store, mode="fast_incremental", emphasis_weight=6.0, model_dir=mdir)
            self.assertTrue(train_out["ok"], msg=str(train_out))
            self.assertEqual(train_out["total_contributed_used"], 2)

            adapted_eng = DefectDetectionEngine(model_dir=mdir)
            self.assertIn("+adapted", str(adapted_eng.get_status().get("version")))

            rst = reset_engine_to_base("defect_detection", store=store, model_dir=mdir)
            self.assertTrue(rst["ok"])
            restored_eng = DefectDetectionEngine(model_dir=mdir)
            self.assertNotIn("+adapted", str(restored_eng.get_status().get("version")))


if __name__ == "__main__":
    unittest.main()
