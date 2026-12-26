"""Unit tests for the data cleaning, validation, and leakage-safe splitting pipeline."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.data_validation import (
    assign_group_splits,
    audit_defect_records,
    audit_synthesis_records,
    compute_outlier_flags,
)


class TestDataPipeline(unittest.TestCase):
    def test_outlier_detection_iqr(self):
        s = pd.Series([10, 11, 12, 11, 10, 12, 11, 10, 500])
        flags, stats = compute_outlier_flags(s, k_iqr=3.0)
        self.assertTrue(stats["evaluated"])
        self.assertEqual(stats["count_outliers"], 1)
        self.assertTrue(bool(flags.iloc[-1]))

    def test_leakage_free_group_split(self):
        df = pd.DataFrame(
            [
                {"project_id": "projA", "normalized_sha256": "h1"},
                {"project_id": "projA", "normalized_sha256": "h2"},
                {"project_id": "projB", "normalized_sha256": "h2"},
                {"project_id": "projC", "normalized_sha256": "h3"},
                {"project_id": "projD", "normalized_sha256": "h4"},
                {"project_id": "projE", "normalized_sha256": "h5"},
            ]
        )
        splits, info = assign_group_splits(df, group_col="project_id")
        self.assertEqual(info["group_overlap_across_splits"], 0)
        self.assertEqual(info["normalized_hash_overlap_across_splits"], 0)
        self.assertEqual(splits.iloc[0], splits.iloc[1])
        self.assertEqual(splits.iloc[1], splits.iloc[2])

    def test_defect_audit_rules(self):
        with tempfile.TemporaryDirectory() as td:
            p_good = Path(td) / "good.v"
            p_good.write_text("module a(input x, output y); assign y = x; endmodule", encoding="utf-8")
            p_bad = Path(td) / "bad.v"
            p_bad.write_text("module broken(input x; begin", encoding="utf-8")
            p_dup = Path(td) / "dup.v"
            p_dup.write_text("module a(input x,output y); // comment\n assign y=x; endmodule", encoding="utf-8")

            records = [
                {"record_id": "r1", "project_id": "p1", "rtl_path": str(p_good), "label": 0, "origin": "clean_reference"},
                {"record_id": "r2", "project_id": "p1", "rtl_path": str(p_bad), "label": 1, "origin": "real_world_bug"},
                {"record_id": "r3", "project_id": "p1", "rtl_path": str(p_good), "label": None, "origin": "unknown"},
                {"record_id": "r4", "project_id": "p2", "rtl_path": str(p_dup), "label": 0, "origin": "clean_reference"},
            ]
            res = audit_defect_records(records, "unit_test_defect")
            s = res["summary"]
            self.assertEqual(s["original_record_count"], 4)
            self.assertEqual(s["validated_count"], 1)
            self.assertEqual(s["unverified_count"], 1)
            self.assertEqual(s["excluded_count"], 2)

    def test_synthesis_audit_rules(self):
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.v"
            p_ok.write_text("module m(input a, output b); assign b = ~a; endmodule", encoding="utf-8")
            records = [
                {"record_id": "d1", "design_family": "d1", "rtl_path": str(p_ok), "report_matched": True, "total_power": 0.12},
                {"record_id": "d2", "design_family": "d2", "rtl_path": str(p_ok), "report_matched": False, "total_power": 0.5},
                {"record_id": "d3", "design_family": "d3", "rtl_path": str(p_ok), "report_matched": True, "is_augmented": True, "total_power": 0.3},
            ]
            res = audit_synthesis_records(records, "unit_test_synth", ["total_power"])
            s = res["summary"]
            self.assertEqual(s["validated_count"], 1)
            self.assertEqual(s["excluded_count"], 2)


if __name__ == "__main__":
    unittest.main()
