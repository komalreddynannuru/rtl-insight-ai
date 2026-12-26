"""Unit tests for the safe pure-Python Verilog/SystemVerilog parser & feature extractor."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.feature_extraction import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    FEATURE_SCHEMA_VERSION,
    extract_features_batch,
    validate_feature_vector,
)
from backend.rtl_parser import parse_rtl_file, parse_rtl_source

SAMPLE_COUNTER = """
// Simple 8-bit synchronous counter
module counter8 (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    output reg  [7:0] count
);
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            count <= 8'd0;
        else if (en)
            count <= count + 8'd1;
    end
endmodule
"""

SAMPLE_MULTI_MODULE = """
module mux2(input wire a, input wire b, input wire sel, output wire y);
    assign y = sel ? b : a;
endmodule

module top(input wire clk, input wire [3:0] d, output reg [3:0] q);
    wire x;
    mux2 u_mux(.a(d[0]), .b(d[1]), .sel(d[2]), .y(x));
    always_ff @(posedge clk) begin
        q <= {d[3:1], x};
    end
endmodule
"""

SAMPLE_NON_ANSI_PARAM = """
module param_reg(clk, d, q);
    parameter WIDTH = 16;
    input clk;
    input [WIDTH-1:0] d;
    output reg [WIDTH-1:0] q;
    always @(posedge clk) begin
        q <= d;
    end
endmodule
"""

SAMPLE_SUSPICIOUS = """
module bad_style(input wire clk, input wire [1:0] sel, input wire a, output reg y, output reg z);
    always @(posedge clk) begin
        y = a; // blocking in sequential
    end
    always @(*) begin
        case (sel)
            2'b00: z <= 1'b0; // nonblocking in comb + missing default
            2'b01: z <= 1'b1;
        endcase
    end
    wire [3:0] trunc = 4'd20;
endmodule
"""

SAMPLE_SYNTAX_ERROR = """
module broken(input wire a, output wire b);
    always @(posedge a) begin
        b = a;
"""

SAMPLE_UNSUPPORTED_SV = """
interface my_if(input logic clk);
    logic valid;
    modport master(output valid);
endinterface
module consumer(my_if bus);
endmodule
"""


class TestRtlParser(unittest.TestCase):
    def test_schema_descriptions_complete(self):
        self.assertEqual(set(FEATURE_COLUMNS), set(FEATURE_DESCRIPTIONS.keys()))
        self.assertEqual(len(FEATURE_COLUMNS), 62)

    def test_counter_features(self):
        res = parse_rtl_source(SAMPLE_COUNTER, "counter8.v")
        self.assertEqual(res.parse_status, "ok")
        self.assertTrue(res.parsed_ok)
        self.assertEqual(res.modules, ["counter8"])
        f = res.features
        self.assertEqual(f["num_modules"], 1)
        self.assertEqual(f["num_inputs"], 3)
        self.assertEqual(f["num_outputs"], 1)
        self.assertEqual(f["num_ports"], 4)
        self.assertEqual(f["num_always_blocks"], 1)
        self.assertEqual(f["has_sequential"], 1)
        self.assertEqual(f["has_clock_edge"], 1)
        self.assertEqual(f["has_async_reset"], 1)
        self.assertEqual(f["has_counter_pattern"], 1)
        self.assertEqual(f["max_declared_width"], 8)
        ok, errs = validate_feature_vector(f, res.schema_version)
        self.assertTrue(ok, f"Feature vector invalid: {errs}")

    def test_multi_module_and_summaries(self):
        res = parse_rtl_source(SAMPLE_MULTI_MODULE, "multi.sv")
        self.assertEqual(res.parse_status, "ok")
        self.assertEqual(res.modules, ["mux2", "top"])
        self.assertEqual(len(res.module_summaries), 2)
        self.assertEqual(res.module_summaries[0]["module_name"], "mux2")
        self.assertEqual(res.module_summaries[1]["module_name"], "top")
        self.assertEqual(res.features["num_always_ff"], 1)
        self.assertGreaterEqual(res.features["num_instances"], 1)
        self.assertEqual(res.features["op_ternary_mux"], 1)
        self.assertEqual(res.features["op_concat"], 1)

    def test_non_ansi_and_symbolic_widths(self):
        res = parse_rtl_source(SAMPLE_NON_ANSI_PARAM, "param_reg.v")
        self.assertEqual(res.parse_status, "ok")
        self.assertEqual(res.features["num_parameters"], 1)
        self.assertGreaterEqual(res.features["symbolic_width_count"], 2)
        self.assertEqual(res.features["num_inputs"], 2)
        self.assertEqual(res.features["num_outputs"], 1)

    def test_suspicious_patterns_include_line_and_snippet(self):
        res = parse_rtl_source(SAMPLE_SUSPICIOUS, "style.v")
        self.assertEqual(res.parse_status, "ok")
        self.assertEqual(res.features["pattern_blocking_in_seq"], 1)
        self.assertEqual(res.features["pattern_nonblocking_in_comb"], 2)
        self.assertEqual(res.features["pattern_case_no_default"], 1)
        self.assertEqual(res.features["pattern_width_mismatch_hint"], 1)
        for item in res.suspicious_patterns:
            self.assertEqual(item["source"], "rule_based_heuristic")
            self.assertGreaterEqual(item["line"], 1)
            self.assertTrue(len(item["snippet"]) > 0)

    def test_syntax_error_detection(self):
        res = parse_rtl_source(SAMPLE_SYNTAX_ERROR, "broken.v")
        self.assertEqual(res.parse_status, "syntax_error")
        self.assertFalse(res.parsed_ok)
        self.assertTrue(any("endmodule" in e for e in res.syntax_errors))
        self.assertTrue(any("begin/end" in e for e in res.syntax_errors))

    def test_unsupported_sv_flagged_explicitly(self):
        res = parse_rtl_source(SAMPLE_UNSUPPORTED_SV, "sv_if.sv")
        self.assertEqual(res.parse_status, "partial_unsupported")
        self.assertIn("sv_interface", res.unsupported_constructs)
        self.assertIn("sv_modport", res.unsupported_constructs)

    def test_empty_and_binary_files(self):
        self.assertEqual(parse_rtl_source("   \n  ").parse_status, "empty_or_unreadable")
        self.assertEqual(parse_rtl_source("module a;\x00endmodule").parse_status, "empty_or_unreadable")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.v"
            p.write_text("", encoding="utf-8")
            self.assertEqual(parse_rtl_file(p).parse_status, "empty_or_unreadable")

    def test_normalized_hash_near_duplicate(self):
        a = parse_rtl_source("module m(input a, output b);\n  assign b = a;\nendmodule")
        b = parse_rtl_source("module m(input a,output b); // diff comment\n   assign b = a; endmodule")
        self.assertNotEqual(a.sha256, b.sha256)
        self.assertEqual(a.normalized_sha256, b.normalized_sha256)

    def test_no_unclosed_comment_false_pass(self):
        res = parse_rtl_source("module a; /* unclosed comment endmodule")
        self.assertEqual(res.parse_status, "syntax_error")
        self.assertTrue(any("comment" in e.lower() for e in res.syntax_errors))

    def test_large_valid_rtl_and_batch_extract(self):
        lines = ["module big_comb(input wire [7:0] a, input wire [7:0] b, output wire [7:0] y);"]
        for i in range(1500):
            lines.append(f"  wire [7:0] w_{i} = a ^ b;")
        lines.append("  assign y = w_0 ^ w_1499;")
        lines.append("endmodule")
        big_src = "\n".join(lines)
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "big.v"
            p2 = Path(td) / "counter.v"
            p1.write_text(big_src, encoding="utf-8")
            p2.write_text(SAMPLE_COUNTER, encoding="utf-8")
            df = extract_features_batch([p1, p2])
            self.assertEqual(len(df), 2)
            self.assertEqual(df.loc[0, "parse_status"], "ok")
            self.assertEqual(df.loc[0, "num_wires"], 1500)
            self.assertEqual(df.loc[1, "has_counter_pattern"], 1)

    def test_validate_feature_vector_catches_missing_and_nan(self):
        ok, errs = validate_feature_vector({"num_modules": 1}, FEATURE_SCHEMA_VERSION)
        self.assertFalse(ok)
        self.assertTrue(any("Missing" in e for e in errs))
        bad = {c: 0.0 for c in FEATURE_COLUMNS}
        bad["code_lines"] = float("nan")
        ok2, errs2 = validate_feature_vector(bad, "9.9.9")
        self.assertFalse(ok2)
        self.assertTrue(any("Schema version" in e for e in errs2))
        self.assertTrue(any("Non-numeric" in e for e in errs2))


if __name__ == "__main__":
    unittest.main()
