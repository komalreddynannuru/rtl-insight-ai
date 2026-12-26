"""Unit tests for strict RTL upload validation."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rtl_parser import (
    sanitize_filename,
    validate_uploaded_bytes,
    validate_uploaded_rtl,
)


class TestUploadValidator(unittest.TestCase):
    def test_valid_verilog_bytes(self):
        res = validate_uploaded_bytes(
            b"module a(input wire x, output wire y); assign y = x; endmodule\n",
            "simple_design.v",
        )
        self.assertTrue(res.is_valid)
        self.assertEqual(res.extension, ".v")
        self.assertEqual(res.encoding_used, "utf-8")
        self.assertEqual(res.errors, [])
        self.assertTrue(len(res.sha256) == 64)

    def test_valid_sv_emits_subset_warning(self):
        res = validate_uploaded_bytes(
            b"module s(input logic a, output logic b); always_comb b = a; endmodule",
            "top.SV",
        )
        self.assertTrue(res.is_valid)
        self.assertEqual(res.extension, ".sv")
        self.assertTrue(any("subset" in w.lower() for w in res.warnings))

    def test_unsupported_extensions_rejected(self):
        for bad in ("script.py", "binary.exe", "notes.txt", "design.c", "noext"):
            res = validate_uploaded_bytes(b"module a; endmodule", bad)
            self.assertFalse(res.is_valid, f"{bad} should be rejected")
            self.assertTrue(any("extension" in e.lower() for e in res.errors))

    def test_empty_and_whitespace_rejected(self):
        self.assertFalse(validate_uploaded_bytes(b"", "a.v").is_valid)
        self.assertFalse(validate_uploaded_bytes(b"   \n\t  ", "a.v").is_valid)

    def test_oversized_rejected(self):
        payload = b"// " + b"x" * 2048
        res = validate_uploaded_bytes(payload, "big.v", max_bytes=1024)
        self.assertFalse(res.is_valid)
        self.assertTrue(any("size" in e.lower() for e in res.errors))

    def test_binary_nul_bytes_rejected(self):
        res = validate_uploaded_bytes(b"module a;\x00endmodule", "corrupt.v")
        self.assertFalse(res.is_valid)
        self.assertTrue(any("nul" in e.lower() for e in res.errors))

    def test_path_traversal_sanitized(self):
        self.assertEqual(sanitize_filename("../../etc/passwd.v"), "passwd.v")
        self.assertEqual(sanitize_filename(r"..\..\evil dir\my:file?.v"), "my_file_.v")
        res = validate_uploaded_bytes(b"module m; endmodule", "../../evil.v")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.sanitized_filename, "evil.v")

    def test_latin1_fallback(self):
        data = b"// caf\xe9 comment\nmodule m(input a, output b); assign b = a; endmodule"
        res = validate_uploaded_bytes(data, "latin.v")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.encoding_used, "latin-1")
        self.assertTrue(any("latin-1" in w.lower() for w in res.warnings))

    def test_disk_validation_missing_and_bad_ext(self):
        self.assertFalse(validate_uploaded_rtl("does_not_exist_123.v").is_valid)
        with tempfile.TemporaryDirectory() as td:
            bad_p = Path(td) / "hack.py"
            bad_p.write_text("print('hi')", encoding="utf-8")
            self.assertFalse(validate_uploaded_rtl(bad_p).is_valid)


if __name__ == "__main__":
    unittest.main()
