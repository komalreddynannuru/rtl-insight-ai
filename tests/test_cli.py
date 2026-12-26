"""Unit test for standalone CLI mode (no localhost server required)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def test_cli_single_and_compare_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            pdf_p = Path(td) / "out.pdf"
            csv_p = Path(td) / "out.csv"
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    str(ROOT / "examples" / "counter8.v"),
                    str(ROOT / "examples" / "style_review.v"),
                    "--compare",
                    "--no-history",
                    "--pdf",
                    str(pdf_p),
                    "--csv",
                    str(csv_p),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("counter8.v", res.stdout)
            self.assertIn("style_review.v", res.stdout)
            self.assertTrue(pdf_p.exists() and pdf_p.read_bytes().startswith(b"%PDF"))
            self.assertTrue(csv_p.exists() and b"counter8.v" in csv_p.read_bytes())


if __name__ == "__main__":
    unittest.main()
