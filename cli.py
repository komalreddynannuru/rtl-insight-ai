"""Standalone CLI runner for RTL Insight AI (no localhost web server or browser needed).

Usage examples:
  python cli.py examples/counter8.v
  python cli.py examples/counter8.v examples/style_review.v --compare --pdf comparison.pdf
  python cli.py examples/style_review.v --pdf style_report.pdf --csv style_report.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.defect_detection import DefectDetectionEngine
from backend.design_comparison import compare_designs
from backend.quality_assessment import assess_rtl_quality
from backend.report_generation import (
    AnalysisHistoryStore,
    build_comparison_pdf_bytes,
    build_csv_bytes,
    build_individual_pdf_bytes,
    build_single_analysis_csv_bytes,
)
from backend.rtl_parser import parse_rtl_source, validate_uploaded_rtl
from backend.synthesis_prediction import SynthesisPredictionEngine


def analyze_file(
    path: Path,
    defect_eng: DefectDetectionEngine,
    synth_eng: SynthesisPredictionEngine,
    store: AnalysisHistoryStore | None,
) -> dict:
    val = validate_uploaded_rtl(path)
    if not val.is_valid:
        return {"ok": False, "file": str(path), "errors": val.errors, "warnings": val.warnings}

    pr = parse_rtl_source(val.text, source_name=val.sanitized_filename, file_size_bytes=val.size_bytes)
    pr.sha256 = val.sha256
    pr.encoding_used = val.encoding_used
    pr.warnings = val.warnings

    defect_res = defect_eng.predict_from_source(val.text, val.sanitized_filename)
    synth_res = synth_eng.predict_from_source(val.text, val.sanitized_filename)
    quality_res = assess_rtl_quality(pr, defect_res, synth_res)

    history_id = None
    if store is not None:
        history_id = store.save_analysis(
            design_id=val.sanitized_filename,
            sha256=val.sha256,
            parse_status=pr.parse_status,
            defect_result=defect_res,
            synthesis_result=synth_res,
            quality_result=quality_res,
            features_summary={
                "modules": pr.features.get("num_modules", 0),
                "code_lines": pr.features.get("code_lines", 0),
                "ports": pr.features.get("num_ports", 0),
                "complexity": pr.features.get("structural_complexity_score", 0),
                "lint_hints": len(pr.suspicious_patterns),
            },
        )

    return {
        "ok": True,
        "design_name": val.sanitized_filename,
        "parse_result": pr.to_dict(),
        "defect_result": defect_res,
        "synthesis_result": synth_res,
        "quality_result": quality_res,
        "history_id": history_id,
    }


def _print_single_summary(res: dict) -> None:
    if not res["ok"]:
        print(f"[REJECTED] {res['file']}: {'; '.join(res['errors'])}")
        return
    pr = res["parse_result"]
    qa = res["quality_result"]
    dr = res["defect_result"]
    sr = res["synthesis_result"]

    print(f"\n=== {res['design_name']} ===")
    print(
        f"Parse: {pr['parse_status']} | Modules: {pr['features']['num_modules']} | "
        f"Code Lines: {pr['features']['code_lines']} | Complexity: {pr['features']['structural_complexity_score']}"
    )
    print(
        f"Quality: {qa['overall_category']} ({qa['transparent_checklist_index']}/100) | "
        f"Review Priority: {qa['risk_analysis']['review_priority']}"
    )
    if dr.get("status") == "ok":
        bp = dr.get("binary_prediction", {})
        fp = dr.get("fault_family_prediction", {})
        print(
            f"Engine 1 (Defect Similarity - synthetic only): {bp.get('label')} | "
            f"Fault Family: {fp.get('predicted_family')} | OOD: {(bp.get('ood') or {}).get('ood_status')}"
        )
    else:
        print(f"Engine 1: {dr.get('status')} ({dr.get('message', '')})")

    if sr.get("status") == "ok":
        print(f"Engine 2 (Synthesis Estimates - CircuitNet 3.0 native units; OOD={(sr.get('ood') or {}).get('ood_status')}):")
        for k, v in sr["predictions"].items():
            iv = v["interval_p10_p90"]
            print(f"  - {k:16s}: {v['predicted_value']}  [p10={iv['lower']}, p90={iv['upper']}]")
    else:
        print(f"Engine 2: {sr.get('status')} ({sr.get('message', '')})")

    if qa["improvement_suggestions"]:
        print(f"Rule-Based Improvement Hints ({len(qa['improvement_suggestions'])}):")
        for s in qa["improvement_suggestions"]:
            print(f"  * Line {s.get('line')}: {s['title']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RTL Insight AI — Standalone Local CLI (no web server)")
    ap.add_argument("files", nargs="+", help="Path(s) to .v or .sv RTL files")
    ap.add_argument("--compare", action="store_true", help="Compare 2+ designs side-by-side")
    ap.add_argument("--pdf", help="Write individual or comparison PDF report to path")
    ap.add_argument("--csv", help="Write individual or comparison CSV report to path")
    ap.add_argument("--json", help="Write JSON output bundle to path")
    ap.add_argument("--no-history", action="store_true", help="Do not save summary to SQLite history")
    args = ap.parse_args(argv)

    defect_eng = DefectDetectionEngine()
    synth_eng = SynthesisPredictionEngine()
    store = None if args.no_history else AnalysisHistoryStore()

    results = [analyze_file(Path(f), defect_eng, synth_eng, store) for f in args.files]
    for r in results:
        _print_single_summary(r)

    valid = [r for r in results if r["ok"]]
    if not valid:
        return 1

    if args.compare or len(valid) > 1:
        cmp_res = compare_designs(valid)
        print("\n=== Design Comparison ===")
        print(cmp_res["structural_df"].to_string(index=False))
        for w in cmp_res["compatibility_warnings"]:
            print(f"Warning: {w}")
        if args.csv:
            Path(args.csv).write_bytes(build_csv_bytes(cmp_res["structural_df"]))
            print(f"Saved comparison CSV: {args.csv}")
        if args.pdf:
            Path(args.pdf).write_bytes(build_comparison_pdf_bytes(cmp_res))
            print(f"Saved comparison PDF: {args.pdf}")
        if args.json:
            Path(args.json).write_text(
                json.dumps(
                    {
                        "structural": cmp_res["structural_df"].to_dict(orient="records"),
                        "synthesis": cmp_res["synthesis_df"].to_dict(orient="records"),
                        "warnings": cmp_res["compatibility_warnings"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Saved comparison JSON: {args.json}")
    else:
        r = valid[0]
        if args.csv:
            Path(args.csv).write_bytes(
                build_single_analysis_csv_bytes(
                    r["design_name"], r["parse_result"], r["defect_result"], r["synthesis_result"], r["quality_result"]
                )
            )
            print(f"Saved CSV: {args.csv}")
        if args.pdf:
            Path(args.pdf).write_bytes(
                build_individual_pdf_bytes(
                    r["design_name"], r["parse_result"], r["defect_result"], r["synthesis_result"], r["quality_result"]
                )
            )
            print(f"Saved PDF: {args.pdf}")
        if args.json:
            Path(args.json).write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
            print(f"Saved JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
