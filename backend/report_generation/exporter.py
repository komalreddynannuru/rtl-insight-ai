"""Downloadable PDF, CSV, and JSON report exporters (ReportLab + stdlib)."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd


def build_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def build_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def build_single_analysis_csv_bytes(
    design_name: str,
    parse_dict: dict[str, Any],
    defect_result: dict[str, Any] | None = None,
    synthesis_result: dict[str, Any] | None = None,
    quality_result: dict[str, Any] | None = None,
) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "metric", "value", "notes"])
    w.writerow(["design", "name", design_name, ""])
    w.writerow(["design", "parse_status", parse_dict.get("parse_status"), ""])
    w.writerow(["design", "sha256", parse_dict.get("sha256"), "source code not stored"])
    for k, v in (parse_dict.get("features") or {}).items():
        w.writerow(["feature", k, v, ""])
    if quality_result:
        w.writerow(["quality", "overall_category", quality_result.get("overall_category"), ""])
        w.writerow(["quality", "checklist_index", quality_result.get("transparent_checklist_index"), "90 rule + 10 OOD"])
        w.writerow(["risk", "review_priority", (quality_result.get("risk_analysis") or {}).get("review_priority"), "NOT failure probability"])
    if defect_result and defect_result.get("status") == "ok":
        bp = defect_result.get("binary_prediction") or {}
        fp = defect_result.get("fault_family_prediction") or {}
        w.writerow(["defect_engine", "binary_label", bp.get("label"), "synthetic mutations only"])
        w.writerow(["defect_engine", "fault_family", fp.get("predicted_family"), ""])
        w.writerow(["defect_engine", "ood_status", (bp.get("ood") or {}).get("ood_status"), ""])
    if synthesis_result and synthesis_result.get("status") == "ok":
        for tgt, info in (synthesis_result.get("predictions") or {}).items():
            iv = info.get("interval_p10_p90") or {}
            w.writerow(
                [
                    "synthesis_engine",
                    tgt,
                    info.get("predicted_value"),
                    f"unit={info.get('unit')}; p10={iv.get('lower')}; p90={iv.get('upper')}",
                ]
            )
    return buf.getvalue().encode("utf-8")


def build_individual_pdf_bytes(
    design_name: str,
    parse_dict: dict[str, Any],
    defect_result: dict[str, Any] | None = None,
    synthesis_result: dict[str, Any] | None = None,
    quality_result: dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean, research-grade PDF report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=colors.HexColor("#1b4965"))
    small = ParagraphStyle("SmallNote", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#555555"))
    body = styles["Normal"]

    story: list[Any] = [
        Paragraph(f"RTL Insight AI — Analysis Report", title_style),
        Paragraph(
            f"<b>Design:</b> {design_name} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Generated (UTC):</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            body,
        ),
        Paragraph(f"<b>SHA-256:</b> {parse_dict.get('sha256', 'N/A')} (raw RTL source is not embedded in reports)", small),
        Spacer(1, 12),
    ]

    # 1. Parsing Summary
    f = parse_dict.get("features") or {}
    story.append(Paragraph("1. Parsing & Structural Summary", h2))
    t_data = [
        ["Parse Status", str(parse_dict.get("parse_status", "N/A")), "Modules", str(f.get("num_modules", 0))],
        ["Code Lines", str(f.get("code_lines", 0)), "Ports (I/O/IO)", str(f.get("num_ports", 0))],
        ["Regs + Logic", str(int(f.get("num_registers", 0)) + int(f.get("num_logic_vars", 0))), "Always Blocks", str(f.get("num_always_blocks", 0))],
        ["Complexity Score", str(round(float(f.get("structural_complexity_score", 0.0)), 2)), "Max Nesting", str(f.get("max_nesting_depth", 0))],
    ]
    tbl = Table(t_data, colWidths=[1.5 * inch, 1.8 * inch, 1.5 * inch, 1.8 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef5f9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c9d4")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([tbl, Spacer(1, 10)])

    # 2. Quality & Risk Analysis
    if quality_result:
        story.append(Paragraph("2. Transparent RTL Quality & Review Priority", h2))
        ra = quality_result.get("risk_analysis") or {}
        story.append(
            Paragraph(
                f"<b>Quality Category:</b> {quality_result.get('overall_category')} &nbsp;|&nbsp; "
                f"<b>Checklist Index:</b> {quality_result.get('transparent_checklist_index')} / 100 &nbsp;|&nbsp; "
                f"<b>Review Priority:</b> {ra.get('review_priority', 'N/A')}",
                body,
            )
        )
        story.append(Paragraph(quality_result.get("score_disclaimer", ""), small))
        story.append(Spacer(1, 8))

    # 3. Engine 1: Defect Detection
    story.append(Paragraph("3. Engine 1 — RTL Defect Detection", h2))
    if defect_result and defect_result.get("status") == "ok":
        bp = defect_result.get("binary_prediction") or {}
        fp = defect_result.get("fault_family_prediction") or {}
        story.append(
            Paragraph(
                f"<b>Binary Similarity:</b> {bp.get('label', 'N/A')} "
                f"(model={bp.get('model_name')}, OOD={(bp.get('ood') or {}).get('ood_status', 'N/A')})<br/>"
                f"<b>Top Fault Family:</b> {fp.get('predicted_family', 'N/A')} "
                f"(model={fp.get('model_name')})",
                body,
            )
        )
        story.append(Paragraph(defect_result.get("disclaimer", ""), small))
    else:
        status_txt = (defect_result or {}).get("status", "not_run")
        story.append(Paragraph(f"Engine 1 status: {status_txt}", body))
    story.append(Spacer(1, 10))

    # 4. Engine 2: Synthesis Performance Prediction
    story.append(Paragraph("4. Engine 2 — Synthesis Performance Prediction", h2))
    if synthesis_result and synthesis_result.get("status") == "ok":
        rows = [["Target Metric", "Predicted Value", "p10–p90 Band", "CV R²"]]
        for tgt, info in (synthesis_result.get("predictions") or {}).items():
            iv = info.get("interval_p10_p90") or {}
            rows.append(
                [
                    info.get("display_name", tgt),
                    f"{info.get('predicted_value')}",
                    f"[{iv.get('lower')}, {iv.get('upper')}]",
                    f"{info.get('cv_r2')}",
                ]
            )
        stbl = Table(rows, colWidths=[2.4 * inch, 1.3 * inch, 1.9 * inch, 1.0 * inch])
        stbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b4965")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c9d4")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(stbl)
        story.append(Spacer(1, 4))
        story.append(Paragraph(synthesis_result.get("disclaimer", ""), small))
    else:
        status_txt = (synthesis_result or {}).get("status", "not_run")
        story.append(Paragraph(f"Engine 2 status: {status_txt}", body))
    story.append(Spacer(1, 10))

    # 5. Suspicious Rule-Based Patterns
    pats = parse_dict.get("suspicious_patterns") or []
    story.append(Paragraph(f"5. Heuristic Suspicious Patterns ({len(pats)})", h2))
    if pats:
        for p in pats[:15]:
            story.append(
                Paragraph(
                    f"• <b>Line {p.get('line')} [{p.get('severity')}]:</b> {p.get('message')}",
                    small,
                )
            )
    else:
        story.append(Paragraph("No heuristic suspicious patterns flagged within the supported subset.", body))

    doc.build(story)
    return buf.getvalue()


def build_comparison_pdf_bytes(comparison: dict[str, Any]) -> bytes:
    """Generate a PDF comparison report for multiple RTL designs."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(letter),
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )
    styles = getSampleStyleSheet()
    small = ParagraphStyle("SmallCmp", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#555555"))
    story: list[Any] = [
        Paragraph("RTL Insight AI — Multi-Design Comparison Report", styles["Title"]),
        Paragraph(f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", small),
        Spacer(1, 10),
    ]

    for wmsg in comparison.get("compatibility_warnings", []):
        story.append(Paragraph(f"• <b>Warning:</b> {wmsg}", small))
    story.append(Spacer(1, 8))

    sdf: pd.DataFrame = comparison.get("structural_df", pd.DataFrame())
    if not sdf.empty:
        story.append(Paragraph("Structural & Review Comparison", styles["Heading2"]))
        cols = ["Design", "Parse Status", "Code Lines", "Ports", "Complexity", "Lint Hints", "Checklist Index", "Review Priority"]
        present = [c for c in cols if c in sdf.columns]
        data = [present] + sdf[present].astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b4965")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c9d4")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.extend([t, Spacer(1, 10)])

    sydf: pd.DataFrame = comparison.get("synthesis_df", pd.DataFrame())
    if not sydf.empty:
        story.append(Paragraph("Predicted Synthesis Metrics (Dataset-Native Units)", styles["Heading2"]))
        data2 = [list(sydf.columns)] + sydf.round(4).astype(str).values.tolist()
        t2 = Table(data2, repeatRows=1)
        t2.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c7fb8")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c9d4")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t2)

    doc.build(story)
    return buf.getvalue()
