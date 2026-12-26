"""Transparent RTL Quality Assessment, Improvement Assistant & Review-Priority Risk Analysis.

Strict honesty rules:
- Explicitly separates deterministic/rule-based indicators from ML model predictions.
- Publishes exact indicator definitions and weighting methodology (no opaque magic scores).
- Improvement suggestions are rule-based hints only: NEVER overwrite uploaded RTL and
  NEVER claim suggested code is functionally verified.
- Risk analysis produces a DESIGN-REVIEW PRIORITY, NOT a probability of hardware failure.
"""
from __future__ import annotations

from typing import Any

from backend.rtl_parser import ParseResult

# Transparent, documented heuristic checklist weights (sum = 100 for parseable RTL)
QUALITY_METHODOLOGY = [
    {"indicator": "Parse & Structural Validity", "max_points": 30, "type": "rule_based", "rule": "30 if parse_status=='ok'; 18 if 'partial_unsupported' (SV subset caveats); 0 if syntax/readability error."},
    {"indicator": "Suspicious Coding Patterns", "max_points": 30, "type": "rule_based", "rule": "Starts at 30; deducts 6 per blocking-in-seq or nonblocking-in-comb block, 4 per literal overflow hint, 3 per case-without-default (capped at 30)."},
    {"indicator": "Structural Complexity & Nesting", "max_points": 20, "type": "rule_based", "rule": "20 if complexity <= 40 & nesting <= 3; 14 if complexity <= 120 & nesting <= 5; 8 if complexity <= 300; else 4."},
    {"indicator": "Documentation & Readability", "max_points": 10, "type": "rule_based", "rule": "Comment ratio >= 10% -> 10; >= 3% -> 7; > 0% -> 4; 0% -> 2."},
    {"indicator": "ML Distribution Familiarity (OOD)", "max_points": 10, "type": "ml_uncertainty", "rule": "10 if in-distribution for available engines; 6 if borderline; 3 if out-of-distribution; 5 (neutral) if no ML model available."},
]

_IMPROVEMENT_TEMPLATES: dict[str, dict[str, str]] = {
    "blocking_assign_in_sequential_block": {
        "title": "Review blocking assignment '=' inside sequential block",
        "why": (
            "Mixing blocking ('=') and non-blocking ('<=') assignments in clocked always blocks "
            "can cause simulation-order race conditions or unintended combinational dependencies."
        ),
        "suggestion": (
            "Consider using non-blocking assignments ('<=') for registered state updates in "
            "clocked blocks unless the blocking variable is strictly a local temporary never read "
            "outside that block."
        ),
        "example_pattern": "always @(posedge clk) begin\n    q <= d; // preferred for flip-flop updates\nend",
    },
    "nonblocking_assign_in_combinational_block": {
        "title": "Review non-blocking assignment '<=' inside combinational block",
        "why": (
            "Non-blocking assignments in combinational always blocks can introduce simulation "
            "deltas/mismatches relative to synthesized hardware."
        ),
        "suggestion": (
            "Consider using blocking assignments ('=') inside combinational blocks (always @(*) / "
            "always_comb), ensuring every output is assigned along every branch to avoid latches."
        ),
        "example_pattern": "always @(*) begin\n    y = 1'b0; // default avoids unintended latch\n    if (sel) y = a;\nend",
    },
    "case_without_default": {
        "title": "Consider adding a 'default' branch to case statement",
        "why": (
            "A case statement missing a 'default' branch can infer unintended latches in "
            "combinational logic or leave unreachable FSM states undefined."
        ),
        "suggestion": (
            "If this case is not guaranteed full-case, add a safe 'default:' branch assigning "
            "known reset/safe values. Verify behavior via simulation after editing."
        ),
        "example_pattern": "case (sel)\n    2'b00: y = a;\n    default: y = 1'b0;\nendcase",
    },
    "literal_width_overflow_hint": {
        "title": "Check sized literal width against numeric value",
        "why": (
            "A Verilog literal whose value exceeds its declared bit width is silently truncated "
            "by synthesis/simulation tools."
        ),
        "suggestion": (
            "Confirm whether truncation is intentional; otherwise widen the literal bit-width "
            "and verify the destination signal width matches."
        ),
        "example_pattern": "wire [4:0] val = 5'd20; // sized to hold 0..31 without truncation",
    },
}


def build_improvement_suggestions(parse_result: ParseResult) -> list[dict[str, Any]]:
    """Generate non-destructive, rule-based improvement suggestions for suspicious patterns."""
    suggestions: list[dict[str, Any]] = []
    for finding in parse_result.suspicious_patterns:
        pat = finding.get("pattern", "")
        tpl = _IMPROVEMENT_TEMPLATES.get(pat)
        if not tpl:
            continue
        suggestions.append(
            {
                "source": "rule_based_heuristic",
                "pattern": pat,
                "line": finding.get("line"),
                "severity": finding.get("severity", "info"),
                "original_snippet": finding.get("snippet", ""),
                "title": tpl["title"],
                "explanation": tpl["why"],
                "suggestion": tpl["suggestion"],
                "illustrative_pattern": tpl["example_pattern"],
                "verification_note": "Illustrative suggestion only — NOT automatically applied and NOT functionally verified.",
            }
        )
    if parse_result.parse_status == "syntax_error":
        suggestions.insert(
            0,
            {
                "source": "rule_based_parser_check",
                "pattern": "syntax_error",
                "line": None,
                "severity": "high",
                "original_snippet": "",
                "title": "Resolve structural syntax errors before analysis",
                "explanation": "; ".join(parse_result.syntax_errors),
                "suggestion": "Verify matched module/endmodule, begin/end, case/endcase, parentheses, and closed /* */ comments.",
                "illustrative_pattern": "",
                "verification_note": "Syntax check only — run a full Verilog compiler/simulator when available.",
            },
        )
    return suggestions


def assess_rtl_quality(
    parse_result: ParseResult,
    defect_result: dict[str, Any] | None = None,
    synthesis_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a transparent, rubric-based RTL quality assessment & review-priority risk."""
    f = parse_result.features
    indicators: list[dict[str, Any]] = []

    # 1. Parse validity (30 pts)
    if parse_result.parse_status == "ok":
        p_pts = 30
    elif parse_result.parse_status == "partial_unsupported":
        p_pts = 18
    else:
        p_pts = 0
    indicators.append(
        {
            "indicator": "Parse & Structural Validity",
            "type": "rule_based",
            "value": parse_result.parse_status,
            "score": p_pts,
            "max_score": 30,
            "note": (
                "No structural errors detected within supported subset."
                if p_pts == 30
                else (
                    f"Unsupported constructs flagged: {', '.join(parse_result.unsupported_constructs)}"
                    if p_pts == 18
                    else "; ".join(parse_result.syntax_errors)
                )
            ),
        }
    )

    # 2. Suspicious coding patterns (30 pts)
    b_seq = int(f.get("pattern_blocking_in_seq", 0))
    nb_comb = int(f.get("pattern_nonblocking_in_comb", 0))
    case_nd = int(f.get("pattern_case_no_default", 0))
    w_ovf = int(f.get("pattern_width_mismatch_hint", 0))
    ded = min(30, 6 * (b_seq + nb_comb) + 4 * w_ovf + 3 * case_nd)
    pat_pts = 30 - ded
    indicators.append(
        {
            "indicator": "Suspicious Coding Patterns",
            "type": "rule_based",
            "value": f"blk_in_seq={b_seq}, nb_in_comb={nb_comb}, case_no_def={case_nd}, width_hint={w_ovf}",
            "score": pat_pts,
            "max_score": 30,
            "note": "Heuristic lint hints ONLY — not confirmed functional bugs.",
        }
    )

    # 3. Structural complexity (20 pts)
    comp = float(f.get("structural_complexity_score", 0.0))
    nest = int(f.get("max_nesting_depth", 0))
    if comp <= 40 and nest <= 3:
        c_pts = 20
    elif comp <= 120 and nest <= 5:
        c_pts = 14
    elif comp <= 300:
        c_pts = 8
    else:
        c_pts = 4
    indicators.append(
        {
            "indicator": "Structural Complexity & Nesting",
            "type": "rule_based",
            "value": f"complexity={comp:.1f}, max_nesting={nest}",
            "score": c_pts,
            "max_score": 20,
            "note": "Approximate structural complexity (not gate count or timing difficulty).",
        }
    )

    # 4. Documentation / comment ratio (10 pts)
    total_lines = max(1, int(f.get("total_lines", 0)))
    comment_lines = int(f.get("comment_lines", 0))
    c_ratio = comment_lines / total_lines
    if c_ratio >= 0.10:
        d_pts = 10
    elif c_ratio >= 0.03:
        d_pts = 7
    elif comment_lines > 0:
        d_pts = 4
    else:
        d_pts = 2
    indicators.append(
        {
            "indicator": "Documentation & Readability",
            "type": "rule_based",
            "value": f"{comment_lines}/{total_lines} comment lines ({c_ratio * 100:.1f}%)",
            "score": d_pts,
            "max_score": 10,
            "note": "Rule-based readability proxy only.",
        }
    )

    # 5. ML OOD / uncertainty indicator (10 pts)
    ood_levels: list[str] = []
    if defect_result and defect_result.get("status") == "ok":
        bp = defect_result.get("binary_prediction", {})
        if bp.get("ood"):
            ood_levels.append(bp["ood"]["ood_status"])
    if synthesis_result and synthesis_result.get("status") == "ok" and synthesis_result.get("ood"):
        ood_levels.append(synthesis_result["ood"]["ood_status"])

    if not ood_levels:
        u_pts = 5
        u_val = "models_not_evaluated"
        u_note = "Neutral score because no ML OOD assessment was available."
    elif "out_of_distribution" in ood_levels:
        u_pts = 3
        u_val = "out_of_distribution"
        u_note = "Input differs substantially from at least one engine's training distribution."
    elif "borderline" in ood_levels:
        u_pts = 6
        u_val = "borderline"
        u_note = "Some features fall outside typical 1st–99th percentile training ranges."
    else:
        u_pts = 10
        u_val = "in_distribution"
        u_note = "Input features fall within available engines' training distributions."

    indicators.append(
        {
            "indicator": "ML Distribution Familiarity (OOD)",
            "type": "ml_uncertainty",
            "value": u_val,
            "score": u_pts,
            "max_score": 10,
            "note": u_note,
        }
    )

    total_score = sum(ind["score"] for ind in indicators)
    if parse_result.parse_status in ("syntax_error", "empty_or_unreadable"):
        category = "Syntax / Readability Blocked"
    elif total_score >= 82:
        category = "High Quality (Within Static Subset)"
    elif total_score >= 62:
        category = "Moderate Quality — Standard Review"
    else:
        category = "Needs Manual Review"

    # Interpretable Review-Priority Risk Analysis (NOT failure probability!)
    risk_drivers: list[str] = []
    if parse_result.parse_status in ("syntax_error", "empty_or_unreadable"):
        risk_priority = "Critical — Fix Syntax First"
        risk_drivers.append("Structural syntax or file readability error detected.")
    else:
        points = 0
        if b_seq + nb_comb > 0:
            points += 2
            risk_drivers.append(f"{b_seq + nb_comb} sequential/combinational assignment-style hint(s).")
        if w_ovf > 0:
            points += 1
            risk_drivers.append(f"{w_ovf} sized literal overflow hint(s).")
        if case_nd > 0:
            points += 1
            risk_drivers.append(f"{case_nd} case statement(s) missing 'default'.")
        if comp > 120 or nest > 5:
            points += 1
            risk_drivers.append(f"Elevated structural complexity ({comp:.1f}) or nesting ({nest}).")
        if u_val == "out_of_distribution":
            points += 2
            risk_drivers.append("Out-of-distribution RTL relative to ML training data.")
        if parse_result.parse_status == "partial_unsupported":
            points += 1
            risk_drivers.append("Contains unsupported SystemVerilog constructs.")
        if synthesis_result and synthesis_result.get("status") == "ok":
            wns_p = synthesis_result.get("predictions", {}).get("wns", {})
            if wns_p and wns_p.get("predicted_value", 0) < -1.5:
                points += 1
                risk_drivers.append(
                    f"Model predicts notable negative WNS ({wns_p['predicted_value']:.3f} dataset-native units; low R² proxy)."
                )
        if points >= 5:
            risk_priority = "High Review Priority"
        elif points >= 2:
            risk_priority = "Medium Review Priority"
        else:
            risk_priority = "Low Review Priority"
            if not risk_drivers:
                risk_drivers.append("No major static review triggers detected within the supported subset.")

    return {
        "overall_category": category,
        "transparent_checklist_index": total_score,
        "max_index": 100,
        "indicators": indicators,
        "methodology": QUALITY_METHODOLOGY,
        "score_disclaimer": (
            "Transparent rubric-based static checklist index (90 pts rule-based + 10 pts ML OOD familiarity). "
            "It is NOT a calibrated probability of functional correctness or an industry signoff metric."
        ),
        "risk_analysis": {
            "review_priority": risk_priority,
            "drivers": risk_drivers,
            "disclaimer": (
                "Interpretable design-review priority combining static hints, complexity, "
                "OOD uncertainty, and supported ML estimates. NOT a probability of hardware failure."
            ),
        },
        "improvement_suggestions": build_improvement_suggestions(parse_result),
    }
