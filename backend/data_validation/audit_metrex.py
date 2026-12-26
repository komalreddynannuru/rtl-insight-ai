"""Streaming audit, cleaning, and validation pipeline for scale-lab/MetRex.

Extracts verified pre-layout Yosys + Skywater 130nm synthesis labels:
  - cell_count: sum of gate instance counts in 'synth' field
  - area_um2: total area in um^2 from 'area' field
  - delay_ns: total critical-path delay from 'delay' field
  - static_power_nw: total static/leakage power from 'static_power' field

Enforces strict cleaning on 16 GB RAM laptop:
- Streams line-by-line (never loads 136 MB raw JSON strings simultaneously).
- Parses every RTL design using Phase 2 pure-Python parser (schema 1.0.0).
- Excludes empty/unreadable, syntax-error, exact/near duplicate RTL, missing
  or non-positive targets, and conflicting-label duplicates.
- Flags degenerate Yosys optimizations (e.g., cell_count <= 1 on multi-line RTL)
  and Tukey IQR*3.0 outliers cleanly.
- Produces leakage-free GroupKFold-ready split column by normalized_sha256.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.data_validation.pipeline import assign_group_splits, compute_outlier_flags
from backend.feature_extraction import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION
from backend.rtl_parser import parse_rtl_source

METREX_RAW = ROOT / "datasets" / "raw" / "metrex" / "metrex.json"
DATASETS_DIR = ROOT / "datasets"

TARGET_COLS = ["cell_count", "area_um2", "delay_ns", "static_power_nw"]

_SYNTH_CELL_RE = re.compile(r"\b(\d+)\s+[A-Za-z_][A-Za-z0-9_]*")
_AREA_RE = re.compile(r"Thus,\s*the\s+total\s+area\s+is\s+([0-9eE.+-]+)", re.IGNORECASE)
_DELAY_RE = re.compile(r"Thus,\s*the\s+total\s+delay\s+is\s+([0-9eE.+-]+)", re.IGNORECASE)
_POWER_RE = re.compile(r"Thus,\s*the\s+total\s+static\s+power\s+is\s+([0-9eE.+-]+)", re.IGNORECASE)


def extract_metrex_targets(row: dict[str, Any]) -> dict[str, float | int | None]:
    synth_txt = str(row.get("synth", ""))
    # Extract after 'After synthesis, this design has ...'
    after_idx = synth_txt.lower().find("has ")
    synth_body = synth_txt[after_idx + 4 :] if after_idx != -1 else synth_txt
    counts = [int(m) for m in _SYNTH_CELL_RE.findall(synth_body)]
    cell_count = sum(counts) if counts else None

    def _grab(pat: re.Pattern[str], txt: str) -> float | None:
        m = pat.search(txt)
        if not m:
            return None
        try:
            return float(m.group(1).rstrip("."))
        except ValueError:
            return None

    return {
        "cell_count": cell_count,
        "area_um2": _grab(_AREA_RE, str(row.get("area", ""))),
        "delay_ns": _grab(_DELAY_RE, str(row.get("delay", ""))),
        "static_power_nw": _grab(_POWER_RE, str(row.get("static_power", ""))),
    }


def run_metrex_audit(max_rows: int | None = None) -> dict[str, Any]:
    if not METREX_RAW.exists():
        raise FileNotFoundError(f"Missing MetRex raw file: {METREX_RAW}")

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    json_errors = 0
    seen_sha: set[str] = set()
    seen_norm: set[str] = set()
    parse_counts: Counter[str] = Counter()

    print(f"[MetRex Audit] Streaming {METREX_RAW}...")
    with METREX_RAW.open("r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if max_rows is not None and idx >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                json_errors += 1
                continue

            rtl = str(obj.get("RTL", ""))
            targets = extract_metrex_targets(obj)
            pr = parse_rtl_source(rtl, source_name=f"metrex_{idx}.v")
            parse_counts[pr.parse_status] += 1

            is_exact_dup = bool(pr.sha256 and pr.sha256 in seen_sha)
            is_near_dup = bool(not is_exact_dup and pr.normalized_sha256 and pr.normalized_sha256 in seen_norm)
            if pr.sha256:
                seen_sha.add(pr.sha256)
            if pr.normalized_sha256:
                seen_norm.add(pr.normalized_sha256)

            mod_name = pr.modules[0] if pr.modules else f"unnamed_{idx}"
            records.append(
                {
                    "record_id": f"metrex_{idx}",
                    "design_family": pr.normalized_sha256[:16] if pr.normalized_sha256 else f"row_{idx}",
                    "module_name": mod_name,
                    "parse_status": pr.parse_status,
                    "syntax_errors": "; ".join(pr.syntax_errors)[:200],
                    "unsupported_constructs": "; ".join(pr.unsupported_constructs),
                    "sha256": pr.sha256,
                    "normalized_sha256": pr.normalized_sha256,
                    "is_exact_dup": is_exact_dup,
                    "is_near_dup": is_near_dup,
                    **targets,
                    **pr.features,
                }
            )
            if (idx + 1) % 5000 == 0:
                print(f"  Parsed {idx + 1} rows...")

    df = pd.DataFrame(records)
    print(f"  Total parsed rows={len(df)} in {time.perf_counter() - t0:.1f}s")

    # Classify each record: Validated | Unverified | Excluded
    statuses: list[str] = []
    reasons: list[str] = []
    for r in df.itertuples(index=False):
        if r.parse_status == "empty_or_unreadable":
            statuses.append("Excluded")
            reasons.append("empty_or_unreadable_rtl")
        elif r.is_exact_dup:
            statuses.append("Excluded")
            reasons.append("exact_duplicate_rtl")
        elif r.is_near_dup:
            statuses.append("Excluded")
            reasons.append("near_duplicate_normalized_rtl")
        elif r.parse_status == "syntax_error":
            statuses.append("Excluded")
            reasons.append("rtl_syntax_error")
        elif any(
            getattr(r, t) is None or pd.isna(getattr(r, t)) or float(getattr(r, t)) <= 0
            for t in TARGET_COLS
        ):
            statuses.append("Excluded")
            reasons.append("missing_or_nonpositive_synthesis_target")
        elif r.parse_status == "partial_unsupported":
            statuses.append("Unverified")
            reasons.append("contains_unsupported_sv_or_macro_constructs")
        elif r.cell_count == 1 and r.code_lines > 15 and r.num_outputs > 1:
            # Flag likely trivial/optimized-away synthesis (keep as Unverified rather than corrupting training!)
            statuses.append("Unverified")
            reasons.append("degenerate_single_cell_synthesis")
        else:
            statuses.append("Validated")
            reasons.append("ok")

    df["audit_status"] = statuses
    df["audit_reason"] = reasons

    # Outlier diagnostics on Validated subset (informational)
    val_df = df[df["audit_status"] == "Validated"].copy()
    outlier_stats = {}
    for t in TARGET_COLS:
        flags, st = compute_outlier_flags(val_df[t])
        val_df[f"outlier_{t}"] = flags
        outlier_stats[t] = st

    split_info = {}
    if not val_df.empty:
        s, split_info = assign_group_splits(val_df, group_col="design_family")
        val_df["split"] = s

    # Save cleaned/processed/rejected/reports
    for sub in ("cleaned", "processed", "rejected", "reports"):
        (DATASETS_DIR / sub).mkdir(parents=True, exist_ok=True)

    rej_df = df[df["audit_status"] != "Validated"].copy()
    # Keep CSV disk footprint small by dropping redundant big text cols (none stored!)
    df.to_csv(DATASETS_DIR / "cleaned" / "metrex_all_audited.csv", index=False)
    val_df.to_csv(DATASETS_DIR / "processed" / "metrex_validated_training_eligible.csv", index=False)
    rej_df.to_csv(DATASETS_DIR / "rejected" / "metrex_rejected_or_unverified.csv", index=False)

    summary = {
        "dataset_name": "MetRex (Yosys + Skywater 130nm Pre-P&R Logic Synthesis)",
        "source_url": "https://huggingface.co/datasets/scale-lab/MetRex",
        "license": "BSD-3-Clause",
        "schema_version": FEATURE_SCHEMA_VERSION,
        "original_record_count": int(len(df)),
        "json_parse_errors": int(json_errors),
        "validated_count": int((df["audit_status"] == "Validated").sum()),
        "unverified_count": int((df["audit_status"] == "Unverified").sum()),
        "excluded_count": int((df["audit_status"] == "Excluded").sum()),
        "corrupted_unreadable_rtl_count": int(parse_counts.get("empty_or_unreadable", 0)),
        "exact_duplicate_count": int(df["is_exact_dup"].sum()),
        "near_duplicate_count": int(df["is_near_dup"].sum()),
        "parse_status_counts": dict(parse_counts),
        "rtl_parse_success_rate": round(
            (parse_counts.get("ok", 0) + parse_counts.get("partial_unsupported", 0)) / max(1, len(df)), 4
        ),
        "rtl_to_report_match_rate": round(
            1.0 - float((df["audit_reason"] == "missing_or_nonpositive_synthesis_target").mean()), 4
        ),
        "target_missing_counts": {t: int(df[t].isna().sum()) for t in TARGET_COLS},
        "target_nonpositive_counts": {t: int((pd.to_numeric(df[t], errors="coerce") <= 0).sum()) for t in TARGET_COLS},
        "audit_reason_counts": {str(k): int(v) for k, v in df["audit_reason"].value_counts().items()},
        "outlier_stats_validated": outlier_stats,
        "split_info": split_info,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (DATASETS_DIR / "reports" / "metrex_audit_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[MetRex Audit] Done in {summary['elapsed_seconds']}s: "
        f"orig={summary['original_record_count']}, validated={summary['validated_count']}, "
        f"unverified={summary['unverified_count']}, excluded={summary['excluded_count']}"
    )
    return summary


if __name__ == "__main__":
    run_metrex_audit()
