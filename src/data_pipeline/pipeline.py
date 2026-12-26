"""Reproducible data cleaning, RTL validation, outlier analysis, and leakage-safe splitting.

Implements Section 5 (Mandatory Dataset Cleaning and Validation Pipeline):
- Never modifies datasets/raw/.
- Classifies every record as: 'Validated', 'Unverified', or 'Excluded'.
- Distinguishes syntax errors from functional defects.
- Distinguishes real-world bugs from generated mutations.
- Prevents duplicate/near-duplicate and design-family leakage across splits.
- Produces auditable JSON/CSV summaries with real measured values only.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.rtl_parser import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION, parse_rtl_file

ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT / "datasets"


def compute_outlier_flags(series: pd.Series, k_iqr: float = 3.0) -> tuple[pd.Series, dict[str, Any]]:
    """Flag extreme numeric outliers using the Tukey IQR fence (k_iqr * IQR).

    Returns (boolean_flag_series, summary_stats_dict).
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 8:
        return pd.Series(False, index=series.index), {
            "evaluated": len(valid) > 0,
            "count_valid": int(len(valid)),
            "count_outliers": 0,
            "method": f"IQR*{k_iqr}",
            "note": "Insufficient sample size (<8) for robust IQR fence",
        }
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0.0:
        return pd.Series(False, index=series.index), {
            "evaluated": True,
            "count_valid": int(len(valid)),
            "count_outliers": 0,
            "q1": q1,
            "q3": q3,
            "iqr": 0.0,
            "method": f"IQR*{k_iqr}",
            "note": "IQR=0; no fence applied",
        }
    lo = q1 - k_iqr * iqr
    hi = q3 + k_iqr * iqr
    flags = numeric.notna() & ((numeric < lo) | (numeric > hi))
    return flags, {
        "evaluated": True,
        "count_valid": int(len(valid)),
        "count_outliers": int(flags.sum()),
        "q1": round(q1, 6),
        "q3": round(q3, 6),
        "iqr": round(iqr, 6),
        "lower_fence": round(lo, 6),
        "upper_fence": round(hi, 6),
        "min": round(float(valid.min()), 6),
        "median": round(float(valid.median()), 6),
        "max": round(float(valid.max()), 6),
        "method": f"IQR*{k_iqr}",
    }


def _stable_hash_bucket(key: str) -> float:
    """Deterministic [0, 1) value for reproducible group assignment."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_group_splits(
    df: pd.DataFrame,
    group_col: str,
    hash_col: str = "normalized_sha256",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.Series, dict[str, Any]]:
    """Assign 'train' / 'val' / 'test' ensuring zero group & near-dup overlap.

    Connected components of (group_col, hash_col) are grouped together so neither
    the same project/design family nor identical normalized RTL can leak across splits.
    """
    if df.empty:
        return pd.Series(dtype=str), {"leakage_check": "empty", "group_overlap": 0, "hash_overlap": 0}

    # Union-Find over row indices to merge shared group_id or normalized_sha256
    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_group: dict[str, int] = {}
    seen_hash: dict[str, int] = {}
    for i, row in enumerate(df.itertuples(index=False)):
        g = str(getattr(row, group_col, ""))
        if g:
            if g in seen_group:
                union(i, seen_group[g])
            else:
                seen_group[g] = i
        h = str(getattr(row, hash_col, "")) if hash_col in df.columns else ""
        if h:
            if h in seen_hash:
                union(i, seen_hash[h])
            else:
                seen_hash[h] = i

    splits: list[str] = []
    comp_split: dict[int, str] = {}
    for i in range(len(df)):
        root = find(i)
        if root not in comp_split:
            # Deterministic bucket from component representative key
            rep_key = f"{df.iloc[root][group_col]}::{df.iloc[root].get(hash_col, '')}"
            b = _stable_hash_bucket(rep_key)
            if b < train_frac:
                comp_split[root] = "train"
            elif b < train_frac + val_frac:
                comp_split[root] = "val"
            else:
                comp_split[root] = "test"
        splits.append(comp_split[root])

    s = pd.Series(splits, index=df.index, name="split")
    # Verify zero leakage
    split_groups = {sp: set(df.loc[s == sp, group_col].astype(str)) for sp in ("train", "val", "test")}
    grp_overlap = (
        len(split_groups["train"] & split_groups["val"])
        + len(split_groups["train"] & split_groups["test"])
        + len(split_groups["val"] & split_groups["test"])
    )
    hash_overlap = 0
    if hash_col in df.columns:
        sh = {
            sp: set(df.loc[(s == sp) & (df[hash_col].astype(str) != ""), hash_col].astype(str))
            for sp in ("train", "val", "test")
        }
        hash_overlap = (
            len(sh["train"] & sh["val"])
            + len(sh["train"] & sh["test"])
            + len(sh["val"] & sh["test"])
        )
    return s, {
        "split_counts": {sp: int((s == sp).sum()) for sp in ("train", "val", "test")},
        "unique_groups": int(df[group_col].nunique()),
        "group_overlap_across_splits": grp_overlap,
        "normalized_hash_overlap_across_splits": hash_overlap,
    }


def audit_defect_records(records: list[dict[str, Any]], dataset_name: str) -> dict[str, Any]:
    """Run full cleaning & validation audit on defect-detection RTL records.

    Expected input record keys:
      record_id, project_id, rtl_path, label (0/1/None), label_type,
      origin ('real_world_bug'|'generated_mutation'|'clean_reference'|'unknown'),
      line_number (optional), metadata (optional dict)
    """
    rows: list[dict[str, Any]] = []
    seen_exact_label: dict[tuple[str, Any], str] = {}
    seen_norm_labels: dict[str, set[Any]] = defaultdict(set)
    seen_exact_hash: set[str] = set()
    dup_exact = 0
    dup_near = 0
    corrupted_count = 0
    parse_status_counts: Counter[str] = Counter()

    parsed_cache: dict[str, Any] = {}
    for rec in records:
        rtl_path = rec.get("rtl_path")
        p_key = str(rtl_path)
        if p_key not in parsed_cache:
            parsed_cache[p_key] = parse_rtl_file(rtl_path) if rtl_path else None
        pr = parsed_cache[p_key]

        if pr is None:
            parse_status = "empty_or_unreadable"
            corrupted_count += 1
            sha = ""
            nsha = ""
            feats = {c: np.nan for c in FEATURE_COLUMNS}
            syntax_errs = ["Missing RTL path"]
            unsup = []
        else:
            parse_status = pr.parse_status
            if parse_status == "empty_or_unreadable":
                corrupted_count += 1
            sha = pr.sha256
            nsha = pr.normalized_sha256
            feats = pr.features
            syntax_errs = pr.syntax_errors
            unsup = pr.unsupported_constructs

        parse_status_counts[parse_status] += 1
        label = rec.get("label")
        if label is not None and nsha:
            seen_norm_labels[nsha].add(label)

        is_exact_dup = False
        if sha:
            if (sha, label) in seen_exact_label:
                is_exact_dup = True
                dup_exact += 1
            else:
                seen_exact_label[(sha, label)] = rec["record_id"]
            if sha in seen_exact_hash:
                pass
            seen_exact_hash.add(sha)

        row = {
            "record_id": rec["record_id"],
            "project_id": rec.get("project_id", "unknown"),
            "rtl_path": p_key,
            "label": label,
            "label_type": rec.get("label_type", "unknown"),
            "origin": rec.get("origin", "unknown"),
            "line_number": rec.get("line_number"),
            "parse_status": parse_status,
            "syntax_error_count": len(syntax_errs),
            "syntax_errors": "; ".join(syntax_errs)[:300],
            "unsupported_constructs": "; ".join(unsup),
            "sha256": sha,
            "normalized_sha256": nsha,
            "is_exact_dup": is_exact_dup,
            **feats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        # Mark near-duplicates (same normalized_sha256 and same label, after first occurrence)
        dup_norm_mask = df.duplicated(subset=["normalized_sha256", "label"], keep="first") & (
            df["normalized_sha256"] != ""
        )
        dup_near = int((dup_norm_mask & ~df["is_exact_dup"]).sum())
        df["is_near_dup"] = dup_norm_mask & ~df["is_exact_dup"]
        # Conflicting labels on identical normalized RTL
        conflict_hashes = {h for h, labs in seen_norm_labels.items() if len(labs) > 1}
        df["has_conflicting_label"] = df["normalized_sha256"].isin(conflict_hashes)
    else:
        conflict_hashes = set()

    # Classify each record: Validated | Unverified | Excluded
    statuses: list[str] = []
    reasons: list[str] = []
    for r in df.itertuples(index=False):
        if r.parse_status == "empty_or_unreadable":
            statuses.append("Excluded")
            reasons.append("empty_or_unreadable_rtl")
        elif r.label is None or (isinstance(r.label, float) and math.isnan(r.label)):
            statuses.append("Unverified")
            reasons.append("missing_label_never_assumed_clean")
        elif r.is_exact_dup:
            statuses.append("Excluded")
            reasons.append("exact_duplicate")
        elif r.parse_status == "syntax_error":
            statuses.append("Excluded")
            reasons.append("rtl_syntax_error_not_assumed_functional_bug")
        elif r.has_conflicting_label:
            statuses.append("Unverified")
            reasons.append("conflicting_label_same_normalized_rtl")
        elif r.is_near_dup:
            statuses.append("Excluded")
            reasons.append("near_duplicate_normalized_rtl")
        elif r.origin == "generated_mutation":
            # Validated as synthetic mutation — explicitly tagged so never confused with real-world bugs
            statuses.append("Validated")
            reasons.append("validated_synthetic_mutation")
        elif r.parse_status == "partial_unsupported":
            statuses.append("Unverified")
            reasons.append("contains_unsupported_sv_constructs")
        else:
            statuses.append("Validated")
            reasons.append("ok")

    df["audit_status"] = statuses
    df["audit_reason"] = reasons

    # Outlier diagnostics on code_lines (informational, NOT auto-excluded)
    outlier_stats = {}
    if not df.empty and "code_lines" in df.columns:
        flags, stats = compute_outlier_flags(df["code_lines"])
        df["outlier_code_lines"] = flags
        outlier_stats["code_lines"] = stats

    validated_df = df[df["audit_status"] == "Validated"].copy()
    split_info = {}
    if not validated_df.empty:
        s, split_info = assign_group_splits(validated_df, group_col="project_id")
        validated_df["split"] = s

    summary = {
        "dataset_name": dataset_name,
        "schema_version": FEATURE_SCHEMA_VERSION,
        "original_record_count": int(len(df)),
        "validated_count": int((df["audit_status"] == "Validated").sum()) if not df.empty else 0,
        "unverified_count": int((df["audit_status"] == "Unverified").sum()) if not df.empty else 0,
        "excluded_count": int((df["audit_status"] == "Excluded").sum()) if not df.empty else 0,
        "corrupted_unreadable_rtl_count": int(corrupted_count),
        "exact_duplicate_count": int(dup_exact),
        "near_duplicate_count": int(dup_near),
        "conflicting_label_hash_count": int(len(conflict_hashes)),
        "parse_status_counts": dict(parse_status_counts),
        "rtl_parse_success_rate": round(
            sum(parse_status_counts[k] for k in ("ok", "partial_unsupported")) / max(1, len(df)), 4
        )
        if not df.empty
        else None,
        "label_distribution": {str(k): int(v) for k, v in df["label"].value_counts(dropna=False).items()}
        if not df.empty
        else {},
        "origin_distribution": {str(k): int(v) for k, v in df["origin"].value_counts(dropna=False).items()}
        if not df.empty
        else {},
        "audit_reason_counts": {str(k): int(v) for k, v in df["audit_reason"].value_counts().items()}
        if not df.empty
        else {},
        "missing_values_summary": {
            c: int(df[c].isna().sum()) for c in ["label", "line_number", "project_id"] if c in df.columns
        },
        "outlier_stats": outlier_stats,
        "split_info": split_info,
    }
    return {"summary": summary, "all_df": df, "validated_df": validated_df}


def audit_synthesis_records(
    records: list[dict[str, Any]], dataset_name: str, target_cols: list[str]
) -> dict[str, Any]:
    """Run full cleaning & validation audit on synthesis-prediction RTL records."""
    rows: list[dict[str, Any]] = []
    parse_status_counts: Counter[str] = Counter()
    corrupted_count = 0
    matched_count = 0
    seen_sha: set[str] = set()
    exact_dup = 0

    for rec in records:
        rtl_path = rec.get("rtl_path")
        has_report = bool(rec.get("report_matched", False))
        if has_report:
            matched_count += 1
        pr = parse_rtl_file(rtl_path) if rtl_path and Path(rtl_path).exists() else None
        if pr is None:
            parse_status = "empty_or_unreadable"
            corrupted_count += 1
            sha, nsha, feats, errs, unsup = "", "", {c: np.nan for c in FEATURE_COLUMNS}, ["Missing RTL"], []
        else:
            parse_status = pr.parse_status
            if parse_status == "empty_or_unreadable":
                corrupted_count += 1
            sha, nsha, feats, errs, unsup = (
                pr.sha256,
                pr.normalized_sha256,
                pr.features,
                pr.syntax_errors,
                pr.unsupported_constructs,
            )
        parse_status_counts[parse_status] += 1

        is_dup = False
        if sha:
            if sha in seen_sha:
                is_dup = True
                exact_dup += 1
            seen_sha.add(sha)

        row = {
            "record_id": rec["record_id"],
            "design_family": rec.get("design_family", rec["record_id"]),
            "rtl_path": str(rtl_path),
            "report_matched": has_report,
            "is_augmented": bool(rec.get("is_augmented", False)),
            "technology_node": rec.get("technology_node", "unspecified"),
            "parse_status": parse_status,
            "syntax_errors": "; ".join(errs)[:300],
            "unsupported_constructs": "; ".join(unsup),
            "sha256": sha,
            "normalized_sha256": nsha,
            "is_exact_dup": is_dup,
            **{t: rec.get(t) for t in target_cols},
            **feats,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    outlier_stats: dict[str, Any] = {}
    if not df.empty:
        for t in target_cols:
            if t in df.columns:
                flags, st = compute_outlier_flags(df[t])
                df[f"outlier_{t}"] = flags
                outlier_stats[t] = st

    statuses, reasons = [], []
    for r in df.itertuples(index=False):
        if r.is_augmented:
            statuses.append("Excluded")
            reasons.append("augmented_variant_without_matching_mutated_rtl")
        elif not r.report_matched:
            statuses.append("Excluded")
            reasons.append("unmatched_rtl_to_report")
        elif r.parse_status == "empty_or_unreadable":
            statuses.append("Excluded")
            reasons.append("empty_or_unreadable_rtl")
        elif r.is_exact_dup:
            statuses.append("Excluded")
            reasons.append("exact_duplicate_rtl")
        elif r.parse_status == "syntax_error":
            statuses.append("Excluded")
            reasons.append("rtl_syntax_error")
        else:
            # Check target availability & plausibility
            present = [getattr(r, t) for t in target_cols if getattr(r, t) is not None and not (isinstance(getattr(r, t), float) and math.isnan(getattr(r, t)))]
            if not present:
                statuses.append("Excluded")
                reasons.append("all_targets_missing")
            elif r.parse_status == "partial_unsupported":
                statuses.append("Unverified")
                reasons.append("contains_unsupported_sv_constructs")
            else:
                statuses.append("Validated")
                reasons.append("ok")

    df["audit_status"] = statuses
    df["audit_reason"] = reasons
    validated_df = df[df["audit_status"] == "Validated"].copy()
    split_info = {}
    if not validated_df.empty:
        s, split_info = assign_group_splits(validated_df, group_col="design_family")
        validated_df["split"] = s

    summary = {
        "dataset_name": dataset_name,
        "schema_version": FEATURE_SCHEMA_VERSION,
        "original_record_count": int(len(df)),
        "validated_count": int((df["audit_status"] == "Validated").sum()) if not df.empty else 0,
        "unverified_count": int((df["audit_status"] == "Unverified").sum()) if not df.empty else 0,
        "excluded_count": int((df["audit_status"] == "Excluded").sum()) if not df.empty else 0,
        "corrupted_unreadable_rtl_count": int(corrupted_count),
        "exact_duplicate_count": int(exact_dup),
        "rtl_to_report_match_rate": round(matched_count / max(1, len(df)), 4) if not df.empty else None,
        "parse_status_counts": dict(parse_status_counts),
        "rtl_parse_success_rate": round(
            sum(parse_status_counts[k] for k in ("ok", "partial_unsupported")) / max(1, len(df)), 4
        )
        if not df.empty
        else None,
        "target_missing_counts": {t: int(df[t].isna().sum()) for t in target_cols if t in df.columns},
        "target_nonpositive_counts": {
            t: int((pd.to_numeric(df[t], errors="coerce") <= 0).sum())
            for t in target_cols
            if t in df.columns
        },
        "audit_reason_counts": {str(k): int(v) for k, v in df["audit_reason"].value_counts().items()}
        if not df.empty
        else {},
        "outlier_stats": outlier_stats,
        "split_info": split_info,
    }
    return {"summary": summary, "all_df": df, "validated_df": validated_df}


def write_pipeline_outputs(result: dict[str, Any], slug: str, out_root: Path = DATASETS_DIR) -> dict[str, str]:
    """Persist cleaned, processed, rejected, and report artifacts cleanly."""
    cleaned_dir = out_root / "cleaned"
    processed_dir = out_root / "processed"
    rejected_dir = out_root / "rejected"
    reports_dir = out_root / "reports"
    for d in (cleaned_dir, processed_dir, rejected_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_df: pd.DataFrame = result["all_df"]
    val_df: pd.DataFrame = result["validated_df"]
    rej_df = all_df[all_df["audit_status"] != "Validated"].copy()

    paths = {
        "cleaned_csv": cleaned_dir / f"{slug}_all_audited.csv",
        "processed_csv": processed_dir / f"{slug}_validated_training_eligible.csv",
        "rejected_csv": rejected_dir / f"{slug}_rejected_or_unverified.csv",
        "report_json": reports_dir / f"{slug}_audit_report.json",
    }
    all_df.to_csv(paths["cleaned_csv"], index=False)
    val_df.to_csv(paths["processed_csv"], index=False)
    rej_df.to_csv(paths["rejected_csv"], index=False)
    paths["report_json"].write_text(json.dumps(result["summary"], indent=2), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}
