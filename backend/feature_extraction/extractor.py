"""Feature extraction helpers and schema-consistency validators."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from backend.feature_extraction.schema import FEATURE_COLUMNS, FEATURE_SCHEMA_VERSION


def validate_feature_vector(
    features: dict[str, Any],
    schema_version: str = FEATURE_SCHEMA_VERSION,
) -> tuple[bool, list[str]]:
    """Verify exact feature presence, finite numeric values, and schema version."""
    errors: list[str] = []
    if schema_version != FEATURE_SCHEMA_VERSION:
        errors.append(
            f"Schema version mismatch: expected {FEATURE_SCHEMA_VERSION}, got {schema_version}."
        )
    missing = [c for c in FEATURE_COLUMNS if c not in features]
    if missing:
        errors.append(f"Missing required feature(s): {missing[:10]}")
    bad_vals = []
    for c in FEATURE_COLUMNS:
        if c not in features:
            continue
        v = features[c]
        if v is None or isinstance(v, bool):
            bad_vals.append(c)
            continue
        try:
            fv = float(v)
            if not math.isfinite(fv):
                bad_vals.append(c)
        except (TypeError, ValueError):
            bad_vals.append(c)
    if bad_vals:
        errors.append(f"Non-numeric or non-finite feature value(s): {bad_vals[:10]}")
    return len(errors) == 0, errors


def extract_features_from_source(source: str, source_name: str = "<string>") -> dict[str, float | int]:
    """Extract ordered feature dictionary from RTL source text."""
    from backend.rtl_parser.parser import parse_rtl_source

    feats = parse_rtl_source(source, source_name=source_name).features
    return {col: feats[col] for col in FEATURE_COLUMNS}


def extract_features_from_file(path: str | Path) -> dict[str, float | int]:
    """Extract ordered feature dictionary from an RTL file on disk."""
    from backend.rtl_parser.parser import parse_rtl_file

    feats = parse_rtl_file(path).features
    return {col: feats[col] for col in FEATURE_COLUMNS}


def extract_features_batch(paths: list[str | Path]) -> pd.DataFrame:
    """Batch-extract a schema-aligned DataFrame including parse status metadata."""
    from backend.rtl_parser.parser import parse_rtl_file

    rows: list[dict[str, Any]] = []
    for p in paths:
        res = parse_rtl_file(p)
        rows.append(
            {
                "source_name": res.source_name,
                "parse_status": res.parse_status,
                "module_count": len(res.modules),
                "sha256": res.sha256,
                "normalized_sha256": res.normalized_sha256,
                **{col: res.features[col] for col in FEATURE_COLUMNS},
            }
        )
    return pd.DataFrame(rows)
