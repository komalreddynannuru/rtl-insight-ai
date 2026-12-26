"""Compatibility shim — canonical implementation moved to backend.rtl_parser & backend.feature_extraction."""
from backend.feature_extraction import (
    FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION,
    extract_features_from_file,
    extract_features_from_source,
)
from backend.rtl_parser import (
    SUPPORTED_SUBSET,
    UNSUPPORTED_CONSTRUCTS,
    ParseResult,
    parse_rtl_file,
    parse_rtl_source,
)

__all__ = [
    "FEATURE_COLUMNS",
    "FEATURE_SCHEMA_VERSION",
    "SUPPORTED_SUBSET",
    "UNSUPPORTED_CONSTRUCTS",
    "ParseResult",
    "extract_features_from_file",
    "extract_features_from_source",
    "parse_rtl_file",
    "parse_rtl_source",
]
