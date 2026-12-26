"""Public API for RTL feature extraction and versioned schema enforcement."""

from .extractor import (
    extract_features_batch,
    extract_features_from_file,
    extract_features_from_source,
    validate_feature_vector,
)
from .schema import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    FEATURE_GROUPS,
    FEATURE_SCHEMA_VERSION,
)

__all__ = [
    "FEATURE_COLUMNS",
    "FEATURE_DESCRIPTIONS",
    "FEATURE_GROUPS",
    "FEATURE_SCHEMA_VERSION",
    "extract_features_batch",
    "extract_features_from_file",
    "extract_features_from_source",
    "validate_feature_vector",
]
