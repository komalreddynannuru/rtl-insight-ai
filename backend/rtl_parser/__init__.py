"""Public API for RTL upload validation and safe Verilog/SystemVerilog parsing."""

from .parser import (
    SUPPORTED_SUBSET,
    UNSUPPORTED_CONSTRUCTS,
    ParseResult,
    parse_rtl_file,
    parse_rtl_source,
)
from .upload_validator import (
    ALLOWED_EXTENSIONS,
    DEFAULT_MAX_UPLOAD_BYTES,
    UploadValidationResult,
    sanitize_filename,
    validate_uploaded_bytes,
    validate_uploaded_rtl,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "SUPPORTED_SUBSET",
    "UNSUPPORTED_CONSTRUCTS",
    "ParseResult",
    "UploadValidationResult",
    "parse_rtl_file",
    "parse_rtl_source",
    "sanitize_filename",
    "validate_uploaded_bytes",
    "validate_uploaded_rtl",
]
