"""Strict upload validation for Verilog/SystemVerilog RTL files.

Design guarantees:
- Allowlists only '.v' and '.sv' extensions (case-insensitive).
- Enforces configurable max file size (default 5 MB for interactive uploads).
- Rejects empty, whitespace-only, NUL-byte/binary, and unreadable files.
- Sanitizes uploaded filenames (strips directory paths & unsafe characters).
- NEVER executes uploaded RTL as shell commands or arbitrary code.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_EXTENSIONS: tuple[str, ...] = (".v", ".sv")
DEFAULT_MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MB interactive safety cap


@dataclass
class UploadValidationResult:
    """Result of validating an uploaded RTL file or in-memory byte payload."""

    is_valid: bool
    original_filename: str
    sanitized_filename: str
    extension: str
    size_bytes: int
    encoding_used: str = ""
    sha256: str = ""
    text: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "original_filename": self.original_filename,
            "sanitized_filename": self.sanitized_filename,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "encoding_used": self.encoding_used,
            "sha256": self.sha256,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal components and unsafe characters."""
    # Replace backslashes too so POSIX/Windows traversal is neutralized uniformly
    base = Path(filename.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    if not base:
        return "uploaded_design.v"
    return base[:128]


def validate_uploaded_bytes(
    data: bytes,
    filename: str,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> UploadValidationResult:
    """Validate raw uploaded bytes and filename safely in memory."""
    orig = filename or ""
    sanitized = sanitize_filename(orig)
    ext = Path(orig.replace("\\", "/")).suffix.lower()
    errors: list[str] = []
    warnings: list[str] = []

    if not orig or not orig.strip():
        errors.append("Filename is missing or empty.")

    if ext not in ALLOWED_EXTENSIONS:
        errors.append(
            f"Unsupported file extension '{ext or '<none>'}'. "
            f"Allowed extensions: {', '.join(ALLOWED_EXTENSIONS)}."
        )

    size_bytes = len(data)
    sha256 = hashlib.sha256(data).hexdigest() if data else ""

    if size_bytes == 0:
        errors.append("Uploaded file is empty (0 bytes).")
    elif size_bytes > max_bytes:
        errors.append(
            f"File size ({size_bytes:,} bytes) exceeds the safety limit "
            f"({max_bytes:,} bytes)."
        )

    if b"\x00" in data:
        errors.append("File contains NUL bytes and appears to be binary or corrupted.")

    if errors:
        return UploadValidationResult(
            is_valid=False,
            original_filename=orig,
            sanitized_filename=sanitized,
            extension=ext,
            size_bytes=size_bytes,
            sha256=sha256,
            errors=errors,
            warnings=warnings,
        )

    # Decode safely
    encoding_used = "utf-8"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = data.decode("latin-1")
            encoding_used = "latin-1"
            warnings.append(
                "File is not valid UTF-8; decoded using Latin-1 fallback. "
                "Verify comments or special characters."
            )
        except Exception as exc:
            return UploadValidationResult(
                is_valid=False,
                original_filename=orig,
                sanitized_filename=sanitized,
                extension=ext,
                size_bytes=size_bytes,
                sha256=sha256,
                errors=[f"Unable to decode file contents: {exc}"],
                warnings=warnings,
            )

    if not text.strip():
        return UploadValidationResult(
            is_valid=False,
            original_filename=orig,
            sanitized_filename=sanitized,
            extension=ext,
            size_bytes=size_bytes,
            encoding_used=encoding_used,
            sha256=sha256,
            errors=["File contains only whitespace."],
            warnings=warnings,
        )

    if ext == ".sv":
        warnings.append(
            "SystemVerilog (.sv) files are analyzed using a documented subset; "
            "unsupported SV constructs (interfaces, classes, assertions, packages) "
            "will be explicitly flagged rather than silently assumed parsed."
        )

    if size_bytes > 1024 * 1024:
        warnings.append(
            f"Large RTL file ({size_bytes / (1024 * 1024):.2f} MB); "
            "parsing may take a moment on laptop hardware."
        )

    return UploadValidationResult(
        is_valid=True,
        original_filename=orig,
        sanitized_filename=sanitized,
        extension=ext,
        size_bytes=size_bytes,
        encoding_used=encoding_used,
        sha256=sha256,
        text=text,
        errors=[],
        warnings=warnings,
    )


def validate_uploaded_rtl(
    path: str | Path,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> UploadValidationResult:
    """Validate an RTL file from disk before parsing."""
    p = Path(path)
    orig = p.name
    sanitized = sanitize_filename(orig)
    ext = p.suffix.lower()

    if not p.exists() or not p.is_file():
        return UploadValidationResult(
            is_valid=False,
            original_filename=orig,
            sanitized_filename=sanitized,
            extension=ext,
            size_bytes=0,
            errors=[f"File not found: {p}"],
        )

    # Check extension & size BEFORE reading large untrusted files into RAM
    if ext not in ALLOWED_EXTENSIONS:
        return UploadValidationResult(
            is_valid=False,
            original_filename=orig,
            sanitized_filename=sanitized,
            extension=ext,
            size_bytes=p.stat().st_size,
            errors=[
                f"Unsupported file extension '{ext or '<none>'}'. "
                f"Allowed extensions: {', '.join(ALLOWED_EXTENSIONS)}."
            ],
        )

    fsize = p.stat().st_size
    if fsize > max_bytes:
        return UploadValidationResult(
            is_valid=False,
            original_filename=orig,
            sanitized_filename=sanitized,
            extension=ext,
            size_bytes=fsize,
            errors=[
                f"File size ({fsize:,} bytes) exceeds the safety limit "
                f"({max_bytes:,} bytes)."
            ],
        )

    return validate_uploaded_bytes(p.read_bytes(), orig, max_bytes=max_bytes)
