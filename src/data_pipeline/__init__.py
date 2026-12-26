"""Compatibility shim — canonical implementation moved to backend.data_validation."""
from backend.data_validation import (
    assign_group_splits,
    audit_defect_records,
    audit_synthesis_records,
    compute_outlier_flags,
    write_pipeline_outputs,
)

__all__ = [
    "assign_group_splits",
    "audit_defect_records",
    "audit_synthesis_records",
    "compute_outlier_flags",
    "write_pipeline_outputs",
]
