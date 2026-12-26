"""Configuration and domain mappings for Engine 1: RTL Defect Detection."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "defect_detection"
EXPERIMENT_DIR = ROOT / "experiments" / "defect_detection"
VERIBUGBENCH_RAW_DIR = ROOT / "datasets" / "raw" / "veribugbench"

RANDOM_SEED = 42

# Transparent grouping of the 19 VeriBugBench inverse mutation operators
# into 6 domain-meaningful fault families so rare operators (e.g., AssignB2N=7,
# PartselectInsert=8) have reliable validation/test support.
FAULT_FAMILY_MAP: dict[str, str] = {
    "ExprDelete": "expression",
    "ExprInsert": "expression",
    "ExprUpdate": "expression",
    "NSubInsert": "statement_branch",
    "NSubDelete": "statement_branch",
    "NSubUpdate": "statement_branch",
    "NSubMove": "statement_branch",
    "PointerInsert": "pointer_index",
    "PointerUpdate": "pointer_index",
    "PointerDelete": "pointer_index",
    "EdgeFlip": "clock_edge",
    "EdgeDelete": "clock_edge",
    "EdgeInsert": "clock_edge",
    "PartselectDelete": "partselect_slice",
    "PartselectUpdate": "partselect_slice",
    "PartselectInsert": "partselect_slice",
    "AssignN2B": "assign_io",
    "IOFlip": "assign_io",
    "AssignB2N": "assign_io",
}

DEFECT_ENGINE_DISCLAIMER = (
    "Predictions reflect similarity to real-world commit bug-fix patterns (HWE-bench), "
    "curated RTL bugs (VeriDebug/CirFix), synthetic mutations (VeriBugBench v1.0), "
    "and verified clean RTL baselines. A flagged pattern is NOT a confirmed functional "
    "hardware bug unless independently verified via simulation or formal checking."
)

MULTI_DEFECT_CSV = ROOT / "datasets" / "processed" / "engine1_multidataset_validated.csv"
MULTI_DEFECT_AUDIT_JSON = ROOT / "datasets" / "reports" / "engine1_multi_audit_report.json"

BINARY_MODEL_FILE = "binary_model.joblib"
BINARY_PREP_FILE = "binary_preprocessor.joblib"
BINARY_OOD_FILE = "binary_ood_detector.joblib"
MULTICLASS_MODEL_FILE = "multiclass_model.joblib"
MULTICLASS_PREP_FILE = "multiclass_preprocessor.joblib"
MULTICLASS_OOD_FILE = "multiclass_ood_detector.joblib"
METADATA_FILE = "metadata.json"
