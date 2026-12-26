"""Configuration and verified target definitions for Engine 2: Pre-Synthesis Prediction (MetRex)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "synthesis_prediction"
EXPERIMENT_DIR = ROOT / "experiments" / "synthesis_prediction"
METREX_PROCESSED_CSV = ROOT / "datasets" / "processed" / "metrex_validated_training_eligible.csv"
METREX_AUDIT_JSON = ROOT / "datasets" / "reports" / "metrex_audit_report.json"
ENGINE2_MULTI_CSV = ROOT / "datasets" / "processed" / "engine2_multidataset_validated.csv"
ENGINE2_MULTI_AUDIT_JSON = ROOT / "datasets" / "reports" / "engine2_multi_audit_report.json"

RANDOM_SEED = 42

# Verified pre-layout logic-synthesis targets from scale-lab/MetRex
# (Yosys + Skywater 130nm PDK).
TARGET_METADATA: dict[str, dict] = {
    "cell_count": {
        "display_name": "Pre-Synthesis Cell Count",
        "source_file": "metrex.json (synth)",
        "unit": "standard cells (Yosys / Skywater 130nm, pre-P&R)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
    "area_um2": {
        "display_name": "Pre-Layout Silicon Area",
        "source_file": "metrex.json (area)",
        "unit": "µm² (Skywater 130nm standard-cell area)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
    "delay_ns": {
        "display_name": "Critical Path Delay",
        "source_file": "metrex.json (delay)",
        "unit": "ns (Skywater 130nm pre-layout logic delay)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
    "static_power_nw": {
        "display_name": "Static Leakage Power",
        "source_file": "metrex.json (static_power)",
        "unit": "nW (Skywater 130nm leakage power)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
}

VERIFIED_TARGETS: list[str] = list(TARGET_METADATA.keys())
UNSUPPORTED_TARGETS: list[str] = ["dynamic_power"]

SYNTHESIS_ENGINE_DISCLAIMER = (
    "Predictions are ML estimates trained on 24,029 validated Verilog modules "
    "from MetRex (pre-layout Yosys logic synthesis targeting the Skywater 130nm PDK). "
    "They estimate pre-P&R cell count, silicon area (µm²), combinational/logic delay (ns), "
    "and static leakage power (nW). Dynamic switching power, clock-tree buffers, and "
    "routing parasitics are not included; results are not equivalent to EDA signoff."
)

METADATA_FILE = "metadata.json"
PREP_FILE = "preprocessor.joblib"
OOD_FILE = "ood_detector.joblib"
