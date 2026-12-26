"""Configuration and verified target definitions for Engine 2: Synthesis Prediction."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "synthesis_prediction"
EXPERIMENT_DIR = ROOT / "experiments" / "synthesis_prediction"
RAW_SUBSET_DIR = ROOT / "datasets" / "raw" / "circuitnet3_canon600"
TARGETS_CSV = ROOT / "datasets" / "inspected" / "circuitnet3_canon600_targets.csv"

RANDOM_SEED = 42

# ONLY verified targets present in CircuitNet 3.0 public archive.
# Physical silicon 'area' (um^2) is INTENTIONALLY EXCLUDED (PDK/.lib not released).
TARGET_METADATA: dict[str, dict] = {
    "total_power": {
        "display_name": "Total Power",
        "source_file": "power_summary.txt",
        "unit": "dataset-native power unit (unspecified in file; PDK excluded)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
    "cell_count": {
        "display_name": "Synthesized Cell Count",
        "source_file": "feature.json (len)",
        "unit": "cells (instance count)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
    "max_at": {
        "display_name": "Max Endpoint Arrival Time (AT)",
        "source_file": "feature.json (AT)",
        "unit": "dataset-native time unit (unspecified in file; PDK excluded)",
        "strictly_positive": True,
        "allow_log_transform": True,
        "mape_appropriate": True,
    },
    "wns": {
        "display_name": "Worst Negative Slack (WNS)",
        "source_file": "feature.json (min slack)",
        "unit": "dataset-native time unit (negative = timing violation)",
        "strictly_positive": False,
        "allow_log_transform": False,
        "mape_appropriate": False,  # can be negative or near zero
    },
    "tns": {
        "display_name": "Total Negative Slack (TNS)",
        "source_file": "feature.json (sum negative slack)",
        "unit": "dataset-native time unit (negative = cumulative violation)",
        "strictly_positive": False,
        "allow_log_transform": False,
        "mape_appropriate": False,  # can be negative or near zero
    },
    "max_cell_delay": {
        "display_name": "Max Single-Cell Arc Delay",
        "source_file": "feature.json (Delay)",
        "unit": "dataset-native time unit (single-cell arc, NOT path delay)",
        "strictly_positive": True,
        "allow_log_transform": False,
        "mape_appropriate": True,
    },
    "mean_cell_delay": {
        "display_name": "Mean Single-Cell Arc Delay",
        "source_file": "feature.json (Delay)",
        "unit": "dataset-native time unit (single-cell arc, NOT path delay)",
        "strictly_positive": True,
        "allow_log_transform": False,
        "mape_appropriate": True,
    },
}

VERIFIED_TARGETS: list[str] = list(TARGET_METADATA.keys())
UNSUPPORTED_TARGETS: list[str] = ["area"]

SYNTHESIS_ENGINE_DISCLAIMER = (
    "Predictions are ML estimates trained on CircuitNet 3.0 canonical unmutated "
    "designs using static RTL features only. They are NOT equivalent to actual "
    "logic synthesis or static timing signoff. Exact PDK, standard-cell library, "
    "clock constraints, and physical units are intentionally omitted from the "
    "CircuitNet 3.0 public release. Silicon area prediction is unavailable."
)

METADATA_FILE = "metadata.json"
PREP_FILE = "preprocessor.joblib"
OOD_FILE = "ood_detector.joblib"
