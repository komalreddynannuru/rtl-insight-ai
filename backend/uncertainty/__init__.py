"""Public API for prediction uncertainty and OOD detection."""

from .detector import FeatureOODDetector, regression_interval_from_ensemble

__all__ = ["FeatureOODDetector", "regression_interval_from_ensemble"]
