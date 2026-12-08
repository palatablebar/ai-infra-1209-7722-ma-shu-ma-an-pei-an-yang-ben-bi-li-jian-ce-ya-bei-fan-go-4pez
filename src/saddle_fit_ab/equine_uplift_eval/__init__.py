"""Shifted log-partition scoring, temperature calibration, and equine OOD blocking."""

from .contracts import EquineBaselineStats, EquineUpliftScore
from .service import (
    compute_calibration_ece,
    evaluate_equine_uplift,
    log_partition,
    optimize_temperature,
    stable_calibrated_probs,
)

__all__ = [
    "EquineBaselineStats",
    "EquineUpliftScore",
    "compute_calibration_ece",
    "evaluate_equine_uplift",
    "log_partition",
    "optimize_temperature",
    "stable_calibrated_probs",
]
