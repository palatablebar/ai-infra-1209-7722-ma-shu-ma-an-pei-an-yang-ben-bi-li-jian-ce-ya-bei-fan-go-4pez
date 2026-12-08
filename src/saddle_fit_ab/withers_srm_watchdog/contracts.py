"""Contracts for G-test sample ratio watchdog and anchor-shifted pressure moments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class WatchdogValidationError(ValueError):
    """Raised when telemetry counts, target weights, or pressure values are invalid."""


@dataclass
class WatchdogAlert:
    """Result of G-test and chi-square traffic balance inspection."""

    sample_total: int
    g_statistic: float
    pearson_stat: float
    dof: int
    tail_probability: float
    significance_level: float
    drift_flagged: bool
    diag_code: str
    expected_map: dict[str, float]
    actual_map: dict[str, int]

    def serialize(self) -> dict[str, Any]:
        return {
            "sample_total": self.sample_total,
            "g_statistic": self.g_statistic,
            "pearson_stat": self.pearson_stat,
            "dof": self.dof,
            "tail_probability": self.tail_probability,
            "significance_level": self.significance_level,
            "drift_flagged": self.drift_flagged,
            "diag_code": self.diag_code,
            "expected_map": dict(self.expected_map),
            "actual_map": dict(self.actual_map),
        }


@dataclass
class PressureMomentReport:
    """Anchor-shifted mean, variance, and stabilized standardization report."""

    n_samples: int
    anchor_value: float
    sample_mean: float
    unbiased_variance: float
    protected_sigma: float
    standardized_series: tuple[float, ...]
    flat_variance_protected: bool
    moment_eps: float

    def serialize(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "anchor_value": self.anchor_value,
            "sample_mean": self.sample_mean,
            "unbiased_variance": self.unbiased_variance,
            "protected_sigma": self.protected_sigma,
            "standardized_series": list(self.standardized_series),
            "flat_variance_protected": self.flat_variance_protected,
            "moment_eps": self.moment_eps,
        }
