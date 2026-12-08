"""Contracts for withers pressure and saddle rework rate circuit breaking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StaleCircuitVersionError(RuntimeError):
    """Raised when optimistic version_seq check fails during circuit update."""


@dataclass(frozen=True)
class ReworkTelemetryRecord:
    """Post-fitting horse back telemetry and rework indicator."""

    rider_horse_id: str
    arm: str
    peak_wither_kpa: float
    reworked: bool

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReworkTelemetryRecord:
        return cls(
            rider_horse_id=str(raw["rider_horse_id"]),
            arm=str(raw["arm"]),
            peak_wither_kpa=float(raw["peak_wither_kpa"]),
            reworked=bool(raw["reworked"]),
        )


@dataclass(frozen=True)
class ReworkCircuitVerdict:
    """State transition record for an equestrian layer circuit breaker."""

    layer_slug: str
    arm: str
    version_seq: int
    cfg_sha256: str
    observed_count: int
    breached_count: int
    rework_ratio: float
    mean_wither_kpa: float
    wither_kpa_sigma: float
    circuit_open: bool
    routed_saddler: str
    diag_code: str

    def serialize(self) -> dict[str, Any]:
        return {
            "layer_slug": self.layer_slug,
            "arm": self.arm,
            "version_seq": self.version_seq,
            "cfg_sha256": self.cfg_sha256,
            "observed_count": self.observed_count,
            "breached_count": self.breached_count,
            "rework_ratio": self.rework_ratio,
            "mean_wither_kpa": self.mean_wither_kpa,
            "wither_kpa_sigma": self.wither_kpa_sigma,
            "circuit_open": self.circuit_open,
            "routed_saddler": self.routed_saddler,
            "diag_code": self.diag_code,
        }
