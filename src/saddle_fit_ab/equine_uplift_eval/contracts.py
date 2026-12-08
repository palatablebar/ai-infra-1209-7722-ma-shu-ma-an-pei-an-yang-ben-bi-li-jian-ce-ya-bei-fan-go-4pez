"""Contracts for equine uplift probability calibration and outlier blocking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class EquineScoringError(ValueError):
    """Raised when affinity logits or calibration parameters are invalid."""


@dataclass(frozen=True)
class EquineBaselineStats:
    """Normal horse back conformation reference distribution."""

    wither_height_mean: float = 162.5
    wither_height_sd: float = 6.8
    shoulder_angle_mean: float = 46.0
    shoulder_angle_sd: float = 4.2
    gullet_width_mean: float = 112.0
    gullet_width_sd: float = 9.5
    loin_length_mean: float = 470.0
    loin_length_sd: float = 28.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EquineBaselineStats:
        return cls(
            wither_height_mean=float(raw.get("wither_height_mean", 162.5)),
            wither_height_sd=max(float(raw.get("wither_height_sd", 6.8)), 1e-6),
            shoulder_angle_mean=float(raw.get("shoulder_angle_mean", 46.0)),
            shoulder_angle_sd=max(float(raw.get("shoulder_angle_sd", 4.2)), 1e-6),
            gullet_width_mean=float(raw.get("gullet_width_mean", 112.0)),
            gullet_width_sd=max(float(raw.get("gullet_width_sd", 9.5)), 1e-6),
            loin_length_mean=float(raw.get("loin_length_mean", 470.0)),
            loin_length_sd=max(float(raw.get("loin_length_sd", 28.0)), 1e-6),
        )


@dataclass(frozen=True)
class EquineUpliftScore:
    """Stabilized uplift probabilities, calibration metadata, and OOD block outcome."""

    rider_horse_id: str
    log_partition_val: float
    uncalibrated_probs: tuple[float, ...]
    calibrated_probs: tuple[float, ...]
    temp_scale: float
    hybrid_energy: float
    z_distance: float
    ood_blocked: bool
    diag_code: str

    def serialize(self) -> dict[str, Any]:
        return {
            "rider_horse_id": self.rider_horse_id,
            "log_partition_val": self.log_partition_val,
            "uncalibrated_probs": list(self.uncalibrated_probs),
            "calibrated_probs": list(self.calibrated_probs),
            "temp_scale": self.temp_scale,
            "hybrid_energy": self.hybrid_energy,
            "z_distance": self.z_distance,
            "ood_blocked": self.ood_blocked,
            "diag_code": self.diag_code,
        }
