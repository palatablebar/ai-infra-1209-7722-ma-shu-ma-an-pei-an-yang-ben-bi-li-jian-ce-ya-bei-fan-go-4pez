"""Contracts for equestrian saddler fitting requests and orthogonal layer specs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MalformedFittingOrder(ValueError):
    """Raised when rider-horse measurement payload violates domain contracts."""


class DisciplineKind(str, Enum):
    DRESSAGE = "DRESSAGE"
    SHOW_JUMPING = "SHOW_JUMPING"
    EVENTING = "EVENTING"
    ENDURANCE = "ENDURANCE"


@dataclass(kw_only=True)
class FittingOrder:
    """Normalized equestrian fitting order passed through orthogonal experiment layers."""

    rider_horse_id: str
    club_code: str
    discipline: DisciplineKind
    wither_height_cm: float
    shoulder_angle_deg: float
    gullet_width_mm: float
    loin_length_mm: float
    epoch_sec: int
    raw_affinities: tuple[float, ...] = field(default_factory=tuple)

    def as_payload(self) -> dict[str, Any]:
        return {
            "rider_horse_id": self.rider_horse_id,
            "club_code": self.club_code,
            "discipline": self.discipline.value,
            "wither_height_cm": self.wither_height_cm,
            "shoulder_angle_deg": self.shoulder_angle_deg,
            "gullet_width_mm": self.gullet_width_mm,
            "loin_length_mm": self.loin_length_mm,
            "epoch_sec": self.epoch_sec,
            "raw_affinities": list(self.raw_affinities),
        }


@dataclass(kw_only=True)
class OrthoLayerConfig:
    """Independent orthogonal experiment layer with normalized split weights."""

    layer_slug: str
    layer_order: int
    split_weights: dict[str, float]
    ortho_domain: str = "general_tack"

    def check_weights(self) -> None:
        if not self.layer_slug.strip():
            raise MalformedFittingOrder("layer_slug cannot be empty")
        if not self.split_weights:
            raise MalformedFittingOrder(f"Layer {self.layer_slug} missing split_weights")
        if any(float(w) < 0.0 for w in self.split_weights.values()):
            raise MalformedFittingOrder(f"Negative weight in layer {self.layer_slug}")
        total = sum(float(w) for w in self.split_weights.values())
        if abs(total - 1.0) > 1e-6:
            raise MalformedFittingOrder(
                f"Layer {self.layer_slug} split_weights sum={total:.6f}, expected 1.0"
            )


@dataclass(frozen=True)
class OrthoAssignment:
    """Single orthogonal layer bucket assignment result."""

    rider_horse_id: str
    layer_slug: str
    ortho_domain: str
    bucket_idx: int
    modulus: int
    selected_arm: str
    hmac_tag: str
    conformation_tier: str

    def as_payload(self) -> dict[str, Any]:
        return {
            "rider_horse_id": self.rider_horse_id,
            "layer_slug": self.layer_slug,
            "ortho_domain": self.ortho_domain,
            "bucket_idx": self.bucket_idx,
            "modulus": self.modulus,
            "selected_arm": self.selected_arm,
            "hmac_tag": self.hmac_tag,
            "conformation_tier": self.conformation_tier,
        }
