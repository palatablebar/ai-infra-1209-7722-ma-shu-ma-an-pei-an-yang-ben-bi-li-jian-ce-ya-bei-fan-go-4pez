"""Contracts for gullet orthogonal rule arbitration and schedule sweeps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class StaleOrthoMatrixSnapshot(RuntimeError):
    """Raised when cached orthogonal rule table differs from live manifest cfg_sha256."""


@dataclass(kw_only=True)
class ConflictRuleSpec:
    """Explicit precedence rule governing saddle tree or flocking exclusions."""

    rule_slug: str
    precedence_rank: int
    layer_slug: str
    suppressed_arms: tuple[str, ...] = field(default_factory=tuple)
    disciplines: tuple[str, ...] = field(default_factory=tuple)
    min_wither_cm: float | None = None
    max_gullet_mm: float | None = None
    valid_from_sec: int | None = None
    valid_until_sec: int | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ConflictRuleSpec:
        return cls(
            rule_slug=str(raw["rule_slug"]),
            precedence_rank=int(raw.get("precedence_rank", 50)),
            layer_slug=str(raw["layer_slug"]),
            suppressed_arms=tuple(str(x) for x in raw.get("suppressed_arms", ())),
            disciplines=tuple(str(x).upper() for x in raw.get("disciplines", ())),
            min_wither_cm=(float(raw["min_wither_cm"]) if raw.get("min_wither_cm") is not None else None),
            max_gullet_mm=(float(raw["max_gullet_mm"]) if raw.get("max_gullet_mm") is not None else None),
            valid_from_sec=(int(raw["valid_from_sec"]) if raw.get("valid_from_sec") is not None else None),
            valid_until_sec=(int(raw["valid_until_sec"]) if raw.get("valid_until_sec") is not None else None),
        )


@dataclass(frozen=True)
class OrthoMatrixVerdict:
    """Arbitrated orthogonal assignments and conflict trace for one fitting order."""

    rider_horse_id: str
    cfg_sha256: str
    top_rule_slug: str | None
    fired_rules: tuple[str, ...]
    arbitration_trace: tuple[str, ...]
    final_layer_arms: dict[str, str]
    window_collisions: tuple[str, ...]
    diag_code: str

    def serialize(self) -> dict[str, Any]:
        return {
            "rider_horse_id": self.rider_horse_id,
            "cfg_sha256": self.cfg_sha256,
            "top_rule_slug": self.top_rule_slug,
            "fired_rules": list(self.fired_rules),
            "arbitration_trace": list(self.arbitration_trace),
            "final_layer_arms": dict(self.final_layer_arms),
            "window_collisions": list(self.window_collisions),
            "diag_code": self.diag_code,
        }
