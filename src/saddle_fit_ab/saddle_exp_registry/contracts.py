"""Contracts for saddle experiment manifest versions and rollout receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ManifestWindowCollision(ValueError):
    """Raised when candidate manifest effective window collides with live manifests."""


class InvalidManifestError(ValueError):
    """Raised when manifest fields violate schema constraints."""


@dataclass(kw_only=True)
class ManifestVersion:
    """Versioned orthogonal saddle experiment specification."""

    manifest_slug: str
    version_seq: int
    valid_from_sec: int
    valid_until_sec: int
    hmac_secret: str
    ortho_layers: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    conflict_rules: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    circuit_fallbacks: dict[str, str] = field(default_factory=dict)

    def assert_valid(self) -> None:
        if not self.manifest_slug.strip():
            raise InvalidManifestError("manifest_slug required")
        if self.version_seq < 1:
            raise InvalidManifestError("version_seq must be >= 1")
        if self.valid_from_sec >= self.valid_until_sec:
            raise InvalidManifestError("Half-open interval [valid_from_sec, valid_until_sec) invalid")
        if not self.hmac_secret.strip():
            raise InvalidManifestError("hmac_secret required")

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_slug": self.manifest_slug,
            "version_seq": self.version_seq,
            "valid_from_sec": self.valid_from_sec,
            "valid_until_sec": self.valid_until_sec,
            "hmac_secret": self.hmac_secret,
            "ortho_layers": [dict(layer) for layer in self.ortho_layers],
            "conflict_rules": [dict(rule) for rule in self.conflict_rules],
            "circuit_fallbacks": dict(self.circuit_fallbacks),
        }

    @classmethod
    def from_payload(cls, raw: dict[str, Any]) -> ManifestVersion:
        obj = cls(
            manifest_slug=str(raw["manifest_slug"]),
            version_seq=int(raw["version_seq"]),
            valid_from_sec=int(raw["valid_from_sec"]),
            valid_until_sec=int(raw["valid_until_sec"]),
            hmac_secret=str(raw["hmac_secret"]),
            ortho_layers=tuple(dict(x) for x in raw.get("ortho_layers", ())),
            conflict_rules=tuple(dict(x) for x in raw.get("conflict_rules", ())),
            circuit_fallbacks={str(k): str(v) for k, v in dict(raw.get("circuit_fallbacks", {})).items()},
        )
        obj.assert_valid()
        return obj


@dataclass(frozen=True)
class ManifestRolloutOutcome:
    """Result emitted when publishing or updating a saddle experiment manifest."""

    manifest_slug: str
    version_seq: int
    cfg_sha256: str
    prior_sha256: str | None
    stale_targets: tuple[str, ...]
    colliding_windows: tuple[str, ...]
    diag_code: str
    catalog_degraded: bool

    def serialize(self) -> dict[str, Any]:
        return {
            "manifest_slug": self.manifest_slug,
            "version_seq": self.version_seq,
            "cfg_sha256": self.cfg_sha256,
            "prior_sha256": self.prior_sha256,
            "stale_targets": list(self.stale_targets),
            "colliding_windows": list(self.colliding_windows),
            "diag_code": self.diag_code,
            "catalog_degraded": self.catalog_degraded,
        }
