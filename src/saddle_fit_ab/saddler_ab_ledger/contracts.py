"""Contracts for saddler experiment decision journal and memoized stage cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class PipelineCycleViolation(ValueError):
    """Raised when Kahn topological sort encounters a cyclic stage dependency."""


@dataclass(frozen=True)
class FittingJournalEntry:
    """Persistent journal entry summarizing one rider-horse orthogonal experiment verdict."""

    journal_uid: str
    rider_horse_id: str
    manifest_slug: str
    version_seq: int
    cfg_sha256: str
    primary_saddler_arm: str
    layer_arms: dict[str, str]
    top_rule_slug: str | None
    circuit_open: bool
    ood_blocked: bool
    diag_code: str
    memo_key: str
    logged_epoch: int

    def serialize(self) -> dict[str, Any]:
        return {
            "journal_uid": self.journal_uid,
            "rider_horse_id": self.rider_horse_id,
            "manifest_slug": self.manifest_slug,
            "version_seq": self.version_seq,
            "cfg_sha256": self.cfg_sha256,
            "primary_saddler_arm": self.primary_saddler_arm,
            "layer_arms": dict(self.layer_arms),
            "top_rule_slug": self.top_rule_slug,
            "circuit_open": self.circuit_open,
            "ood_blocked": self.ood_blocked,
            "diag_code": self.diag_code,
            "memo_key": self.memo_key,
            "logged_epoch": self.logged_epoch,
        }


@dataclass(frozen=True)
class MemoProbeResult:
    """Result of probing memoized stage cache against current cfg_sha256."""

    hit: bool
    invalidated_stale: bool
    memo_key: str
    live_cfg_sha: str
    cached_cfg_sha: str | None
    diag_code: str
    snapshot: dict[str, Any] | None

    def serialize(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "invalidated_stale": self.invalidated_stale,
            "memo_key": self.memo_key,
            "live_cfg_sha": self.live_cfg_sha,
            "cached_cfg_sha": self.cached_cfg_sha,
            "diag_code": self.diag_code,
            "snapshot": self.snapshot,
        }
