"""Sweep-line window collision detection and cfg_sha256 propagation catalog."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from saddle_fit_ab.tack_catalog import TackSqliteRepo

from .contracts import (
    InvalidManifestError,
    ManifestRolloutOutcome,
    ManifestVersion,
    ManifestWindowCollision,
)

PROPAGATION_TARGETS = (
    "gullet_ortho_matrix",
    "pressure_rework_breaker",
    "saddler_ab_ledger",
)


def derive_manifest_sha256(manifest: ManifestVersion, build_tag: str = "2.1.0") -> str:
    """Compute canonical SHA-256 hash over orthogonal layers, conflict rules, and fallbacks."""
    doc = {
        "build_tag": build_tag,
        "manifest_slug": manifest.manifest_slug,
        "version_seq": manifest.version_seq,
        "hmac_secret": manifest.hmac_secret,
        "ortho_layers": sorted(manifest.ortho_layers, key=lambda x: str(x.get("layer_slug", ""))),
        "conflict_rules": sorted(manifest.conflict_rules, key=lambda x: str(x.get("rule_slug", ""))),
        "circuit_fallbacks": sorted(manifest.circuit_fallbacks.items()),
    }
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def find_manifest_collisions_sweepline(
    intervals: list[tuple[str, int, int]],
) -> tuple[str, ...]:
    """Sweep-line detector for overlapping half-open [start, end) manifest intervals."""
    events: list[tuple[int, int, str]] = []
    for slug, start, end in intervals:
        if start >= end:
            continue
        # Process END (0) before START (1) at identical timestamps so [a, b) and [b, c) do NOT collide.
        events.append((end, 0, slug))
        events.append((start, 1, slug))
    events.sort(key=lambda item: (item[0], item[1], item[2]))

    active: set[str] = set()
    collisions: set[str] = set()
    for _, kind, slug in events:
        if kind == 0:
            active.discard(slug)
        else:
            for other in sorted(active):
                pair = "<->".join(sorted((other, slug)))
                collisions.add(pair)
            active.add(slug)
    return tuple(sorted(collisions))


class SaddleManifestCatalog:
    """Manages versioned equestrian experiment manifests and downstream hash invalidation."""

    def __init__(self, repo: TackSqliteRepo, build_tag: str = "2.1.0") -> None:
        self.repo = repo
        self.build_tag = build_tag

    def rollout_manifest(
        self,
        raw_or_obj: ManifestVersion | dict[str, Any],
        prior_seq: int | None = None,
        permit_overlap: bool = False,
        epoch_sec: int | None = None,
    ) -> ManifestRolloutOutcome:
        manifest = (
            raw_or_obj
            if isinstance(raw_or_obj, ManifestVersion)
            else ManifestVersion.from_payload(raw_or_obj)
        )
        manifest.assert_valid()
        now_sec = int(epoch_sec if epoch_sec is not None else time.time())

        live_rows = self.repo.fetch_manifests(live_only=True)
        intervals: list[tuple[str, int, int]] = [
            (manifest.manifest_slug, manifest.valid_from_sec, manifest.valid_until_sec)
        ]
        for row in live_rows:
            if row["manifest_slug"] != manifest.manifest_slug:
                intervals.append(
                    (str(row["manifest_slug"]), int(row["valid_from_sec"]), int(row["valid_until_sec"]))
                )
        collisions = find_manifest_collisions_sweepline(intervals)
        relevant = tuple(c for c in collisions if manifest.manifest_slug in c.split("<->"))
        if relevant and not permit_overlap:
            raise ManifestWindowCollision(
                f"Manifest {manifest.manifest_slug} collides on half-open intervals: {', '.join(relevant)}"
            )

        all_rows = {r["manifest_slug"]: r for r in self.repo.fetch_manifests(live_only=False)}
        prev = all_rows.get(manifest.manifest_slug)
        prior_sha = prev["cfg_sha256"] if prev else None
        cfg_sha = derive_manifest_sha256(manifest, self.build_tag)

        self.repo.save_manifest_cas(
            manifest_slug=manifest.manifest_slug,
            version_seq=manifest.version_seq,
            valid_from_sec=manifest.valid_from_sec,
            valid_until_sec=manifest.valid_until_sec,
            cfg_sha256=cfg_sha,
            spec_dict=manifest.to_dict(),
            modified_epoch=now_sec,
            prior_seq=prior_seq,
            is_live=True,
        )
        return ManifestRolloutOutcome(
            manifest_slug=manifest.manifest_slug,
            version_seq=manifest.version_seq,
            cfg_sha256=cfg_sha,
            prior_sha256=prior_sha,
            stale_targets=PROPAGATION_TARGETS,
            colliding_windows=relevant,
            diag_code="MANIFEST_WINDOW_COLLISION" if relevant else "OK",
            catalog_degraded=self.repo.fallback_active,
        )

    def bind_circuit_fallback(
        self,
        manifest_slug: str,
        layer_slug: str,
        fallback_saddler: str,
        prior_seq: int | None = None,
        epoch_sec: int | None = None,
    ) -> ManifestRolloutOutcome:
        rows = {r["manifest_slug"]: r for r in self.repo.fetch_manifests(live_only=False)}
        cur = rows.get(manifest_slug)
        if cur is None:
            raise InvalidManifestError(f"Unknown manifest_slug: {manifest_slug}")
        current_manifest = ManifestVersion.from_payload(cur["spec_dict"])
        fallbacks = dict(current_manifest.circuit_fallbacks)
        fallbacks[layer_slug] = fallback_saddler
        bumped = ManifestVersion(
            manifest_slug=current_manifest.manifest_slug,
            version_seq=current_manifest.version_seq + 1,
            valid_from_sec=current_manifest.valid_from_sec,
            valid_until_sec=current_manifest.valid_until_sec,
            hmac_secret=current_manifest.hmac_secret,
            ortho_layers=current_manifest.ortho_layers,
            conflict_rules=current_manifest.conflict_rules,
            circuit_fallbacks=fallbacks,
        )
        return self.rollout_manifest(
            bumped,
            prior_seq=prior_seq if prior_seq is not None else current_manifest.version_seq,
            permit_overlap=True,
            epoch_sec=epoch_sec,
        )

    def resolve_live_manifest(self, epoch_sec: int) -> tuple[ManifestVersion, str] | None:
        hits = [
            r for r in self.repo.fetch_manifests(live_only=True)
            if int(r["valid_from_sec"]) <= epoch_sec < int(r["valid_until_sec"])
        ]
        if not hits:
            return None
        hits.sort(key=lambda r: (-int(r["version_seq"]), -int(r["modified_epoch"]), r["manifest_slug"]))
        chosen = hits[0]
        return ManifestVersion.from_payload(chosen["spec_dict"]), str(chosen["cfg_sha256"])
