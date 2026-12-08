"""Equestrian experiment manifest catalog, sweep-line overlap guard, and cfg_sha256 rotation."""

from .contracts import ManifestRolloutOutcome, ManifestVersion, ManifestWindowCollision
from .service import SaddleManifestCatalog, derive_manifest_sha256, find_manifest_collisions_sweepline

__all__ = [
    "ManifestRolloutOutcome",
    "ManifestVersion",
    "ManifestWindowCollision",
    "SaddleManifestCatalog",
    "derive_manifest_sha256",
    "find_manifest_collisions_sweepline",
]
