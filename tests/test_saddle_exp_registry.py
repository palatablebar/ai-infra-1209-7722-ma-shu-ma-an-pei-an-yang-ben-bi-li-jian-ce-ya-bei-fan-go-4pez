"""Unit tests for saddle_exp_registry sweep-line overlap and cfg_sha256 propagation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from saddle_fit_ab.saddle_exp_registry.contracts import (
    ManifestVersion,
    ManifestWindowCollision,
)
from saddle_fit_ab.saddle_exp_registry.service import (
    SaddleManifestCatalog,
    derive_manifest_sha256,
)
from saddle_fit_ab.tack_catalog import OptimisticRevisionConflict, TackSqliteRepo


def _manifest(slug: str, seq: int, start: int, end: int, secret: str = "sec1") -> ManifestVersion:
    return ManifestVersion(
        manifest_slug=slug,
        version_seq=seq,
        valid_from_sec=start,
        valid_until_sec=end,
        hmac_secret=secret,
        ortho_layers=({"layer_slug": "gullet_tree_layer", "layer_order": 1, "split_weights": {"baseline": 0.5, "carbon_flex_tree": 0.5}},),
        conflict_rules=({"rule_slug": "R_TOP", "precedence_rank": 90, "layer_slug": "gullet_tree_layer"},),
    )


class TestSaddleExpRegistry(unittest.TestCase):
    def test_rollout_manifest_publishes_hash_and_stale_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "cat.sqlite")
            catalog = SaddleManifestCatalog(repo, build_tag="2.1.0")
            out = catalog.rollout_manifest(_manifest("m_alpha", 1, 1000, 2000), prior_seq=0)
            self.assertEqual(out.diag_code, "OK")
            self.assertEqual(
                set(out.stale_targets),
                {"gullet_ortho_matrix", "pressure_rework_breaker", "saddler_ab_ledger"},
            )
            self.assertEqual(len(out.cfg_sha256), 64)

    def test_sweepline_detects_manifest_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "cat.sqlite")
            catalog = SaddleManifestCatalog(repo)
            catalog.rollout_manifest(_manifest("m_alpha", 1, 1000, 2000), prior_seq=0)

            # Adjacent [2000, 3000) passes cleanly
            adj = catalog.rollout_manifest(_manifest("m_beta", 1, 2000, 3000), prior_seq=0)
            self.assertEqual(adj.colliding_windows, ())

            # Overlapping [1500, 2500) raises ManifestWindowCollision
            with self.assertRaises(ManifestWindowCollision):
                catalog.rollout_manifest(_manifest("m_gamma", 1, 1500, 2500), prior_seq=0)

            flagged = catalog.rollout_manifest(
                _manifest("m_gamma", 1, 1500, 2500), prior_seq=0, permit_overlap=True
            )
            self.assertEqual(flagged.diag_code, "MANIFEST_WINDOW_COLLISION")
            self.assertGreaterEqual(len(flagged.colliding_windows), 1)

    def test_stale_manifest_version_seq_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "cat.sqlite")
            catalog = SaddleManifestCatalog(repo)
            catalog.rollout_manifest(_manifest("m_alpha", 1, 1000, 2000), prior_seq=0)
            catalog.rollout_manifest(_manifest("m_alpha", 2, 1000, 2000, secret="sec2"), prior_seq=1)
            with self.assertRaises(OptimisticRevisionConflict):
                catalog.rollout_manifest(_manifest("m_alpha", 2, 1000, 2000, secret="stale"), prior_seq=1)

    def test_bind_circuit_fallback_rotates_cfg_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "cat.sqlite")
            catalog = SaddleManifestCatalog(repo)
            r1 = catalog.rollout_manifest(_manifest("m_alpha", 1, 1000, 2000), prior_seq=0)
            r2 = catalog.bind_circuit_fallback("m_alpha", "gullet_tree_layer", "master_wool_flock_baseline")
            self.assertEqual(r2.version_seq, 2)
            self.assertNotEqual(r2.cfg_sha256, r1.cfg_sha256)
            self.assertEqual(r2.prior_sha256, r1.cfg_sha256)

    def test_resolve_live_manifest_half_open_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "cat.sqlite")
            catalog = SaddleManifestCatalog(repo)
            catalog.rollout_manifest(_manifest("m_alpha", 1, 1000, 2000), prior_seq=0)
            self.assertIsNotNone(catalog.resolve_live_manifest(1000))
            self.assertIsNone(catalog.resolve_live_manifest(2000))

    def test_manifest_sha256_canonical_invariance(self) -> None:
        m1 = ManifestVersion(
            manifest_slug="m_canon",
            version_seq=1,
            valid_from_sec=10,
            valid_until_sec=20,
            hmac_secret="k",
            ortho_layers=({"layer_slug": "layer_b"}, {"layer_slug": "layer_a"}),
        )
        m2 = ManifestVersion(
            manifest_slug="m_canon",
            version_seq=1,
            valid_from_sec=10,
            valid_until_sec=20,
            hmac_secret="k",
            ortho_layers=({"layer_slug": "layer_a"}, {"layer_slug": "layer_b"}),
        )
        self.assertEqual(derive_manifest_sha256(m1), derive_manifest_sha256(m2))


if __name__ == "__main__":
    unittest.main()
