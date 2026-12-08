"""Unit tests for saddler_ab_ledger Kahn DAG verification and memo invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from saddle_fit_ab.gullet_ortho_matrix.contracts import OrthoMatrixVerdict
from saddle_fit_ab.pressure_rework_breaker.contracts import ReworkCircuitVerdict
from saddle_fit_ab.saddler_ab_ledger.contracts import PipelineCycleViolation
from saddle_fit_ab.saddler_ab_ledger.service import (
    SaddlerAbLedger,
    compose_memo_key,
    kahn_topological_sort,
)
from saddle_fit_ab.tack_catalog import TackSqliteRepo


class TestSaddlerAbLedger(unittest.TestCase):
    def test_kahn_sort_detects_stage_cycle(self) -> None:
        graph = {
            "saddle_exp_registry": ("saddler_ab_ledger",),
            "gullet_ortho_matrix": ("saddle_exp_registry",),
            "saddler_ab_ledger": ("gullet_ortho_matrix",),
        }
        with self.assertRaises(PipelineCycleViolation) as ctx:
            kahn_topological_sort(graph)
        self.assertIn("saddler_ab_ledger", str(ctx.exception))

    def test_kahn_sort_orders_acyclic_pipeline(self) -> None:
        order = kahn_topological_sort(SaddlerAbLedger.PIPELINE_GRAPH)
        self.assertLess(order.index("saddle_exp_registry"), order.index("gullet_ortho_matrix"))
        self.assertLess(order.index("gullet_ortho_matrix"), order.index("saddler_ab_ledger"))

    def test_cfg_sha256_rotation_invalidates_memo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "ledger.sqlite")
            ledger = SaddlerAbLedger(repo, build_tag="2.1.0")
            upstream = {"rider_horse_id": "RH-99", "layer": "gullet_tree_layer"}
            old_memo = ledger.save_memo(
                pipeline_stage="gullet_ortho_matrix",
                live_cfg_sha="sha_v1",
                upstream_payload=upstream,
                snapshot={"arm": "carbon_flex_tree"},
            )
            hit = ledger.probe_memo("gullet_ortho_matrix", "sha_v1", upstream)
            self.assertTrue(hit.hit)
            self.assertEqual(hit.diag_code, "MEMO_HIT")

            stale = ledger.probe_memo(
                "gullet_ortho_matrix",
                "sha_v2",
                upstream,
                prior_memo_key=old_memo,
            )
            self.assertFalse(stale.hit)
            self.assertTrue(stale.invalidated_stale)
            self.assertEqual(stale.diag_code, "MEMO_INVALIDATED")

    def test_journal_forces_fallback_when_circuit_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "ledger.sqlite")
            ledger = SaddlerAbLedger(repo)
            verdict = OrthoMatrixVerdict(
                rider_horse_id="RH-CB-1",
                cfg_sha256="sha_v1",
                top_rule_slug=None,
                fired_rules=(),
                arbitration_trace=(),
                final_layer_arms={"gullet_tree_layer": "carbon_flex_tree"},
                window_collisions=(),
                diag_code="OK",
            )
            circuit = ReworkCircuitVerdict(
                layer_slug="gullet_tree_layer",
                arm="carbon_flex_tree",
                version_seq=1,
                cfg_sha256="sha_v1",
                observed_count=10,
                breached_count=3,
                rework_ratio=0.3,
                mean_wither_kpa=22.0,
                wither_kpa_sigma=4.0,
                circuit_open=True,
                routed_saddler="master_wool_flock_baseline",
                diag_code="REWORK_CIRCUIT_OPEN",
            )
            entry = ledger.log_fitting_verdict(
                manifest_slug="m_winter",
                version_seq=1,
                verdict=verdict,
                circuit=circuit,
                ood_blocked=False,
                primary_layer="gullet_tree_layer",
            )
            self.assertTrue(entry.circuit_open)
            self.assertEqual(entry.primary_saddler_arm, "master_wool_flock_baseline")
            self.assertEqual(entry.diag_code, "REWORK_CIRCUIT_OPEN")
            self.assertEqual(len(repo.read_journal()), 1)

    def test_journal_blocks_ood_horse_to_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "ledger.sqlite")
            ledger = SaddlerAbLedger(repo)
            verdict = OrthoMatrixVerdict(
                rider_horse_id="RH-OOD-3",
                cfg_sha256="sha_v1",
                top_rule_slug=None,
                fired_rules=(),
                arbitration_trace=(),
                final_layer_arms={"gullet_tree_layer": "carbon_flex_tree"},
                window_collisions=(),
                diag_code="OK",
            )
            entry = ledger.log_fitting_verdict(
                manifest_slug="m_winter",
                version_seq=1,
                verdict=verdict,
                circuit=None,
                ood_blocked=True,
                primary_layer="gullet_tree_layer",
            )
            self.assertEqual(entry.diag_code, "EQUINE_OOD_BLOCKED")
            self.assertEqual(entry.primary_saddler_arm, "master_wool_flock_baseline")

    def test_memo_key_binds_build_tag_and_cfg_sha(self) -> None:
        m1, _ = compose_memo_key("gullet_ortho_matrix", "2.1.0", "sha1", {"x": 1})
        m2, _ = compose_memo_key("gullet_ortho_matrix", "2.2.0", "sha1", {"x": 1})
        m3, _ = compose_memo_key("gullet_ortho_matrix", "2.1.0", "sha2", {"x": 1})
        self.assertEqual(len({m1, m2, m3}), 3)


if __name__ == "__main__":
    unittest.main()
