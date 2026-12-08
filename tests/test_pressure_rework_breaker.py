"""Unit tests for pressure_rework_breaker tripping and CAS revision enforcement."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from saddle_fit_ab.pressure_rework_breaker.contracts import (
    ReworkTelemetryRecord,
    StaleCircuitVersionError,
)
from saddle_fit_ab.pressure_rework_breaker.service import (
    PressureReworkBreaker,
    compute_rework_metrics,
)
from saddle_fit_ab.tack_catalog import OptimisticRevisionConflict, TackSqliteRepo


def _make_records(bad_n: int, ok_n: int, arm: str = "carbon_flex_tree") -> list[ReworkTelemetryRecord]:
    rows = [
        ReworkTelemetryRecord(f"RH-BAD-{i}", arm, peak_wither_kpa=28.0, reworked=True)
        for i in range(bad_n)
    ]
    rows.extend(
        ReworkTelemetryRecord(f"RH-OK-{i}", arm, peak_wither_kpa=15.0, reworked=False)
        for i in range(ok_n)
    )
    return rows


class TestPressureReworkBreaker(unittest.TestCase):
    def test_excessive_rework_opens_circuit_to_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "tack.sqlite")
            breaker = PressureReworkBreaker(repo, min_samples=10, rework_ceiling=0.08)
            verdict = breaker.inspect_and_trip(
                layer_slug="gullet_tree_layer",
                arm="carbon_flex_tree",
                records=_make_records(3, 7),
                cfg_sha256="sha_v1",
                prior_seq=0,
            )
            self.assertTrue(verdict.circuit_open)
            self.assertEqual(verdict.diag_code, "REWORK_CIRCUIT_OPEN")
            self.assertEqual(verdict.routed_saddler, "master_wool_flock_baseline")

    def test_safe_telemetry_keeps_circuit_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "tack.sqlite")
            breaker = PressureReworkBreaker(repo, min_samples=10, rework_ceiling=0.10)
            verdict = breaker.inspect_and_trip(
                layer_slug="gullet_tree_layer",
                arm="carbon_flex_tree",
                records=_make_records(0, 12),
                cfg_sha256="sha_v1",
            )
            self.assertFalse(verdict.circuit_open)
            self.assertEqual(verdict.diag_code, "OK")
            self.assertEqual(verdict.routed_saddler, "carbon_flex_tree")

    def test_stale_circuit_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "tack.sqlite")
            breaker = PressureReworkBreaker(repo, min_samples=10, rework_ceiling=0.08)
            v1 = breaker.inspect_and_trip(
                "gullet_tree_layer", "carbon_flex_tree", _make_records(3, 7), "sha_v1", prior_seq=0
            )
            self.assertEqual(v1.version_seq, 1)
            with self.assertRaises(StaleCircuitVersionError):
                breaker.inspect_and_trip(
                    "gullet_tree_layer", "carbon_flex_tree", _make_records(0, 10), "sha_v1", prior_seq=0
                )
            with self.assertRaises(OptimisticRevisionConflict):
                repo.save_circuit_cas("gullet_tree_layer", 1, False, "sha_v1", "arm", "OK", 0.0, 100)

    def test_cfg_sha_rotation_clears_cached_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "tack.sqlite")
            breaker = PressureReworkBreaker(repo, min_samples=10)
            breaker.inspect_and_trip("gullet_tree_layer", "carbon_flex_tree", _make_records(0, 10), "sha_v1")
            self.assertIsNotNone(breaker.cached_verdict("gullet_tree_layer", "carbon_flex_tree", "sha_v1"))
            self.assertIsNone(breaker.cached_verdict("gullet_tree_layer", "carbon_flex_tree", "sha_v2"))

    def test_low_sample_warmup_avoids_premature_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "tack.sqlite")
            breaker = PressureReworkBreaker(repo, min_samples=10)
            verdict = breaker.inspect_and_trip(
                "gullet_tree_layer", "carbon_flex_tree", _make_records(2, 2), "sha_v1"
            )
            self.assertFalse(verdict.circuit_open)
            self.assertEqual(verdict.diag_code, "CIRCUIT_WARMUP_LOW_N")

    def test_negative_or_nan_pressure_flagged_as_fault(self) -> None:
        recs = [
            ReworkTelemetryRecord("R1", "carbon_flex_tree", float("nan"), False),
            ReworkTelemetryRecord("R2", "carbon_flex_tree", 14.0, False),
        ]
        total, faults, ratio, _, _ = compute_rework_metrics(recs)
        self.assertEqual(total, 2)
        self.assertEqual(faults, 1)
        self.assertAlmostEqual(ratio, 0.5)


if __name__ == "__main__":
    unittest.main()
