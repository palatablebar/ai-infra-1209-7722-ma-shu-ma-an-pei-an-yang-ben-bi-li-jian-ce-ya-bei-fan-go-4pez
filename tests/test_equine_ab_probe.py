"""Unit tests for equine_ab_probe imbalanced and zero-positive cohort benchmarks."""

from __future__ import annotations

import unittest

from saddle_fit_ab.equine_ab_probe.contracts import ProbeInputMismatch
from saddle_fit_ab.equine_ab_probe.service import (
    build_reliability_histogram,
    run_equine_cohort_probe,
    trapezoidal_pr_auc,
)


class TestEquineAbProbe(unittest.TestCase):
    def test_zero_positive_cohort_returns_explicit_code(self) -> None:
        summary = run_equine_cohort_probe(
            targets=[0, 0, 0, 0],
            uncalibrated_probs=[0.95, 0.85, 0.70, 0.15],
            calibrated_probs=[0.45, 0.35, 0.25, 0.10],
            ood_flags=[True, False, False, False],
        )
        self.assertEqual(summary.cohort_status, "COHORT_ZERO_POSITIVES")
        self.assertEqual(summary.pos_cases, 0)
        self.assertEqual(summary.pr_auc, 0.0)
        self.assertEqual(summary.mcc, 0.0)
        self.assertEqual(summary.ood_blocked_total, 1)

    def test_zero_predicted_positives_status_and_safe_precision(self) -> None:
        summary = run_equine_cohort_probe(
            targets=[1, 0, 0, 0, 0],
            uncalibrated_probs=[0.4, 0.2, 0.1, 0.1, 0.05],
            calibrated_probs=[0.38, 0.18, 0.1, 0.08, 0.04],
            cutoff=0.5,
        )
        self.assertEqual(summary.cohort_status, "COHORT_ZERO_PRED_POS")
        self.assertEqual(summary.precision, 0.0)
        self.assertEqual(summary.pred_pos_cases, 0)
        self.assertGreater(summary.pr_auc, 0.8)

    def test_empty_cohort_returns_zeroed_summary(self) -> None:
        summary = run_equine_cohort_probe([], [], [])
        self.assertEqual(summary.cohort_status, "COHORT_EMPTY")
        self.assertEqual(summary.total_cases, 0)

    def test_calibrated_cohort_improves_ece_and_mcc(self) -> None:
        summary = run_equine_cohort_probe(
            targets=[1, 1, 0, 0],
            uncalibrated_probs=[0.98, 0.98, 0.98, 0.98],
            calibrated_probs=[0.94, 0.91, 0.09, 0.06],
        )
        self.assertEqual(summary.cohort_status, "COHORT_VALID")
        self.assertGreater(summary.ece_gain, 0.3)
        self.assertAlmostEqual(summary.mcc, 1.0, places=6)
        self.assertAlmostEqual(summary.pr_auc, 1.0, places=6)

    def test_trapezoidal_pr_auc_zero_when_all_negative(self) -> None:
        self.assertEqual(trapezoidal_pr_auc([0.9, 0.4, 0.1], [0, 0, 0]), 0.0)

    def test_reliability_histogram_and_mismatch_errors(self) -> None:
        hist = build_reliability_histogram([1, 0, 1, 0], [0.9, 0.1, 0.85, 0.2], num_bins=5)
        self.assertEqual(len(hist), 5)
        with self.assertRaises(ProbeInputMismatch):
            run_equine_cohort_probe([1, 0], [0.5], [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
