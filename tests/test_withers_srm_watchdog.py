"""Unit tests for withers_srm_watchdog G-test and anchor-shifted moments."""

from __future__ import annotations

import math
import statistics
import unittest

from saddle_fit_ab.withers_srm_watchdog.contracts import WatchdogValidationError
from saddle_fit_ab.withers_srm_watchdog.service import (
    RunningMomentTracker,
    evaluate_withers_srm,
    summarize_pressure_moments,
)


class TestWithersSrmWatchdog(unittest.TestCase):
    def test_balanced_split_clears_watchdog(self) -> None:
        alert = evaluate_withers_srm(
            actual_counts={"baseline": 495, "carbon_flex_tree": 505},
            target_weights={"baseline": 0.5, "carbon_flex_tree": 0.5},
        )
        self.assertFalse(alert.drift_flagged)
        self.assertEqual(alert.diag_code, "OK")
        self.assertGreater(alert.tail_probability, 0.5)

    def test_imbalanced_split_triggers_ortho_srm_drift(self) -> None:
        alert = evaluate_withers_srm(
            actual_counts={"baseline": 680, "carbon_flex_tree": 320},
            target_weights={"baseline": 0.5, "carbon_flex_tree": 0.5},
        )
        self.assertTrue(alert.drift_flagged)
        self.assertEqual(alert.diag_code, "ORTHO_SRM_DRIFT")
        self.assertLess(alert.tail_probability, 1e-10)

    def test_anchor_shifted_variance_and_zero_std(self) -> None:
        # Huge constant offset 1e9 causes naive E[x^2] - E[x]^2 to cancel catastrophically
        offset = 1e9
        stream = [offset + 0.012, offset + 0.015, offset + 0.011, offset + 0.016, offset + 0.014]
        report = summarize_pressure_moments(stream, moment_eps=1e-9)
        exact_var = statistics.variance(stream)
        self.assertTrue(math.isfinite(report.unbiased_variance))
        self.assertAlmostEqual(report.unbiased_variance, exact_var, places=9)
        self.assertTrue(all(math.isfinite(z) for z in report.standardized_series))

        # Constant pressure stream must use eps-protected sigma instead of 0/0
        flat = summarize_pressure_moments([18.5, 18.5, 18.5, 18.5], moment_eps=1e-9)
        self.assertTrue(flat.flat_variance_protected)
        self.assertEqual(flat.unbiased_variance, 0.0)
        self.assertAlmostEqual(flat.protected_sigma, math.sqrt(1e-9), places=12)
        self.assertEqual(flat.standardized_series, (0.0, 0.0, 0.0, 0.0))

    def test_zero_samples_watchdog_returns_no_samples_code(self) -> None:
        alert = evaluate_withers_srm(
            actual_counts={"baseline": 0, "carbon_flex_tree": 0},
            target_weights={"baseline": 0.5, "carbon_flex_tree": 0.5},
        )
        self.assertEqual(alert.diag_code, "WATCHDOG_NO_SAMPLES")
        self.assertFalse(alert.drift_flagged)

    def test_moment_tracker_matches_batch_summary(self) -> None:
        vals = [14.2, 16.5, 19.1, 15.0, 21.3]
        tracker = RunningMomentTracker(moment_eps=1e-9)
        for v in vals:
            tracker.push(v)
        rep = summarize_pressure_moments(vals, moment_eps=1e-9)
        self.assertAlmostEqual(tracker.mean(), rep.sample_mean, places=12)
        self.assertAlmostEqual(tracker.variance(), rep.unbiased_variance, places=12)

    def test_invalid_weights_or_non_finite_pressure_raise(self) -> None:
        with self.assertRaises(WatchdogValidationError):
            evaluate_withers_srm({"a": 5, "b": 5}, {"a": 0.6, "b": 0.6})
        with self.assertRaises(WatchdogValidationError):
            summarize_pressure_moments([15.0, float("inf")])
        with self.assertRaises(WatchdogValidationError):
            summarize_pressure_moments([])


if __name__ == "__main__":
    unittest.main()
