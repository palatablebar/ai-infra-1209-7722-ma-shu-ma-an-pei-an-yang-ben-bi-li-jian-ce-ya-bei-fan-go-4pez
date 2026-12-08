"""Unit tests for equine_uplift_eval log-partition stability, calibration, and OOD block."""

from __future__ import annotations

import decimal
import math
import unittest

from saddle_fit_ab.equine_uplift_eval.contracts import (
    EquineBaselineStats,
    EquineScoringError,
)
from saddle_fit_ab.equine_uplift_eval.service import (
    compute_calibration_ece,
    evaluate_equine_uplift,
    log_partition,
    optimize_temperature,
    stable_calibrated_probs,
)
from saddle_fit_ab.saddler_req_router.contracts import DisciplineKind, FittingOrder


def _horse_order(rh_id: str, scores: tuple[float, ...], wither: float = 162.5, gullet: float = 112.0) -> FittingOrder:
    return FittingOrder(
        rider_horse_id=rh_id,
        club_code="EQ-1",
        discipline=DisciplineKind.DRESSAGE,
        wither_height_cm=wither,
        shoulder_angle_deg=46.0,
        gullet_width_mm=gullet,
        loin_length_mm=470.0,
        epoch_sec=1765100100,
        raw_affinities=scores,
    )


class TestEquineUpliftEval(unittest.TestCase):
    def test_log_partition_extreme_logits_parity(self) -> None:
        extreme = (500.0, 497.0, -500.0)
        lse = log_partition(extreme)
        probs = stable_calibrated_probs(extreme, temp_scale=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

        with decimal.localcontext() as ctx:
            ctx.prec = 80
            m = decimal.Decimal("500.0")
            terms = [(decimal.Decimal(str(v)) - m).exp() for v in extreme]
            ref_lse = float(m + sum(terms).ln())
            ref_p0 = float(terms[0] / sum(terms))
        self.assertLess(abs(lse - ref_lse), 1e-6)
        self.assertLess(abs(probs[0] - ref_p0), 1e-6)

    def test_extreme_negative_scores_no_underflow_collapse(self) -> None:
        probs = stable_calibrated_probs((-500.0, -498.5, -504.0), temp_scale=1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertGreater(probs[1], probs[0])

    def test_calibration_ece_and_equine_ood_block(self) -> None:
        rows = [(0.0, 4.2), (0.0, 4.2), (0.0, 4.2), (0.0, 4.2), (4.2, 0.0), (4.2, 0.0)]
        targets = [1, 1, 0, 0, 0, 1]
        raw_p = [max(stable_calibrated_probs(r, 1.0)) for r in rows]
        ece_before = compute_calibration_ece(raw_p, targets)
        opt_t = optimize_temperature(rows, targets)
        cal_p = [max(stable_calibrated_probs(r, opt_t)) for r in rows]
        ece_after = compute_calibration_ece(cal_p, targets)
        self.assertGreater(opt_t, 1.0)
        self.assertLess(ece_after, ece_before)

        outlier = _horse_order("RH-OOD", (450.0, -450.0), wither=98.0, gullet=62.0)
        res = evaluate_equine_uplift(outlier, baseline=EquineBaselineStats(), temp_scale=opt_t)
        self.assertTrue(res.ood_blocked)
        self.assertEqual(res.diag_code, "EQUINE_OOD_BLOCKED")

    def test_normal_horse_passes_ood_blocker(self) -> None:
        normal = _horse_order("RH-NORM", (0.8, 2.0, 0.4), wither=163.0, gullet=111.0)
        res = evaluate_equine_uplift(normal, baseline=EquineBaselineStats())
        self.assertFalse(res.ood_blocked)
        self.assertEqual(res.diag_code, "OK")
        self.assertLess(res.z_distance, 0.5)

    def test_invalid_scores_or_temperature_rejected(self) -> None:
        with self.assertRaises(EquineScoringError):
            log_partition(())
        with self.assertRaises(EquineScoringError):
            stable_calibrated_probs((1.0, 2.0), temp_scale=-1.0)
        with self.assertRaises(EquineScoringError):
            compute_calibration_ece([0.5, 0.5], [1])

    def test_higher_temperature_reduces_peak_confidence(self) -> None:
        p_t1 = stable_calibrated_probs((1.0, 3.5, 0.2), temp_scale=1.0)
        p_t3 = stable_calibrated_probs((1.0, 3.5, 0.2), temp_scale=3.0)
        self.assertLess(max(p_t3), max(p_t1))


if __name__ == "__main__":
    unittest.main()
