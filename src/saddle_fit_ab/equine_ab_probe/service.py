"""Trapezoidal PR-AUC, MCC, macro/micro F1, and zero-positive cohort handling."""

from __future__ import annotations

import math
from typing import Sequence

from saddle_fit_ab.equine_uplift_eval.service import compute_calibration_ece

from .contracts import EquineProbeSummary, ProbeInputMismatch


def _ratio_or_zero(numerator: float, denominator: float) -> float:
    return (numerator / denominator) if denominator > 0.0 else 0.0


def trapezoidal_pr_auc(probs: Sequence[float], targets: Sequence[int]) -> float:
    """Compute trapezoidal Precision-Recall AUC safely when positives == 0."""
    pos_total = sum(1 for t in targets if int(t) == 1)
    if pos_total == 0 or not probs:
        return 0.0
    ranked = sorted(zip(probs, targets), key=lambda pair: -float(pair[0]))
    tp = 0
    fp = 0
    points: list[tuple[float, float]] = [(0.0, 1.0)]
    for _, y in ranked:
        if int(y) == 1:
            tp += 1
        else:
            fp += 1
        rec = tp / pos_total
        prec = tp / (tp + fp)
        points.append((rec, prec))
    area = 0.0
    for idx in range(1, len(points)):
        r0, p0 = points[idx - 1]
        r1, p1 = points[idx]
        area += (r1 - r0) * 0.5 * (p0 + p1)
    return area


def _binary_f1(y_true: Sequence[int], y_pred: Sequence[int], positive_label: int) -> float:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp == positive_label)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != positive_label and yp == positive_label)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == positive_label and yp != positive_label)
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _matthews_corrcoef(tp: int, tn: int, fp: int, fn: int) -> float:
    denom_sq = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom_sq <= 0.0:
        return 0.0
    return (tp * tn - fp * fn) / math.sqrt(denom_sq)


def run_equine_cohort_probe(
    targets: Sequence[int],
    uncalibrated_probs: Sequence[float],
    calibrated_probs: Sequence[float],
    ood_flags: Sequence[bool] | None = None,
    cutoff: float = 0.5,
) -> EquineProbeSummary:
    """Benchmark skewed or zero-positive equestrian cohorts with zero division guards."""
    n = len(targets)
    if len(uncalibrated_probs) != n or len(calibrated_probs) != n:
        raise ProbeInputMismatch("targets and probability vectors must share identical length")
    if ood_flags is not None and len(ood_flags) != n:
        raise ProbeInputMismatch("ood_flags must match targets length")

    if n == 0:
        return EquineProbeSummary(
            total_cases=0,
            pos_cases=0,
            neg_cases=0,
            pred_pos_cases=0,
            cohort_status="COHORT_EMPTY",
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            macro_f1=0.0,
            micro_f1=0.0,
            mcc=0.0,
            pr_auc=0.0,
            uncalibrated_ece=0.0,
            calibrated_ece=0.0,
            ece_gain=0.0,
            ood_blocked_total=0,
        )

    y_true = [1 if int(v) == 1 else 0 for v in targets]
    y_pred = [1 if float(p) >= cutoff else 0 for p in calibrated_probs]

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    pos_n = sum(y_true)
    neg_n = n - pos_n
    pred_pos_n = sum(y_pred)

    acc = (tp + tn) / n
    prec = _ratio_or_zero(tp, tp + fp)
    rec = _ratio_or_zero(tp, tp + fn)
    macro_f1 = 0.5 * (_binary_f1(y_true, y_pred, 1) + _binary_f1(y_true, y_pred, 0))
    mcc = _matthews_corrcoef(tp, tn, fp, fn)
    pr_auc = trapezoidal_pr_auc(calibrated_probs, y_true)
    raw_ece = compute_calibration_ece(uncalibrated_probs, y_true)
    cal_ece = compute_calibration_ece(calibrated_probs, y_true)
    ood_total = sum(1 for f in (ood_flags or ()) if f)

    if pos_n == 0:
        status = "COHORT_ZERO_POSITIVES"
    elif pred_pos_n == 0:
        status = "COHORT_ZERO_PRED_POS"
    else:
        status = "COHORT_VALID"

    return EquineProbeSummary(
        total_cases=n,
        pos_cases=pos_n,
        neg_cases=neg_n,
        pred_pos_cases=pred_pos_n,
        cohort_status=status,
        accuracy=round(acc, 6),
        precision=round(prec, 6),
        recall=round(rec, 6),
        macro_f1=round(macro_f1, 6),
        micro_f1=round(acc, 6),
        mcc=round(mcc, 6),
        pr_auc=round(pr_auc, 6),
        uncalibrated_ece=round(raw_ece, 6),
        calibrated_ece=round(cal_ece, 6),
        ece_gain=round(raw_ece - cal_ece, 6),
        ood_blocked_total=ood_total,
    )


def build_reliability_histogram(
    targets: Sequence[int],
    probs: Sequence[float],
    num_bins: int = 5,
) -> list[dict[str, float | int]]:
    """Build per-bin calibration reliability table safe against empty bins."""
    if len(targets) != len(probs):
        raise ProbeInputMismatch("targets and probs length mismatch")
    if num_bins <= 0:
        raise ProbeInputMismatch("num_bins must be > 0")
    histogram: list[dict[str, float | int]] = []
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        subset = [
            (int(t), float(p))
            for t, p in zip(targets, probs)
            if (lo <= float(p) < hi) or (b == num_bins - 1 and float(p) == 1.0)
        ]
        cnt = len(subset)
        mean_p = _ratio_or_zero(sum(p for _, p in subset), cnt)
        pos_rate = _ratio_or_zero(sum(1.0 for t, _ in subset if t == 1), cnt)
        histogram.append(
            {
                "bucket": b,
                "range_low": round(lo, 4),
                "range_high": round(hi, 4),
                "samples": cnt,
                "mean_prob": round(mean_p, 6),
                "observed_rate": round(pos_rate, 6),
            }
        )
    return histogram
