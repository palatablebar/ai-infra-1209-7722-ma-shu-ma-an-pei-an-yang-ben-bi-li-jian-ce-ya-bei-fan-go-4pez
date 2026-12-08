"""Shifted log-partition functions, temperature calibration, and equine OOD blocking."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from saddle_fit_ab.saddler_req_router.contracts import FittingOrder

from .contracts import EquineBaselineStats, EquineScoringError, EquineUpliftScore


def log_partition(raw_scores: Sequence[float]) -> float:
    """Compute log(sum(exp(s))) using max-shift and math.fsum to prevent overflow/underflow."""
    floats = [float(v) for v in raw_scores]
    if not floats:
        raise EquineScoringError("raw_scores cannot be empty")
    if any(not math.isfinite(v) for v in floats):
        raise EquineScoringError("raw_scores contain NaN or Inf")
    anchor = max(floats)
    shifted_sum = math.fsum(math.exp(v - anchor) for v in floats)
    return anchor + math.log(shifted_sum)


def stable_calibrated_probs(
    raw_scores: Sequence[float],
    temp_scale: float = 1.0,
) -> tuple[float, ...]:
    """Evaluate temperature-scaled softmax probabilities stably via shifted log_partition."""
    if temp_scale <= 0.0 or not math.isfinite(temp_scale):
        raise EquineScoringError(f"Invalid temp_scale={temp_scale}")
    scaled = [float(v) / temp_scale for v in raw_scores]
    lse = log_partition(scaled)
    return tuple(math.exp(s - lse) for s in scaled)


def equine_z_distance(order: FittingOrder, baseline: EquineBaselineStats) -> float:
    """Compute normalized RMS z-distance from standard sport-horse back conformation."""
    dz = (
        (order.wither_height_cm - baseline.wither_height_mean) / baseline.wither_height_sd,
        (order.shoulder_angle_deg - baseline.shoulder_angle_mean) / baseline.shoulder_angle_sd,
        (order.gullet_width_mm - baseline.gullet_width_mean) / baseline.gullet_width_sd,
        (order.loin_length_mm - baseline.loin_length_mean) / baseline.loin_length_sd,
    )
    return math.sqrt(math.fsum(v * v for v in dz) / len(dz))


def evaluate_equine_uplift(
    order: FittingOrder,
    baseline: EquineBaselineStats | None = None,
    temp_scale: float = 1.6,
    ood_distance_cap: float = 3.1,
    ood_energy_floor: float = -1.25,
) -> EquineUpliftScore:
    """Score rider-horse saddler affinities with temperature calibration and OOD blocking."""
    scores = order.raw_affinities if order.raw_affinities else (0.4, 1.1, 0.3)
    ref = baseline or EquineBaselineStats()
    raw_p = stable_calibrated_probs(scores, temp_scale=1.0)
    cal_p = stable_calibrated_probs(scores, temp_scale=temp_scale)
    lse_t = log_partition([v / temp_scale for v in scores])
    z_dist = equine_z_distance(order, ref)
    energy = -temp_scale * lse_t + 0.7 * z_dist
    blocked = z_dist > ood_distance_cap or (-energy < ood_energy_floor and z_dist > 1.9)
    return EquineUpliftScore(
        rider_horse_id=order.rider_horse_id,
        log_partition_val=round(log_partition(scores), 8),
        uncalibrated_probs=tuple(round(p, 8) for p in raw_p),
        calibrated_probs=tuple(round(p, 8) for p in cal_p),
        temp_scale=temp_scale,
        hybrid_energy=round(energy, 6),
        z_distance=round(z_dist, 6),
        ood_blocked=blocked,
        diag_code="EQUINE_OOD_BLOCKED" if blocked else "OK",
    )


def compute_calibration_ece(
    probs: Sequence[float],
    targets: Sequence[int],
    bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    if len(probs) != len(targets):
        raise EquineScoringError("probs and targets length mismatch")
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for idx in range(bins):
        lo = idx / bins
        hi = (idx + 1) / bins
        hits = [
            i for i, p in enumerate(probs)
            if (lo <= float(p) < hi) or (idx == bins - 1 and float(p) == 1.0)
        ]
        if not hits:
            continue
        conf_avg = math.fsum(float(probs[i]) for i in hits) / len(hits)
        acc_avg = math.fsum(1.0 if int(targets[i]) == 1 else 0.0 for i in hits) / len(hits)
        ece += (len(hits) / n) * abs(acc_avg - conf_avg)
    return ece


def optimize_temperature(
    score_rows: Iterable[Sequence[float]],
    targets: Sequence[int],
    low_t: float = 0.5,
    high_t: float = 5.0,
    grid_points: int = 46,
) -> float:
    """Grid-search NLL-optimal calibration temperature for multi-arm saddler affinities."""
    rows = [tuple(float(v) for v in r) for r in score_rows]
    if len(rows) != len(targets) or not rows:
        raise EquineScoringError("Non-empty score_rows matching targets required")
    opt_t = 1.0
    opt_loss = float("inf")
    for step in range(grid_points):
        cand_t = low_t + (high_t - low_t) * step / max(grid_points - 1, 1)
        loss = 0.0
        for row, y in zip(rows, targets):
            probs = stable_calibrated_probs(row, temp_scale=cand_t)
            cls = 1 if int(y) == 1 and len(probs) > 1 else 0
            loss -= math.log(max(probs[cls], 1e-12))
        if loss < opt_loss:
            opt_loss = loss
            opt_t = cand_t
    return round(opt_t, 4)
