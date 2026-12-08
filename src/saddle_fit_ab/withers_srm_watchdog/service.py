"""G-test SRM detection and anchor-shifted variance reduction immune to cancellation."""

from __future__ import annotations

import math
from typing import Iterable

from .contracts import PressureMomentReport, WatchdogAlert, WatchdogValidationError


def _upper_chi2_tail(stat: float, dof: int) -> float:
    """Evaluate upper tail P(Chi2_dof >= stat) using Wilson-Hilferty / exact gamma recursion."""
    if stat <= 0.0:
        return 1.0
    if dof <= 0:
        raise WatchdogValidationError("dof must be >= 1")
    # Exact regularized upper incomplete gamma Q(dof/2, stat/2)
    half_k = 0.5 * dof
    half_x = 0.5 * stat
    if half_x < half_k + 1.0:
        step = 1.0 / half_k
        total = step
        idx = 1
        while idx < 250:
            step *= half_x / (half_k + idx)
            total += step
            if abs(step) <= abs(total) * 1e-14:
                break
            idx += 1
        pref = math.exp(half_k * math.log(half_x) - half_x - math.lgamma(half_k))
        return max(0.0, min(1.0, 1.0 - pref * total))
    # Asymptotic continued fraction
    eps = 1e-30
    b_val = half_x + 1.0 - half_k
    c_val = 1.0 / eps
    d_val = 1.0 / max(abs(b_val), eps)
    factor = d_val
    for n in range(1, 250):
        an = -n * (n - half_k)
        b_val += 2.0
        d_val = an * d_val + b_val
        if abs(d_val) < eps:
            d_val = eps
        c_val = b_val + an / c_val
        if abs(c_val) < eps:
            c_val = eps
        d_val = 1.0 / d_val
        delta = d_val * c_val
        factor *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    pref = math.exp(half_k * math.log(half_x) - half_x - math.lgamma(half_k))
    return max(0.0, min(1.0, pref * factor))


def evaluate_withers_srm(
    actual_counts: dict[str, int],
    target_weights: dict[str, float],
    significance_level: float = 0.001,
) -> WatchdogAlert:
    """Compute G-test log-likelihood ratio and Pearson chi-square for SRM detection."""
    if len(target_weights) < 2:
        raise WatchdogValidationError("At least two arms needed for watchdog check")
    if not (0.0 < significance_level < 1.0):
        raise WatchdogValidationError("significance_level must lie in (0, 1)")
    weight_sum = sum(float(w) for w in target_weights.values())
    if abs(weight_sum - 1.0) > 1e-6 or any(float(w) <= 0.0 for w in target_weights.values()):
        raise WatchdogValidationError("target_weights must be positive and sum to 1.0")

    keys = sorted(target_weights.keys())
    counts = {k: int(actual_counts.get(k, 0)) for k in keys}
    if any(v < 0 for v in counts.values()):
        raise WatchdogValidationError("Negative arm count encountered")
    total = sum(counts.values())
    if total == 0:
        return WatchdogAlert(
            sample_total=0,
            g_statistic=0.0,
            pearson_stat=0.0,
            dof=len(keys) - 1,
            tail_probability=1.0,
            significance_level=significance_level,
            drift_flagged=False,
            diag_code="WATCHDOG_NO_SAMPLES",
            expected_map={k: 0.0 for k in keys},
            actual_map=counts,
        )

    expected = {k: total * float(target_weights[k]) for k in keys}
    g_terms: list[float] = []
    chi_terms: list[float] = []
    for k in keys:
        obs = counts[k]
        exp_k = max(expected[k], 1e-12)
        if obs > 0:
            g_terms.append(2.0 * obs * math.log(obs / exp_k))
        chi_terms.append(((obs - exp_k) ** 2) / exp_k)

    g_stat = math.fsum(g_terms)
    p_stat = math.fsum(chi_terms)
    dof = len(keys) - 1
    p_val = _upper_chi2_tail(g_stat, dof)
    flagged = p_val < significance_level
    return WatchdogAlert(
        sample_total=total,
        g_statistic=round(g_stat, 8),
        pearson_stat=round(p_stat, 8),
        dof=dof,
        tail_probability=p_val,
        significance_level=significance_level,
        drift_flagged=flagged,
        diag_code="ORTHO_SRM_DRIFT" if flagged else "OK",
        expected_map=expected,
        actual_map=counts,
    )


class RunningMomentTracker:
    """Anchor-shifted incremental moment accumulator preventing large-offset cancellation."""

    def __init__(self, moment_eps: float = 1e-9) -> None:
        if moment_eps <= 0.0:
            raise WatchdogValidationError("moment_eps must be positive")
        self.moment_eps = float(moment_eps)
        self.n = 0
        self.anchor: float | None = None
        self.sum_shifted = 0.0
        self.sum_sq_shifted = 0.0

    def push(self, reading: float) -> None:
        val = float(reading)
        if not math.isfinite(val):
            raise WatchdogValidationError(f"Non-finite pressure reading: {reading}")
        if self.anchor is None:
            self.anchor = val
        shifted = val - self.anchor
        self.n += 1
        self.sum_shifted += shifted
        self.sum_sq_shifted += shifted * shifted

    def push_batch(self, readings: Iterable[float]) -> None:
        for item in readings:
            self.push(item)

    def mean(self) -> float:
        if self.n == 0 or self.anchor is None:
            return 0.0
        return self.anchor + (self.sum_shifted / self.n)

    def variance(self) -> float:
        if self.n <= 1:
            return 0.0
        num = self.sum_sq_shifted - (self.sum_shifted * self.sum_shifted) / self.n
        return max(0.0, num / (self.n - 1))

    def safe_sigma(self) -> float:
        return math.sqrt(self.variance() + self.moment_eps)


def summarize_pressure_moments(
    readings: Iterable[float],
    moment_eps: float = 1e-9,
) -> PressureMomentReport:
    """Compute anchor-shifted mean, variance, and eps-protected standardized z-scores."""
    series = [float(v) for v in readings]
    if not series:
        raise WatchdogValidationError("Pressure reading stream is empty")
    tracker = RunningMomentTracker(moment_eps=moment_eps)
    tracker.push_batch(series)
    mu = tracker.mean()
    var = tracker.variance()
    sigma = tracker.safe_sigma()
    z_vals = tuple((x - mu) / sigma for x in series)
    return PressureMomentReport(
        n_samples=tracker.n,
        anchor_value=tracker.anchor if tracker.anchor is not None else 0.0,
        sample_mean=mu,
        unbiased_variance=var,
        protected_sigma=sigma,
        standardized_series=z_vals,
        flat_variance_protected=(var <= 1e-15),
        moment_eps=moment_eps,
    )
