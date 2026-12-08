"""O(1)-state streaming moments and small-sample rollback evidence tests.

The batch evaluator must keep peak memory independent of the number of
telemetry rows: each saddle group owns a :class:`StreamingMoments` accumulator
(Welford's online algorithm) instead of storing its pressure series.  Welford
is affine-equivariant — a unit rescaling multiplies ``mean`` by the scale and
``unbiased_variance`` by the scale squared, while a zero-point translation
changes neither the variance nor the M2 accumulator.

For high-withers horses the cohort is deliberately small, so a naive
"first breach wins" early stop falsely retires usable saddle types.  The
evidence gate below asks whether the observed breach count is statistically
sufficient to conclude the true fault rate exceeds the policy ceiling, using
either a Wilson lower bound or the exact one-sided Clopper-Pearson bound.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable, Sequence


class BatchStatisticsError(ValueError):
    """Raised when streaming statistics receive invalid input."""


# ---------------------------------------------------------------------------
# Streaming moments
# ---------------------------------------------------------------------------


class StreamingMoments:
    """Welford online mean / unbiased variance / extrema with O(1) state."""

    __slots__ = ("n", "mean", "m2", "min_value", "max_value", "sum_value")

    def __init__(self) -> None:
        self.n: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0  # sum of squared deviations from the running mean
        self.min_value: float = math.inf
        self.max_value: float = -math.inf
        self.sum_value: float = 0.0

    def push(self, value: float) -> None:
        x = float(value)
        if not math.isfinite(x):
            raise BatchStatisticsError(f"Non-finite pressure reading: {value!r}")
        self.n += 1
        self.sum_value += x
        if self.n == 1:
            self.mean = x
            self.m2 = 0.0
            self.min_value = x
            self.max_value = x
            return
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        if x < self.min_value:
            self.min_value = x
        if x > self.max_value:
            self.max_value = x

    def push_many(self, values: Iterable[float]) -> None:
        for value in values:
            self.push(value)

    @property
    def unbiased_variance(self) -> float:
        """Bessel-corrected sample variance (denominator ``n - 1``)."""
        if self.n <= 1:
            return 0.0
        return max(0.0, self.m2 / (self.n - 1))

    @property
    def sample_std(self) -> float:
        return math.sqrt(self.unbiased_variance)

    @property
    def peak(self) -> float:
        return self.max_value if self.n else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "mean": self.mean if self.n else 0.0,
            "unbiased_variance": self.unbiased_variance,
            "sample_std": self.sample_std,
            "peak": self.peak,
            "min": self.min_value if self.n else 0.0,
        }


def unbiased_variance(values: Iterable[float]) -> float:
    """Compute the unbiased sample variance in one streaming pass (n-1)."""
    tracker = StreamingMoments()
    tracker.push_many(values)
    return tracker.unbiased_variance


def sample_variance(values: Iterable[float]) -> float:
    """Alias for :func:`unbiased_variance`."""
    return unbiased_variance(values)


def population_variance(values: Sequence[float]) -> float:
    """Population variance (denominator n), provided for cross-checks."""
    series = [float(v) for v in values]
    n = len(series)
    if n == 0:
        return 0.0
    mean = math.fsum(series) / n
    return math.fsum((x - mean) ** 2 for x in series) / n


# ---------------------------------------------------------------------------
# Normal / binomial evidence bounds
# ---------------------------------------------------------------------------


def _horner(poly: Sequence[float], x: float) -> float:
    """Evaluate a polynomial given highest-degree-first coefficients."""
    result = 0.0
    for coef in poly:
        result = result * x + coef
    return result


@lru_cache(maxsize=64)
def normal_ppf(probability: float) -> float:
    """Inverse standard-normal CDF via Acklam's rational approximation."""
    p = float(probability)
    if not 0.0 < p < 1.0:
        raise BatchStatisticsError("normal_ppf requires 0 < p < 1")
    if p < 0.5:
        return -normal_ppf(1.0 - p)
    a = [
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539387227e00, 4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    ]
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return _horner(c, q) / (_horner(d, q) * q + 1.0)
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return q * _horner(a, r) / (_horner(b, r) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -_horner(c, q) / (_horner(d, q) * q + 1.0)


def wilson_lower_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided (or two-sided half-width) Wilson lower bound for a binomial rate."""
    if n <= 0:
        return 0.0
    k = max(0, min(int(k), n))
    if not 0.5 <= confidence < 1.0:
        raise BatchStatisticsError("confidence must lie in [0.5, 1)")
    z = normal_ppf(1.0 - 0.5 * (1.0 - confidence))
    p_hat = k / n
    denom = 1.0 + z * z / n
    center = p_hat + z * z / (2.0 * n)
    half = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n))
    return max(0.0, (center - half) / denom)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(k), n))
    z = normal_ppf(1.0 - 0.5 * (1.0 - confidence))
    p_hat = k / n
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _binomial_upper_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), evaluated with log-stable terms."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0 if k <= n else 0.0
    # Sum terms j = k..n via recurrence anchored at j=k using log-comb.
    log_comb_k = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    log_term = log_comb_k + k * math.log(p) + (n - k) * math.log1p(-p)
    total = math.exp(log_term)
    term = total
    for j in range(k, n):
        # T_{j+1}/T_j = C(n,j+1)/C(n,j) * p/(1-p) = (n-j)/(j+1) * p/(1-p)
        term *= (n - j) / (j + 1) * p / (1.0 - p)
        total += term
        if total >= 1.0:
            return 1.0
    return min(1.0, total)


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound for p.

    Solves ``P_{p=L}(X >= k) = alpha`` for ``k >= 1``; returns 0 for k=0.
    """
    if n <= 0:
        return 0.0
    k = max(0, min(int(k), n))
    if k == 0:
        return 0.0
    if not 0.0 < alpha < 1.0:
        raise BatchStatisticsError("alpha must lie in (0, 1)")
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binomial_upper_tail(k, n, mid) > alpha:
            # Tail increases with p; bound is where tail == alpha.
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def evidence_lower_bound(
    faults: int,
    samples: int,
    confidence: float = 0.95,
    method: str = "clopper_pearson",
) -> float:
    """Return the lower confidence bound used by the early-rollback gate."""
    method_norm = str(method).strip().lower().replace("-", "_")
    if method_norm in ("wilson", "wilson_score"):
        return wilson_lower_bound(faults, samples, confidence)
    if method_norm in ("clopper_pearson", "cp", "exact", "clopper-pearson"):
        return clopper_pearson_lower(faults, samples, alpha=1.0 - confidence)
    raise BatchStatisticsError(f"Unknown evidence method: {method!r}")


def evaluate_evidence_gate(
    faults: int,
    samples: int,
    ceiling: float,
    *,
    confidence: float = 0.95,
    method: str = "clopper_pearson",
    min_samples: int = 5,
    min_faults: int = 1,
) -> dict[str, object]:
    """Decide whether small-cohort evidence justifies a rollback.

    The gate fires only when the sample floor is met and the one-sided lower
    confidence bound on the true fault rate is strictly above ``ceiling``.
    This keeps a handful of early breaches (e.g. 1/6) from retiring a usable
    saddle type while still allowing a genuinely dangerous cohort (e.g. 5/5
    severe faults) to be rolled back immediately.
    """
    k = int(faults)
    n = int(samples)
    rate = (k / n) if n > 0 else 0.0
    lower = evidence_lower_bound(k, n, confidence=confidence, method=method) if n > 0 else 0.0
    n_ok = n >= int(min_samples)
    k_ok = k >= int(min_faults)
    bound_ok = lower > float(ceiling)
    passed = bool(n_ok and k_ok and bound_ok)
    if n == 0:
        code = "EARLY_STOP_NO_SAMPLES"
    elif not n_ok:
        code = "HIGH_WITHER_WARMUP_LOW_N"
    elif not bound_ok:
        code = "HIGH_WITHER_EVIDENCE_INSUFFICIENT"
    else:
        code = "HIGH_WITHER_EVIDENCE_ROLLBACK"
    return {
        "gate_passed": passed,
        "decision_code": code,
        "faults": k,
        "samples": n,
        "observed_rate": rate,
        "ceiling": float(ceiling),
        "confidence": float(confidence),
        "method": str(method),
        "lower_bound": lower,
        "min_samples": int(min_samples),
        "min_faults": int(min_faults),
        "sample_floor_met": n_ok,
        "fault_floor_met": k_ok,
        "bound_exceeds_ceiling": bound_ok,
    }
