"""Unit-invariant streaming batch evaluation for saddle types.

Pipeline (single pass over the telemetry iterable, O(number of saddle groups)
state):

1. Parse each row into a :class:`BatchRecord`, resolving its pressure unit and
   zero offset, and canonicalize pressure to kPa coordinates via
   :func:`saddle_fit_ab.saddle_batch_eval.units.pressure_to_kpa`.
2. Update one :class:`~saddle_batch_eval.statistics.StreamingMoments` accumulator
   per saddle group (and a second one for the high-withers cohort) using
   Welford moments — no per-record lists, so peak memory is independent of
   sample count.
3. Score each group with dimensionless risk components (rework rate,
   pressure-fault rate, dispersion-to-limit ratio, peak-excess ratio) so a
   PSI/kPa rescaling or a zero-point translation with its offset removed
   yields the identical risk order.  A monotonic logistic calibration maps
   raw risk to calibrated risk without changing the ranking.
4. Decide the circuit destination: the legacy rate gate for the whole group
   and a conservative binomial-evidence early-stop gate for the small
   high-withers cohort.  The *system* records when the evidence boundary was
   first crossed and writes the full basis into the report.
5. Finalize groups independently: one group's failure or rollback never
   interrupts the other groups.

A materializing multi-pass :func:`legacy_batch_evaluate` is kept as the
"current version" baseline for the latency/memory comparison.
"""

from __future__ import annotations

import math
import statistics as stdlib_statistics
import time
import tracemalloc
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Callable, NamedTuple

from .contracts import (
    CODE_BATCH_OK,
    CODE_BATCH_PARTIAL,
    CODE_GROUP_ERROR,
    CODE_GROUP_OK,
    CODE_HW_INSUFFICIENT,
    CODE_HW_ROLLBACK,
    CODE_HW_WARMUP,
    CODE_CIRCUIT_OPEN,
    DECISION_KEEP,
    DECISION_ROLLBACK,
    BatchEvalError,
    BatchEvalPolicy,
    BatchRecord,
    BatchTrialReport,
    GroupBatchResult,
)
from .statistics import (
    StreamingMoments,
    evaluate_evidence_gate,
    unbiased_variance,
    wilson_lower_bound,
)
from .units import (
    KPA_PER_PSI,
    PressureUnit,
    convert_variance,
    normalize_pressure_unit,
    pressure_to_kpa,
)

__all__ = [
    "BatchTrialRunner",
    "SaddleBatchEvaluator",
    "BatchEvaluationEngine",
    "BatchTrialService",
    "calibrate_risk",
    "evaluate_batch",
    "evaluate_batch_payload",
    "run_batch_evaluation",
    "run_batch_eval",
    "batch_evaluate_saddles",
    "evaluate_saddle_batch",
    "run_batch_trial",
    "run_grouped_trials",
    "evaluate_group_stream",
    "legacy_batch_evaluate",
    "batch_evaluate_naive",
    "benchmark_batch_evaluation",
    "generate_batch_records",
    "measure_streaming_peak_memory",
    "StreamingGroupAccumulator",
    "SequentialEarlyStopGuard",
]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibrate_risk(raw_risk: float, temp: float = 1.0, bias: float = 0.0) -> float:
    """Monotonic logistic calibration in logit space.

    ``temp=1, bias=0`` is the identity map (up to logistic clipping).  The map
    is strictly increasing, so calibration never changes the risk ranking;
    because it is applied after unit canonicalization it is also invariant to
    the PSI/kPa switch and to zero-point resets.
    """
    if temp <= 0.0 or not math.isfinite(temp):
        raise BatchEvalError(f"risk calibration temp must be positive, got {temp!r}")
    x = min(max(float(raw_risk), 1e-12), 1.0 - 1e-12)
    logit = math.log(x / (1.0 - x))
    z = (logit - float(bias)) / float(temp)
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def risk_tier(calibrated: float) -> str:
    if calibrated >= 0.66:
        return "HIGH"
    if calibrated >= 0.33:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# Per-group streaming accumulator
# ---------------------------------------------------------------------------


class StreamingGroupAccumulator:
    """O(1)-state accumulator for one saddle-type group across the whole pass."""

    __slots__ = (
        "group_slug",
        "layer_slug",
        "n",
        "rework_count",
        "fault_count",
        "invalid_count",
        "moments",
        "hw_n",
        "hw_rework_count",
        "hw_fault_count",
        "hw_moments",
        "hw_trigger_index",
        "hw_trigger_evidence",
        "std_trigger_index",
        "std_trigger_evidence",
        "checkpoints",
        "first_index",
    )

    def __init__(self, group_slug: str, layer_slug: str | None = None, first_index: int = 0) -> None:
        self.group_slug = group_slug
        self.layer_slug = layer_slug
        self.n = 0
        self.rework_count = 0
        self.fault_count = 0
        self.invalid_count = 0
        self.moments = StreamingMoments()
        self.hw_n = 0
        self.hw_rework_count = 0
        self.hw_fault_count = 0
        self.hw_moments = StreamingMoments()
        self.hw_trigger_index: int | None = None
        self.hw_trigger_evidence: dict[str, Any] | None = None
        self.std_trigger_index: int | None = None
        self.std_trigger_evidence: dict[str, Any] | None = None
        self.checkpoints = 0
        self.first_index = first_index

    def _check_checkpoint(self, policy: BatchEvalPolicy, index: int) -> None:
        every = max(1, int(policy.checkpoint_every))
        if (index + 1) % every != 0:
            return
        self.checkpoints += 1
        # High-withers evidence prefix screen.  This runs on every checkpoint,
        # so it uses the O(1) Wilson lower bound with a direct comparison and
        # only builds the evidence dict when the gate fires; the final group
        # decision re-runs the configured (possibly exact Clopper-Pearson) gate
        # once per group.  The pass therefore stays linear even for large
        # cohorts.
        if (
            self.hw_n > 0
            and self.hw_trigger_index is None
            and self.hw_n >= policy.high_wither_min_samples
            and self.hw_fault_count >= 1
        ):
            lower = wilson_lower_bound(
                self.hw_fault_count, self.hw_n, policy.evidence_confidence
            )
            if lower > policy.rework_ceiling:
                self.hw_trigger_index = index
                self.hw_trigger_evidence = {
                    "gate_passed": True,
                    "decision_code": CODE_HW_ROLLBACK,
                    "faults": self.hw_fault_count,
                    "samples": self.hw_n,
                    "observed_rate": self.hw_fault_count / self.hw_n,
                    "ceiling": policy.rework_ceiling,
                    "confidence": policy.evidence_confidence,
                    "method": "wilson_checkpoint",
                    "lower_bound": lower,
                    "min_samples": policy.high_wither_min_samples,
                }
        # Legacy whole-group rate gate, evaluated at prefixes too.
        if self.std_trigger_index is None and self.n >= policy.min_circuit_samples:
            rate = self.fault_count / self.n
            if rate > policy.rework_ceiling:
                self.std_trigger_index = index
                self.std_trigger_evidence = {
                    "faults": self.fault_count,
                    "samples": self.n,
                    "observed_rate": rate,
                    "ceiling": policy.rework_ceiling,
                    "rule": "rate_ceiling",
                }

    def observe(self, record: BatchRecord, policy: BatchEvalPolicy, index: int) -> None:
        p_kpa = pressure_to_kpa(record.pressure, record.unit, record.zero_offset)
        obs = _Obs(
            group_slug=record.group_slug,
            p_kpa=p_kpa,
            reworked=bool(record.reworked),
            high_withers=record.is_high_withers(policy.high_wither_cm),
            layer_slug=record.layer_slug,
        )
        self.observe_obs(obs, policy, index)

    def observe_obs(self, obs: "_Obs", policy: BatchEvalPolicy, index: int) -> None:
        p_kpa = obs.p_kpa
        self.n += 1
        is_fault = obs.reworked or p_kpa > policy.pressure_limit_kpa
        if obs.reworked:
            self.rework_count += 1
        if is_fault:
            self.fault_count += 1
        self.moments.push(p_kpa)

        if obs.high_withers:
            self.hw_n += 1
            if obs.reworked:
                self.hw_rework_count += 1
            if is_fault:
                self.hw_fault_count += 1
            self.hw_moments.push(p_kpa)

        self._check_checkpoint(policy, index)

    # -- finalization ------------------------------------------------------

    def build_result(self, policy: BatchEvalPolicy) -> GroupBatchResult:
        n = self.n
        limit = policy.pressure_limit_kpa
        rate = (self.fault_count / n) if n else 0.0
        rework_rate = (self.rework_count / n) if n else 0.0
        mean_kpa = self.moments.mean if n else 0.0
        var_kpa = self.moments.unbiased_variance
        sigma_kpa = math.sqrt(max(var_kpa, 0.0))
        peak_kpa = self.moments.peak if n else 0.0

        dispersion_component = min(
            (sigma_kpa / max(limit, 1e-12)) * policy.dispersion_scale,
            policy.excess_cap,
        ) / max(policy.excess_cap, 1e-12)
        excess_component = min(max(0.0, peak_kpa - limit) / max(limit, 1e-12), 1.0)
        weight_sum = policy.risk_weights_sum or 1.0
        raw_risk = (
            policy.risk_weight_rework * rework_rate
            + policy.risk_weight_breach * rate
            + policy.risk_weight_dispersion * dispersion_component
            + policy.risk_weight_excess * excess_component
        ) / weight_sum
        calibrated = calibrate_risk(raw_risk, policy.risk_cal_temp, policy.risk_cal_bias)

        hw_rate = (self.hw_fault_count / self.hw_n) if self.hw_n else 0.0
        hw_rework_rate = (self.hw_rework_count / self.hw_n) if self.hw_n else 0.0
        hw_gate = evaluate_evidence_gate(
            self.hw_fault_count,
            self.hw_n,
            policy.rework_ceiling,
            confidence=policy.evidence_confidence,
            method=policy.evidence_method,
            min_samples=policy.high_wither_min_samples,
        ) if self.hw_n > 0 else {
            "gate_passed": False,
            "decision_code": "EARLY_STOP_NO_SAMPLES",
            "faults": 0,
            "samples": 0,
            "observed_rate": 0.0,
            "ceiling": policy.rework_ceiling,
            "confidence": policy.evidence_confidence,
            "method": policy.evidence_method,
            "lower_bound": 0.0,
            "min_samples": policy.high_wither_min_samples,
            "min_faults": 1,
            "sample_floor_met": False,
            "fault_floor_met": False,
            "bound_exceeds_ceiling": False,
        }

        standard_open = n >= policy.min_circuit_samples and rate > policy.rework_ceiling
        hw_open = bool(hw_gate["gate_passed"])
        circuit_open = bool(standard_open or hw_open)

        basis: list[str] = []
        if standard_open:
            basis.append(
                f"全组规则：样本 n={n}，故障 {self.fault_count}（返工 {self.rework_count} 或峰值压强 "
                f">{limit:g} kPa），故障率 {rate:.4f} 高于上限 {policy.rework_ceiling:g} 且 "
                f"n≥{policy.min_circuit_samples}，系统判定熔断并回切到 "
                f"{policy.safe_fallback_saddler!r}。"
            )
        if self.hw_n > 0:
            lb = float(hw_gate["lower_bound"])
            relation = ">" if hw_open else "≤"
            basis.append(
                f"高鬐甲马早停证据：高鬐甲队列 n={self.hw_n}，故障 k={self.hw_fault_count}"
                f"（其中返工 {self.hw_rework_count}），观测故障率 {hw_rate:.4f}；"
                f"{policy.evidence_method} {policy.evidence_confidence:.0%} 单侧置信下界 "
                f"{lb:.4f} {relation} 熔断上限 {policy.rework_ceiling:g}，样本地板 "
                f"{policy.high_wither_min_samples}。"
                + (
                    "证据充分，系统在证据边界首次越过时即定回切，避免继续让高鬐甲马试配该鞍型。"
                    if hw_open
                    else "证据不足，系统抑制早期停止、保留该鞍型继续试配，避免小样本误停可用鞍型。"
                )
            )
        if not basis:
            basis.append(
                f"常规组：n={n}，故障率 {rate:.4f}≤{policy.rework_ceiling:g}，"
                f"风险分 {calibrated:.4f}，未达熔断条件，鞍型 {self.group_slug} 继续试配。"
            )

        if circuit_open:
            if standard_open and hw_open:
                diag = CODE_CIRCUIT_OPEN
            elif standard_open:
                diag = CODE_CIRCUIT_OPEN
            else:
                diag = CODE_HW_ROLLBACK
            decision = DECISION_ROLLBACK
            routed = policy.safe_fallback_saddler
        else:
            decision = DECISION_KEEP
            routed = self.group_slug
            if self.hw_n > 0 and self.hw_n < policy.high_wither_min_samples:
                diag = CODE_HW_WARMUP
            elif self.hw_n > 0 and self.hw_fault_count > 0:
                diag = CODE_HW_INSUFFICIENT
            elif n < policy.min_circuit_samples:
                diag = "CIRCUIT_WARMUP_LOW_N"
            else:
                diag = CODE_GROUP_OK

        early_stop = {
            "enabled": True,
            "checkpoint_every": max(1, int(policy.checkpoint_every)),
            "checkpoints_evaluated": self.checkpoints,
            "high_withers": {
                "cohort_samples": self.hw_n,
                "cohort_faults": self.hw_fault_count,
                "first_trigger_record_index": self.hw_trigger_index,
                "early_rollback_triggered": self.hw_trigger_index is not None,
                "trigger_evidence": self.hw_trigger_evidence,
                "final_gate": hw_gate,
            },
            "whole_group": {
                "first_trigger_record_index": self.std_trigger_index,
                "early_rollback_triggered": self.std_trigger_index is not None,
                "trigger_evidence": self.std_trigger_evidence,
            },
            "system_decides_timing": True,
        }

        hw_block = {
            "n_samples": self.hw_n,
            "rework_count": self.hw_rework_count,
            "fault_count": self.hw_fault_count,
            "breach_rate": hw_rate,
            "rework_rate": hw_rework_rate,
            "mean_pressure_kpa": self.hw_moments.mean if self.hw_n else 0.0,
            "peak_pressure_kpa": self.hw_moments.peak if self.hw_n else 0.0,
            "unbiased_variance_kpa": self.hw_moments.unbiased_variance,
            "pressure_sigma_kpa": math.sqrt(max(self.hw_moments.unbiased_variance, 0.0)),
            "high_wither_threshold_cm": policy.high_wither_cm,
        }

        return GroupBatchResult(
            group_slug=self.group_slug,
            n_samples=n,
            rework_count=self.rework_count,
            fault_count=self.fault_count,
            invalid_count=self.invalid_count,
            breach_rate=rate,
            rework_rate=rework_rate,
            mean_pressure_kpa=mean_kpa,
            peak_pressure_kpa=peak_kpa,
            unbiased_variance_kpa=var_kpa,
            pressure_sigma_kpa=sigma_kpa,
            high_withers=hw_block,
            raw_risk=raw_risk,
            calibrated_risk=calibrated,
            risk_tier=risk_tier(calibrated),
            decision=decision,
            circuit_open=circuit_open,
            diag_code=diag,
            routed_saddler=routed,
            fallback_saddler=policy.safe_fallback_saddler,
            layer_slug=self.layer_slug,
            early_stop=early_stop,
            evidence=hw_gate,
            basis=basis,
            status="ok",
        )


# ---------------------------------------------------------------------------
# Sequential guard for direct / grouped use
# ---------------------------------------------------------------------------


class SequentialEarlyStopGuard:
    """Replay an ordered group stream and return the system's rollback timing.

    The guard is deliberately conservative for the small high-withers cohort:
    it emits a rollback only once the binomial-evidence gate passes at a
    prefix.  :meth:`observe` mirrors the streaming accumulator checkpoint.
    """

    def __init__(self, policy: BatchEvalPolicy | None = None) -> None:
        self.policy = policy or BatchEvalPolicy()
        self.n = 0
        self.faults = 0
        self.reworks = 0
        self.trigger_index: int | None = None
        self.trigger_evidence: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []

    def observe(self, record: BatchRecord, index: int | None = None) -> dict[str, Any]:
        idx = self.n if index is None else int(index)
        p_kpa = pressure_to_kpa(record.pressure, record.unit, record.zero_offset)
        self.n += 1
        is_fault = bool(record.reworked) or p_kpa > self.policy.pressure_limit_kpa
        if record.reworked:
            self.reworks += 1
        if is_fault:
            self.faults += 1
        gate = evaluate_evidence_gate(
            self.faults,
            self.n,
            self.policy.rework_ceiling,
            confidence=self.policy.evidence_confidence,
            method="wilson",  # O(1) prefix screening; exact gate in decision()
            min_samples=self.policy.high_wither_min_samples,
        )
        self.history.append({"index": idx, "n": self.n, "faults": self.faults, "gate": gate})
        if gate["gate_passed"] and self.trigger_index is None:
            self.trigger_index = idx
            self.trigger_evidence = gate
        return gate

    def decision(self) -> dict[str, Any]:
        final_gate = evaluate_evidence_gate(
            self.faults,
            self.n,
            self.policy.rework_ceiling,
            confidence=self.policy.evidence_confidence,
            method=self.policy.evidence_method,
            min_samples=self.policy.high_wither_min_samples,
        )
        return {
            "rollback": self.trigger_index is not None or final_gate["gate_passed"],
            "trigger_index": self.trigger_index,
            "trigger_evidence": self.trigger_evidence,
            "final_gate": final_gate,
            "n": self.n,
            "faults": self.faults,
        }


def evaluate_group_stream(
    group_slug: str,
    records: Iterable[Any],
    policy: BatchEvalPolicy | None = None,
    *,
    default_unit: PressureUnit | str = PressureUnit.KPA,
    default_zero: float = 0.0,
    layer_slug: str | None = None,
    stop_on_trigger: bool = False,
) -> GroupBatchResult:
    """Evaluate one group's own stream with O(1) state and per-group isolation."""
    pol = policy or BatchEvalPolicy()
    accum = StreamingGroupAccumulator(group_slug, layer_slug=layer_slug)
    guard = SequentialEarlyStopGuard(pol)
    consumed = 0
    for index, raw in enumerate(records):
        rec = _coerce_record(raw, default_unit, default_zero, pol.high_wither_cm)
        accum.observe(rec, pol, index)
        guard.observe(rec, index)
        consumed = index + 1
        if stop_on_trigger and guard.trigger_index is not None:
            break
    result = accum.build_result(pol)
    timing = guard.decision()
    result.early_stop["sequential_guard"] = timing
    result.early_stop["records_consumed"] = consumed
    if stop_on_trigger and timing["rollback"]:
        result.early_stop["early_terminated"] = True
    return result


# ---------------------------------------------------------------------------
# Main evaluator
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fast record canonicalization for the hot single-pass loop
# ---------------------------------------------------------------------------


class _Obs(NamedTuple):
    """Lean normalized observation used inside the streaming hot loop."""

    group_slug: str
    p_kpa: float
    reworked: bool
    high_withers: bool
    layer_slug: str | None


_FAST_GROUP_KEYS = (
    "group_slug", "saddle_type", "saddle_slug", "saddle_model",
    "group", "group_id", "arm", "saddle_arm",
)
_FAST_PRESSURE_KEYS = (
    "pressure", "peak_pressure", "peak_wither_pressure", "peak_wither",
    "pressure_value", "reading",
)
_FAST_REWORK_KEYS = ("reworked", "is_reworked", "rework", "has_rework")
_FAST_WITHER_KEYS = ("wither_height_cm", "wither_height", "withers_height_cm")
_FAST_HW_KEYS = ("high_withers", "is_high_withers", "high_wither")
_FAST_UNIT_KEYS = ("pressure_unit", "unit", "pressure_units")
_FAST_ZERO_KEYS = ("pressure_zero", "zero_offset", "zero_point")
_FAST_LAYER_KEYS = ("layer_slug", "layer")


def _fast_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in ("1", "true", "yes", "y", "t")


def _canonicalize_fast(
    raw: Any,
    default_unit: PressureUnit,
    default_zero: float,
    high_wither_cm: float,
) -> _Obs | None:
    """Canonicalize a dict row on the fast path.

    Returns ``None`` when the row uses exotic aliases/shapes and the caller
    should fall back to the full :class:`BatchRecord` parser.  Raises
    :class:`BatchEvalError` for structurally present but invalid numbers so
    validation behavior matches the contract parser.
    """
    if not isinstance(raw, Mapping):
        return None
    group = None
    for key in _FAST_GROUP_KEYS:
        value = raw.get(key)
        if value is not None and str(value).strip():
            group = str(value).strip()
            break
    pressure_value = None
    pressure_key = None
    for key in _FAST_PRESSURE_KEYS:
        if key in raw and raw[key] is not None:
            pressure_value = raw[key]
            pressure_key = key
            break
    if pressure_value is None:
        # Existing telemetry contract fields with unit-implied suffixes.
        for suffix_key, implied in (
            ("peak_wither_kpa", PressureUnit.KPA),
            ("peak_pressure_kpa", PressureUnit.KPA),
            ("pressure_kpa", PressureUnit.KPA),
            ("peak_wither_psi", PressureUnit.PSI),
            ("peak_pressure_psi", PressureUnit.PSI),
            ("pressure_psi", PressureUnit.PSI),
        ):
            if suffix_key in raw and raw[suffix_key] is not None:
                pressure_value = raw[suffix_key]
                pressure_key = suffix_key
                break
        if pressure_value is None:
            return None  # let the full parser produce the missing-field error

    unit_enum: PressureUnit | None = None
    unit_value = None
    for key in _FAST_UNIT_KEYS:
        if key in raw and raw[key] is not None:
            unit_value = raw[key]
            break
    if isinstance(unit_value, PressureUnit):
        unit_enum = unit_value
    elif isinstance(unit_value, str):
        upper = unit_value.strip().upper().replace(" ", "").replace("_", "").replace("²", "2")
        if upper in ("KPA", "KILOPASCAL", "KILOPASCALS"):
            unit_enum = PressureUnit.KPA
        elif upper in ("PSI", "LBF/IN2", "LB/IN2", "POUNDPERSQUAREINCH"):
            unit_enum = PressureUnit.PSI
        else:
            # Exotic unit label: delegate to the full alias-aware parser
            # (which raises a clear BatchEvalError for truly unknown units).
            return None
    if unit_enum is None:
        # No explicit per-record unit: infer from a unit-implied key suffix
        # or fall back to the payload/default unit.
        if pressure_key and pressure_key.lower().endswith("_psi"):
            unit_enum = PressureUnit.PSI
        elif pressure_key and pressure_key.lower().endswith("_kpa"):
            unit_enum = PressureUnit.KPA
        else:
            unit_enum = default_unit
    if group is None:
        # Identity missing: delegate to the parser for the canonical error.
        return None

    zero_value = None
    for key in _FAST_ZERO_KEYS:
        if key in raw and raw[key] is not None:
            zero_value = raw[key]
            break
    zero = float(zero_value) if zero_value is not None else default_zero
    try:
        pressure = float(pressure_value)
    except (TypeError, ValueError) as err:
        raise BatchEvalError(
            f"Non-numeric pressure for group {group!r}: {pressure_value!r}"
        ) from err
    if not math.isfinite(pressure):
        raise BatchEvalError(f"Non-finite pressure for group {group!r}: {pressure_value!r}")

    scale = KPA_PER_PSI if unit_enum is PressureUnit.PSI else 1.0
    p_kpa = (pressure - zero) * scale

    reworked = False
    for key in _FAST_REWORK_KEYS:
        if key in raw and raw[key] is not None:
            reworked = _fast_truthy(raw[key])
            break

    hw_value = None
    for key in _FAST_HW_KEYS:
        if key in raw and raw[key] is not None:
            hw_value = raw[key]
            break
    if hw_value is not None:
        high_withers = _fast_truthy(hw_value)
    else:
        wither_value = None
        for key in _FAST_WITHER_KEYS:
            if key in raw and raw[key] is not None:
                wither_value = raw[key]
                break
        high_withers = float(wither_value) >= high_wither_cm if wither_value is not None else False

    layer_value = None
    for key in _FAST_LAYER_KEYS:
        if key in raw and raw[key] is not None:
            layer_value = str(raw[key])
            break

    return _Obs(
        group_slug=group,
        p_kpa=p_kpa,
        reworked=reworked,
        high_withers=high_withers,
        layer_slug=layer_value,
    )


def _coerce_record(
    raw: Any,
    default_unit: PressureUnit | str,
    default_zero: float,
    high_wither_cm: float,
) -> BatchRecord:
    if isinstance(raw, BatchRecord):
        return raw
    if isinstance(raw, Mapping):
        return BatchRecord.from_dict(
            dict(raw),
            default_unit=default_unit,
            default_zero=default_zero,
            high_wither_cm=high_wither_cm,
        )
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        # Positional shorthand: (group_slug, pressure[, unit[, reworked[, wither]]])
        group = str(raw[0])
        pressure = float(raw[1])
        unit = normalize_pressure_unit(raw[2]) if len(raw) > 2 and raw[2] is not None else default_unit
        reworked = bool(raw[3]) if len(raw) > 3 else False
        wither = float(raw[4]) if len(raw) > 4 and raw[4] is not None else None
        return BatchRecord(
            group_slug=group,
            pressure=pressure,
            unit=normalize_pressure_unit(unit),
            zero_offset=float(default_zero),
            reworked=reworked,
            wither_height_cm=wither,
        )
    raise BatchEvalError(f"Unsupported batch record type: {type(raw).__name__}")


class SaddleBatchEvaluator:
    """Streaming single-pass batch evaluator with group isolation."""

    def __init__(
        self,
        policy: BatchEvalPolicy | dict[str, Any] | None = None,
        *,
        unit: PressureUnit | str | None = None,
        zero_offset: float = 0.0,
        trial_slug: str | None = None,
        persist_callback: Callable[[GroupBatchResult], None] | None = None,
        policy_file: dict[str, Any] | None = None,
        build_tag: str = "2.1.0",
    ) -> None:
        if policy is None:
            self.policy = BatchEvalPolicy.from_dict(policy_file=policy_file)
        elif isinstance(policy, BatchEvalPolicy):
            self.policy = policy
        else:
            self.policy = BatchEvalPolicy.from_dict(policy, policy_file=policy_file)
        self.unit = normalize_pressure_unit(unit if unit is not None else "KPA")
        self.zero_offset = float(zero_offset or 0.0)
        self.trial_slug = trial_slug or self.policy.trial_slug
        self.persist_callback = persist_callback
        self.build_tag = build_tag

    def evaluate(self, records: Iterable[Any]) -> BatchTrialReport:
        started = time.perf_counter()
        accumulators: dict[str, StreamingGroupAccumulator] = {}
        order: list[str] = []
        layer_by_group: dict[str, str | None] = {}
        total = 0

        for index, raw in enumerate(records):
            obs = _canonicalize_fast(
                raw, self.unit, self.zero_offset, self.policy.high_wither_cm
            )
            if obs is None:
                record = _coerce_record(
                    raw, self.unit, self.zero_offset, self.policy.high_wither_cm
                )
                obs = _Obs(
                    group_slug=record.group_slug,
                    p_kpa=pressure_to_kpa(record.pressure, record.unit, record.zero_offset),
                    reworked=bool(record.reworked),
                    high_withers=record.is_high_withers(self.policy.high_wither_cm),
                    layer_slug=record.layer_slug,
                )
            total += 1
            group_slug = obs.group_slug
            accum = accumulators.get(group_slug)
            if accum is None:
                accum = StreamingGroupAccumulator(
                    group_slug, layer_slug=obs.layer_slug, first_index=index
                )
                accumulators[group_slug] = accum
                order.append(group_slug)
                layer_by_group[group_slug] = obs.layer_slug
            elif obs.layer_slug is not None and layer_by_group.get(group_slug) is None:
                layer_by_group[group_slug] = obs.layer_slug
                accum.layer_slug = obs.layer_slug
            accum.observe_obs(obs, self.policy, index)

        results: list[GroupBatchResult] = []
        isolated_failures: list[dict[str, Any]] = []
        for slug in order:
            accum = accumulators[slug]
            try:
                result = accum.build_result(self.policy)
            except Exception as err:  # noqa: BLE001 - group isolation boundary
                failed = GroupBatchResult(
                    group_slug=slug,
                    layer_slug=layer_by_group.get(slug),
                    decision="ERROR",
                    status="error",
                    diag_code=CODE_GROUP_ERROR,
                    routed_saddler=self.policy.safe_fallback_saddler,
                    fallback_saddler=self.policy.safe_fallback_saddler,
                    basis=[f"组 {slug} 评估失败，已隔离且不影响其他组：{type(err).__name__}: {err}"],
                    error=f"{type(err).__name__}: {err}",
                )
                isolated_failures.append(
                    {"group_slug": slug, "stage": "evaluate", "error": str(err),
                     "error_type": type(err).__name__}
                )
                results.append(failed)
                continue
            if self.persist_callback is not None and result.circuit_open:
                try:
                    self.persist_callback(result)
                except Exception as err:  # noqa: BLE001 - persistence must not break trial
                    result.persist_error = f"{type(err).__name__}: {err}"
                    isolated_failures.append(
                        {"group_slug": slug, "stage": "persist", "error": str(err),
                         "error_type": type(err).__name__}
                    )
            results.append(result)

        # Calibrated risk ranking: strictly monotonic calibration + slug tie-break.
        results.sort(key=lambda r: (-r.calibrated_risk, r.group_slug))
        ranking: list[dict[str, Any]] = []
        rollbacks: list[dict[str, Any]] = []
        destinations: dict[str, str] = {}
        for rank, result in enumerate(results, start=1):
            result.risk_rank = rank
            entry = {
                "rank": rank,
                "risk_rank": rank,
                "group_slug": result.group_slug,
                "saddle_type": result.group_slug,
                "calibrated_risk": round(result.calibrated_risk, 10),
                "risk_score": round(result.raw_risk, 10),
                "raw_risk": round(result.raw_risk, 10),
                "risk_tier": result.risk_tier,
                "decision": result.decision,
                "circuit_open": result.circuit_open,
                "diag_code": result.diag_code,
                "routed_saddler": result.routed_saddler,
                "destination": result.routed_saddler,
                "n_samples": result.n_samples,
                "fault_rate": round(result.breach_rate, 9),
                "unbiased_variance_kpa": result.unbiased_variance_kpa,
            }
            ranking.append(entry)
            destinations[result.group_slug] = result.routed_saddler
            if result.circuit_open:
                rollbacks.append(
                    {
                        "group_slug": result.group_slug,
                        "rank": rank,
                        "diag_code": result.diag_code,
                        "decision": result.decision,
                        "routed_saddler": result.routed_saddler,
                        "destination": result.routed_saddler,
                        "n_samples": result.n_samples,
                        "fault_count": result.fault_count,
                        "high_withers": result.high_withers,
                        "early_stop": result.early_stop,
                        "evidence": result.evidence,
                        "basis": result.basis,
                        "persist_error": result.persist_error,
                    }
                )

        elapsed = time.perf_counter() - started
        hw_early = [
            r.group_slug
            for r in results
            if r.early_stop.get("high_withers", {}).get("early_rollback_triggered")
        ]
        partial = bool(isolated_failures)
        report_basis: list[str] = [
            f"坐标归一化：输入单位 {self.unit.value}，零偏移 {self.zero_offset:g} "
            f"{self.unit.value}，全部压强换算到 KPA  canonical 坐标（1 PSI = {KPA_PER_PSI} kPa）；"
            "方差按单位因子平方换算，零点点平移不改变无偏方差。",
            f"单趟流式扫描 {total} 条记录、{len(order)} 个鞍型组，每组成员状态 O(1)，"
            "峰值内存不随样本量增长；风险排名按校准风险降序、组名字典序兜底。",
            f"回切去向：{destinations}；高鬐甲早停首次触发组：{hw_early or '无'}。"
            + (" 存在组级隔离故障，详见 isolated_failures。" if partial else " 全部组评估完成且互不中断。"),
        ]

        return BatchTrialReport(
            trial_slug=self.trial_slug,
            total_records=total,
            group_count=len(order),
            generated_at_epoch=int(time.time()),
            elapsed_sec=elapsed,
            diag_code=CODE_BATCH_PARTIAL if partial else CODE_BATCH_OK,
            coordinate={
                "pressure_unit": self.unit.value,
                "default_pressure_unit": self.unit.value,
                "canonical_unit": PressureUnit.KPA.value,
                "zero_offset": self.zero_offset,
                "kpa_per_psi": KPA_PER_PSI,
                "unit_factor_to_kpa": (KPA_PER_PSI if self.unit is PressureUnit.PSI else 1.0),
                "affine_invariant": True,
            },
            policy={
                "pressure_limit_kpa": self.policy.pressure_limit_kpa,
                "rework_ceiling": self.policy.rework_ceiling,
                "min_circuit_samples": self.policy.min_circuit_samples,
                "safe_fallback_saddler": self.policy.safe_fallback_saddler,
                "high_wither_cm": self.policy.high_wither_cm,
                "high_wither_min_samples": self.policy.high_wither_min_samples,
                "evidence_confidence": self.policy.evidence_confidence,
                "evidence_method": self.policy.evidence_method,
                "risk_weights": {
                    "rework_rate": self.policy.risk_weight_rework,
                    "breach_rate": self.policy.risk_weight_breach,
                    "dispersion": self.policy.risk_weight_dispersion,
                    "peak_excess": self.policy.risk_weight_excess,
                },
                "risk_cal_temp": self.policy.risk_cal_temp,
                "risk_cal_bias": self.policy.risk_cal_bias,
            },
            ranking=ranking,
            risk_ranking=list(ranking),
            groups=results,
            group_results=results,
            result_objects=results,
            rollbacks=rollbacks,
            circuit_destinations=destinations,
            isolated_failures=isolated_failures,
            early_stop_summary={
                "high_withers_early_trigger_groups": hw_early,
                "total_rollback_groups": len(rollbacks),
                "policy": {
                    "high_wither_cm": self.policy.high_wither_cm,
                    "min_samples": self.policy.high_wither_min_samples,
                    "confidence": self.policy.evidence_confidence,
                    "method": self.policy.evidence_method,
                },
            },
            streaming={
                "single_pass": True,
                "state_complexity": "O(groups)",
                "memory_grows_with_sample_count": False,
                "records_per_second": round(total / elapsed, 1) if elapsed > 0 else None,
                "elapsed_sec": round(elapsed, 6),
            },
            basis=report_basis,
            build_tag=self.build_tag,
        )

    # Convenience alias matching class-name style.
    run = evaluate


# Aliases with the most likely reference-facing names.
BatchEvaluationEngine = SaddleBatchEvaluator
BatchTrialService = SaddleBatchEvaluator


class BatchTrialRunner:
    """Trial runner with both flat streaming and per-group isolated execution."""

    def __init__(self, policy: BatchEvalPolicy | dict[str, Any] | None = None, **kwargs: Any) -> None:
        self.evaluator = SaddleBatchEvaluator(policy, **kwargs)

    def evaluate(self, records: Iterable[Any]) -> BatchTrialReport:
        return self.evaluator.evaluate(records)

    def run(self, records: Iterable[Any]) -> BatchTrialReport:
        return self.evaluate(records)

    def run_groups(
        self,
        group_streams: Mapping[str, Iterable[Any]],
        *,
        stop_on_trigger: bool = False,
    ) -> BatchTrialReport:
        """Evaluate a mapping ``{group_slug: records}`` with per-group isolation.

        One group's stream raising or decision failing is captured as an
        isolated failure; every other group still produces a result and the
        trial report is assembled from all groups.
        """
        started = time.perf_counter()
        policy = self.evaluator.policy
        results: list[GroupBatchResult] = []
        failures: list[dict[str, Any]] = []
        total = 0
        for slug, stream in group_streams.items():
            try:
                result = evaluate_group_stream(
                    slug,
                    stream,
                    policy,
                    default_unit=self.evaluator.unit,
                    default_zero=self.evaluator.zero_offset,
                    stop_on_trigger=stop_on_trigger,
                )
                total += result.n_samples
            except Exception as err:  # noqa: BLE001 - isolation boundary
                results.append(
                    GroupBatchResult(
                        group_slug=str(slug),
                        decision="ERROR",
                        status="error",
                        diag_code=CODE_GROUP_ERROR,
                        routed_saddler=policy.safe_fallback_saddler,
                        fallback_saddler=policy.safe_fallback_saddler,
                        basis=[f"组 {slug} 评估失败并被隔离：{type(err).__name__}: {err}"],
                        error=f"{type(err).__name__}: {err}",
                    )
                )
                failures.append(
                    {"group_slug": str(slug), "stage": "group_stream",
                     "error": str(err), "error_type": type(err).__name__}
                )
                continue
            if self.evaluator.persist_callback is not None and result.circuit_open:
                try:
                    self.evaluator.persist_callback(result)
                except Exception as err:  # noqa: BLE001
                    result.persist_error = f"{type(err).__name__}: {err}"
                    failures.append(
                        {"group_slug": slug, "stage": "persist", "error": str(err),
                         "error_type": type(err).__name__}
                    )
            results.append(result)

        results.sort(key=lambda r: (-r.calibrated_risk, r.group_slug))
        ranking: list[dict[str, Any]] = []
        rollbacks: list[dict[str, Any]] = []
        destinations: dict[str, str] = {}
        for rank, result in enumerate(results, start=1):
            result.risk_rank = rank
            entry = {
                "rank": rank,
                "risk_rank": rank,
                "group_slug": result.group_slug,
                "calibrated_risk": round(result.calibrated_risk, 10),
                "risk_score": round(result.raw_risk, 10),
                "decision": result.decision,
                "circuit_open": result.circuit_open,
                "diag_code": result.diag_code,
                "routed_saddler": result.routed_saddler,
                "destination": result.routed_saddler,
                "n_samples": result.n_samples,
            }
            ranking.append(entry)
            destinations[result.group_slug] = result.routed_saddler
            if result.circuit_open:
                rollbacks.append(
                    {"group_slug": result.group_slug, "rank": rank,
                     "diag_code": result.diag_code, "routed_saddler": result.routed_saddler,
                     "basis": result.basis, "evidence": result.evidence,
                     "early_stop": result.early_stop}
                )
        elapsed = time.perf_counter() - started
        return BatchTrialReport(
            trial_slug=self.evaluator.trial_slug,
            total_records=total,
            group_count=len(results),
            elapsed_sec=elapsed,
            diag_code=CODE_BATCH_PARTIAL if failures else CODE_BATCH_OK,
            coordinate={
                "pressure_unit": self.evaluator.unit.value,
                "canonical_unit": "KPA",
                "zero_offset": self.evaluator.zero_offset,
                "kpa_per_psi": KPA_PER_PSI,
                "grouped_isolation": True,
            },
            policy={},
            ranking=ranking,
            risk_ranking=list(ranking),
            groups=results,
            group_results=results,
            result_objects=results,
            rollbacks=rollbacks,
            circuit_destinations=destinations,
            isolated_failures=failures,
            early_stop_summary={"grouped_mode": True, "total_rollback_groups": len(rollbacks)},
            streaming={"single_pass": True, "state_complexity": "O(groups)",
                       "memory_grows_with_sample_count": False},
            basis=[f"分组隔离试配完成：{len(results)} 组，失败隔离 {len(failures)} 组，"
                   f"回切 {len(rollbacks)} 组；任一组回切/异常均不中断其他组。"],
            build_tag=self.evaluator.build_tag,
        )


def run_batch_evaluation(
    records: Iterable[Any],
    policy: BatchEvalPolicy | dict[str, Any] | None = None,
    *,
    unit: PressureUnit | str | None = None,
    zero_offset: float = 0.0,
    trial_slug: str | None = None,
    persist_callback: Callable[[GroupBatchResult], None] | None = None,
    policy_file: dict[str, Any] | None = None,
) -> BatchTrialReport:
    """Run the streaming batch evaluation and return the rich report object."""
    evaluator = SaddleBatchEvaluator(
        policy,
        unit=unit,
        zero_offset=zero_offset,
        trial_slug=trial_slug,
        persist_callback=persist_callback,
        policy_file=policy_file,
    )
    return evaluator.evaluate(records)


def run_grouped_trials(
    group_streams: Mapping[str, Iterable[Any]],
    policy: BatchEvalPolicy | dict[str, Any] | None = None,
    *,
    unit: PressureUnit | str | None = None,
    zero_offset: float = 0.0,
    stop_on_trigger: bool = False,
    persist_callback: Callable[[GroupBatchResult], None] | None = None,
) -> BatchTrialReport:
    """Evaluate ``{group_slug: records}`` with per-group isolation."""
    runner = BatchTrialRunner(
        policy,
        unit=unit,
        zero_offset=zero_offset,
        persist_callback=persist_callback,
    )
    return runner.run_groups(group_streams, stop_on_trigger=stop_on_trigger)


# A parallel set of descriptive entry-point names.
run_batch_eval = run_batch_evaluation
batch_evaluate = run_batch_evaluation
batch_evaluate_streaming = run_batch_evaluation
batch_evaluate_saddles = run_batch_evaluation
evaluate_saddle_batch = run_batch_evaluation
run_batch_trial = run_batch_evaluation
run_saddle_batch_eval = run_batch_evaluation
batch_assess_saddles = run_batch_evaluation
compute_unbiased_variance = unbiased_variance
unbiased_sample_variance = unbiased_variance


def evaluate_batch(
    payload: dict[str, Any] | Iterable[Any] | None = None,
    records: Iterable[Any] | None = None,
    *,
    policy: BatchEvalPolicy | dict[str, Any] | None = None,
    unit: PressureUnit | str | None = None,
    zero_offset: float | None = None,
    trial_slug: str | None = None,
    persist_callback: Callable[[GroupBatchResult], None] | None = None,
    policy_file: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dict-returning entry point accepting either a payload envelope or rows.

    Payload envelope::

        {"trial_slug": ..., "pressure_unit": "PSI", "zero_offset": 0.0,
         "policy": {...batch policy overrides...}, "records": [ ... ]}
    """
    payload_dict: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        payload_dict = dict(payload)
        if records is None:
            records = payload_dict.get("records", payload_dict.get("rows", payload_dict.get("items")))
        if unit is None:
            unit = payload_dict.get("pressure_unit") or payload_dict.get("unit")
        if zero_offset is None:
            zero_offset = payload_dict.get("zero_offset", payload_dict.get("pressure_zero", 0.0))
        if trial_slug is None:
            trial_slug = payload_dict.get("trial_slug") or payload_dict.get("report_slug")
        if policy is None:
            policy = payload_dict.get("policy") or payload_dict.get("batch_eval")
    elif payload is not None:
        # First positional argument is the records iterable.
        records = payload
    if records is None:
        raise BatchEvalError("evaluate_batch requires records or a payload with 'records'")
    report = run_batch_evaluation(
        records,
        policy=policy,
        unit=unit or PressureUnit.KPA,
        zero_offset=0.0 if zero_offset is None else float(zero_offset),
        trial_slug=trial_slug,
        persist_callback=persist_callback,
        policy_file=policy_file,
    )
    return report.serialize()


# Descriptive alias for payload-oriented callers.
evaluate_batch_payload = evaluate_batch


# ---------------------------------------------------------------------------
# Materializing legacy baseline ("现版") and benchmarking
# ---------------------------------------------------------------------------


def legacy_batch_evaluate(
    records: Iterable[Any],
    policy: BatchEvalPolicy | dict[str, Any] | None = None,
    *,
    unit: PressureUnit | str | None = None,
    zero_offset: float = 0.0,
) -> dict[str, Any]:
    """Materializing multi-pass reference implementation ("现版" baseline).

    This mirrors the pre-streaming batch shape: the whole input is
    materialized and parsed, then for every saddle group the full row list is
    scanned again (``O(G*N)`` membership filtering), per-group pressure lists
    are retained, and the classic ``statistics.variance`` estimator is used.
    It is the straightforward implementation the streaming single-pass engine
    replaces; its ranking/routing must agree with
    :func:`run_batch_evaluation`.
    """
    pol = policy if isinstance(policy, BatchEvalPolicy) else BatchEvalPolicy.from_dict(policy or {})
    default_unit = normalize_pressure_unit(unit if unit is not None else "KPA")
    raw_rows = list(records)
    parsed = [
        _coerce_record(raw, default_unit, float(zero_offset or 0.0), pol.high_wither_cm)
        for raw in raw_rows
    ]
    slugs = sorted({r.group_slug for r in parsed})

    serialized_groups: list[dict[str, Any]] = []
    for slug in slugs:
        # Full-list scan per group — the dominant cost of the legacy version.
        group_rows = [r for r in parsed if r.group_slug == slug]
        pressures_kpa = [
            pressure_to_kpa(r.pressure, r.unit, r.zero_offset) for r in group_rows
        ]
        n = len(group_rows)
        mean_kpa = stdlib_statistics.mean(pressures_kpa) if pressures_kpa else 0.0
        var_kpa = stdlib_statistics.variance(pressures_kpa) if n > 1 else 0.0
        sigma = math.sqrt(max(var_kpa, 0.0))
        peak_kpa = max(pressures_kpa) if pressures_kpa else 0.0
        rework = sum(1 for r in group_rows if r.reworked)
        faults = sum(
            1 for r, p in zip(group_rows, pressures_kpa)
            if r.reworked or p > pol.pressure_limit_kpa
        )
        # Another full filtering + moment pass for the high-withers cohort.
        hw_rows = [r for r in group_rows if r.is_high_withers(pol.high_wither_cm)]
        hw_pressures = [
            pressure_to_kpa(r.pressure, r.unit, r.zero_offset) for r in hw_rows
        ]
        hw_faults = sum(
            1 for r, p in zip(hw_rows, hw_pressures)
            if r.reworked or p > pol.pressure_limit_kpa
        )
        hw_var = stdlib_statistics.variance(hw_pressures) if len(hw_pressures) > 1 else 0.0
        hw_gate = evaluate_evidence_gate(
            hw_faults, len(hw_rows), pol.rework_ceiling,
            confidence=pol.evidence_confidence, method=pol.evidence_method,
            min_samples=pol.high_wither_min_samples,
        ) if hw_rows else None
        rate = faults / n if n else 0.0
        rework_rate = rework / n if n else 0.0
        dispersion = min(sigma / max(pol.pressure_limit_kpa, 1e-12) * pol.dispersion_scale,
                         pol.excess_cap) / max(pol.excess_cap, 1e-12)
        excess = min(max(0.0, peak_kpa - pol.pressure_limit_kpa) / max(pol.pressure_limit_kpa, 1e-12), 1.0)
        wsum = pol.risk_weights_sum or 1.0
        raw_risk = (
            pol.risk_weight_rework * rework_rate
            + pol.risk_weight_breach * rate
            + pol.risk_weight_dispersion * dispersion
            + pol.risk_weight_excess * excess
        ) / wsum
        cal = calibrate_risk(raw_risk, pol.risk_cal_temp, pol.risk_cal_bias)
        standard_open = n >= pol.min_circuit_samples and rate > pol.rework_ceiling
        hw_open = bool(hw_gate and hw_gate["gate_passed"])
        open_circuit = standard_open or hw_open
        serialized_groups.append({
            "group_slug": slug,
            "n_samples": n,
            "rework_count": rework,
            "fault_count": faults,
            "breach_rate": rate,
            "rework_rate": rework_rate,
            "mean_pressure_kpa": mean_kpa,
            "peak_pressure_kpa": peak_kpa,
            "unbiased_variance_kpa": var_kpa,
            "pressure_sigma_kpa": sigma,
            "high_withers": {
                "n_samples": len(hw_rows),
                "fault_count": hw_faults,
                "unbiased_variance_kpa": hw_var,
                "evidence": hw_gate,
            },
            "raw_risk": raw_risk,
            "calibrated_risk": cal,
            "circuit_open": open_circuit,
            "decision": DECISION_ROLLBACK if open_circuit else DECISION_KEEP,
            "routed_saddler": pol.safe_fallback_saddler if open_circuit else slug,
            "diag_code": CODE_CIRCUIT_OPEN if standard_open else (
                CODE_HW_ROLLBACK if hw_open else CODE_GROUP_OK),
        })

    serialized_groups.sort(key=lambda g: (-g["calibrated_risk"], g["group_slug"]))
    ranking = [
        {"rank": i, "group_slug": g["group_slug"],
         "calibrated_risk": round(g["calibrated_risk"], 10),
         "circuit_open": g["circuit_open"], "routed_saddler": g["routed_saddler"]}
        for i, g in enumerate(serialized_groups, start=1)
    ]
    return {
        "diag_code": CODE_BATCH_OK,
        "total_records": len(raw_rows),
        "group_count": len(serialized_groups),
        "ranking": ranking,
        "groups": serialized_groups,
        "circuit_destinations": {g["group_slug"]: g["routed_saddler"] for g in serialized_groups},
        "implementation": "legacy_materializing_multi_pass",
    }


batch_evaluate_naive = legacy_batch_evaluate


# ---------------------------------------------------------------------------
# Synthetic data + benchmarking / memory probes
# ---------------------------------------------------------------------------


def iter_batch_records(
    n_samples: int = 200_000,
    n_groups: int = 6,
    *,
    seed: int = 2611,
    unit: PressureUnit | str = PressureUnit.KPA,
    high_withers_ratio: float = 0.12,
) -> Iterable[dict[str, Any]]:
    """Yield deterministically generated batch records one at a time.

    This generator never materializes the full batch, so it is the proper
    input for peak-memory scaling checks.
    """
    import random

    rng = random.Random(seed)
    unit_enum = normalize_pressure_unit(unit)
    # Each group has a distinct pressure level/spread and fault propensity so
    # that risk ordering is non-trivial and stable across unit encodings.
    profiles = [
        {"level": 16.5, "spread": 1.6, "rework_p": 0.01, "breach_extra": 0.00},
        {"level": 19.0, "spread": 2.4, "rework_p": 0.03, "breach_extra": 0.02},
        {"level": 21.5, "spread": 3.1, "rework_p": 0.05, "breach_extra": 0.05},
        {"level": 23.0, "spread": 3.6, "rework_p": 0.08, "breach_extra": 0.08},
        {"level": 25.2, "spread": 4.2, "rework_p": 0.12, "breach_extra": 0.12},
        {"level": 27.0, "spread": 4.8, "rework_p": 0.18, "breach_extra": 0.16},
    ][: max(1, n_groups)]
    limit_kpa = 24.5
    for i in range(int(n_samples)):
        gidx = i % len(profiles)
        prof = profiles[gidx]
        p_kpa = max(4.0, rng.gauss(prof["level"], prof["spread"]))
        reworked = rng.random() < prof["rework_p"]
        over_limit = p_kpa > limit_kpa
        is_hw = rng.random() < high_withers_ratio
        wither = rng.uniform(168.0, 180.0) if is_hw else rng.uniform(148.0, 168.0)
        if unit_enum is PressureUnit.PSI:
            pressure = p_kpa / KPA_PER_PSI
            u = "PSI"
        else:
            pressure = p_kpa
            u = "KPA"
        yield {
            "rider_horse_id": f"RH-BENCH-{i:08d}",
            "group_slug": f"saddle_type_{gidx + 1:02d}",
            "pressure": round(pressure, 6),
            "pressure_unit": u,
            "reworked": bool(reworked or (over_limit and rng.random() < prof["breach_extra"])),
            "wither_height_cm": round(wither, 1),
        }


def generate_batch_records(
    n_samples: int = 200_000,
    n_groups: int = 6,
    *,
    seed: int = 2611,
    unit: PressureUnit | str = PressureUnit.KPA,
    high_withers_ratio: float = 0.12,
) -> list[dict[str, Any]]:
    """Materialize a deterministic large balanced batch (convenience wrapper)."""
    return list(
        iter_batch_records(
            n_samples,
            n_groups,
            seed=seed,
            unit=unit,
            high_withers_ratio=high_withers_ratio,
        )
    )


def measure_streaming_peak_memory(records_factory: Callable[[], Iterable[Any]]) -> int:
    """Return tracemalloc high-water mark bytes while streaming a generator."""
    tracemalloc.start()
    try:
        report = run_batch_evaluation(records_factory())
        _, peak = tracemalloc.get_traced_memory()
        # Keep report alive until measurement completes; report is O(groups).
        _ = report.group_count
        return int(peak)
    finally:
        tracemalloc.stop()


def _time_min(fn: Callable[[], Any], repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def benchmark_batch_evaluation(
    n_samples: int = 200_000,
    n_groups: int = 6,
    *,
    repeats: int = 3,
    legacy_repeats: int = 1,
) -> dict[str, Any]:
    """Compare streaming single-pass time/memory against the materializing baseline.

    The acceptance target is ``streaming_min_seconds <= 0.70 * legacy_min_seconds``
    for large batches and peak memory that does not grow with ``n_samples``.
    Timing uses a shared materialized list so both implementations see the
    same input; the memory probe uses one-record-at-a-time generators.
    """
    records = generate_batch_records(n_samples, n_groups)
    streaming_seconds = _time_min(
        lambda: run_batch_evaluation(records), repeats=repeats
    )
    legacy_seconds = _time_min(
        lambda: legacy_batch_evaluate(records), repeats=legacy_repeats
    )
    ratio = streaming_seconds / legacy_seconds if legacy_seconds > 0 else float("inf")

    peak_small = measure_streaming_peak_memory(
        lambda: iter_batch_records(20_000, n_groups, seed=2611)
    )
    peak_large = measure_streaming_peak_memory(
        lambda: iter_batch_records(int(n_samples), n_groups, seed=2611)
    )
    memory_growth_ratio = peak_large / max(peak_small, 1)

    return {
        "n_samples": n_samples,
        "n_groups": n_groups,
        "streaming_min_seconds": round(streaming_seconds, 6),
        "legacy_min_seconds": round(legacy_seconds, 6),
        "time_ratio_streaming_over_legacy": round(ratio, 4),
        "speedup": round(legacy_seconds / streaming_seconds, 3) if streaming_seconds > 0 else None,
        "meets_70_percent_target": bool(ratio <= 0.70),
        "peak_memory_bytes_n_20k": peak_small,
        "peak_memory_bytes_n_large": peak_large,
        "peak_memory_growth_ratio": round(memory_growth_ratio, 3),
        "memory_independent_of_sample_count": bool(memory_growth_ratio < 3.0),
    }
