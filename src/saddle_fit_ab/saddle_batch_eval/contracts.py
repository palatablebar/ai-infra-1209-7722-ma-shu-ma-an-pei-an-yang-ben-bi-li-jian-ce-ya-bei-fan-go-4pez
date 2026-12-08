"""Contracts for unit-invariant saddle batch evaluation and rollback reports."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .units import (
    KPA_PER_PSI,
    PressureUnit,
    normalize_pressure_unit,
)


class BatchEvalError(ValueError):
    """Raised when a batch payload or policy is malformed."""


# Diagnostic / decision codes (stable string vocabulary shared with callers).
CODE_BATCH_OK = "BATCH_EVAL_OK"
CODE_BATCH_PARTIAL = "BATCH_EVAL_PARTIAL_FAILURE"
CODE_GROUP_OK = "OK"
CODE_CIRCUIT_OPEN = "REWORK_CIRCUIT_OPEN"
CODE_WARMUP = "CIRCUIT_WARMUP_LOW_N"
CODE_HW_WARMUP = "HIGH_WITHER_WARMUP_LOW_N"
CODE_HW_INSUFFICIENT = "HIGH_WITHER_EVIDENCE_INSUFFICIENT"
CODE_HW_ROLLBACK = "HIGH_WITHER_EVIDENCE_ROLLBACK"
CODE_GROUP_ERROR = "BATCH_GROUP_EVAL_ERROR"

DECISION_KEEP = "KEEP"
DECISION_ROLLBACK = "ROLLBACK"
DECISION_HOLD = "HOLD_INSUFFICIENT_EVIDENCE"
DECISION_ERROR = "ERROR"

# Accepted aliases for the group/saddle identity field.
GROUP_KEY_ALIASES = (
    "group_slug",
    "saddle_type",
    "saddle_slug",
    "saddle_model",
    "saddle_kind",
    "group",
    "group_id",
    "arm",
    "saddle_arm",
    "primary_arm",
)

# Accepted aliases for the raw peak-pressure field (generic unit governed by
# ``pressure_unit`` / payload ``unit``).
PRESSURE_KEY_ALIASES = (
    "pressure",
    "peak_pressure",
    "peak_wither_pressure",
    "peak_wither",
    "peak_pressure_value",
    "pressure_value",
    "reading",
    "peak",
)

HORSE_ID_ALIASES = ("rider_horse_id", "horse_id", "horse_slug", "id")
REWORK_ALIASES = ("reworked", "is_reworked", "rework", "has_rework", "rework_flag")
WITHER_ALIASES = ("wither_height_cm", "wither_height", "withers_height_cm", "withers_height")
HW_FLAG_ALIASES = ("high_withers", "is_high_withers", "high_wither", "high_withers_horse")
UNIT_ALIASES = ("pressure_unit", "unit", "pressure_units", "unit_name")
ZERO_ALIASES = ("pressure_zero", "zero_offset", "zero_point", "pressure_zero_offset", "zero")
LAYER_ALIASES = ("layer_slug", "layer")


def _first_present(raw: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in raw and raw[key] is not None:
            return raw[key]
    return None


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in ("1", "true", "yes", "y", "t", "reworked")


@dataclass(frozen=True)
class BatchRecord:
    """One telemetry/fitting row belonging to a saddle-type trial group."""

    group_slug: str
    pressure: float
    unit: PressureUnit = PressureUnit.KPA
    zero_offset: float = 0.0
    reworked: bool = False
    wither_height_cm: float | None = None
    high_withers: bool | None = None
    rider_horse_id: str = ""
    layer_slug: str | None = None

    def is_high_withers(self, high_wither_cm: float = 168.0) -> bool:
        """Whether this record belongs to the high-withers cohort."""
        if self.high_withers is not None:
            return bool(self.high_withers)
        if self.wither_height_cm is None:
            return False
        return float(self.wither_height_cm) >= float(high_wither_cm)

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        *,
        default_unit: PressureUnit | str = PressureUnit.KPA,
        default_zero: float = 0.0,
        high_wither_cm: float = 168.0,
    ) -> "BatchRecord":
        if not isinstance(raw, dict):
            raise BatchEvalError(f"Batch record must be an object, got {type(raw).__name__}")

        group = _first_present(raw, GROUP_KEY_ALIASES)
        if group is None or str(group).strip() == "":
            raise BatchEvalError("Batch record missing saddle group identity "
                                 f"(expected one of {GROUP_KEY_ALIASES})")
        group_slug = str(group).strip()

        # Unit resolution: explicit per-record unit wins; key suffix
        # (peak_wither_psi / peak_wither_kpa) implies the unit; payload default last.
        unit_value = _first_present(raw, UNIT_ALIASES)
        pressure_key_used = None
        pressure_value = None
        for key in PRESSURE_KEY_ALIASES:
            if key in raw and raw[key] is not None:
                pressure_key_used = key
                pressure_value = raw[key]
                break
        if pressure_value is None:
            # Existing contract field from ReworkTelemetryRecord.
            for suffix_key, implied in (
                ("peak_wither_kpa", PressureUnit.KPA),
                ("peak_pressure_kpa", PressureUnit.KPA),
                ("pressure_kpa", PressureUnit.KPA),
                ("peak_wither_psi", PressureUnit.PSI),
                ("peak_pressure_psi", PressureUnit.PSI),
                ("pressure_psi", PressureUnit.PSI),
            ):
                if suffix_key in raw and raw[suffix_key] is not None:
                    pressure_key_used = suffix_key
                    pressure_value = raw[suffix_key]
                    if unit_value is None:
                        unit_value = implied.value
                    break
        if pressure_value is None:
            raise BatchEvalError(f"Record for group {group_slug!r} missing pressure reading")

        if unit_value is None and pressure_key_used and pressure_key_used.lower().endswith("_psi"):
            unit = PressureUnit.PSI
        elif unit_value is None and pressure_key_used and pressure_key_used.lower().endswith("_kpa"):
            unit = PressureUnit.KPA
        else:
            unit = normalize_pressure_unit(unit_value if unit_value is not None else default_unit)

        zero_value = _first_present(raw, ZERO_ALIASES)
        zero_offset = float(zero_value if zero_value is not None else default_zero)

        wither_raw = _first_present(raw, WITHER_ALIASES)
        wither = float(wither_raw) if wither_raw is not None else None
        hw_raw = _first_present(raw, HW_FLAG_ALIASES)
        hw_flag = _truthy(hw_raw) if hw_raw is not None else None
        if hw_flag is None and wither is not None:
            hw_flag = wither >= float(high_wither_cm)

        horse_id = _first_present(raw, HORSE_ID_ALIASES) or ""
        layer = _first_present(raw, LAYER_ALIASES)

        try:
            pressure = float(pressure_value)
        except (TypeError, ValueError) as err:
            raise BatchEvalError(f"Non-numeric pressure for group {group_slug!r}: "
                                 f"{pressure_value!r}") from err
        if not math.isfinite(pressure):
            raise BatchEvalError(f"Non-finite pressure for group {group_slug!r}: {pressure_value!r}")

        return cls(
            group_slug=group_slug,
            pressure=pressure,
            unit=unit,
            zero_offset=zero_offset,
            reworked=_truthy(_first_present(raw, REWORK_ALIASES)),
            wither_height_cm=wither,
            high_withers=hw_flag,
            rider_horse_id=str(horse_id),
            layer_slug=str(layer) if layer is not None else None,
        )


@dataclass(frozen=True)
class BatchEvalPolicy:
    """Tunable risk weights, guard rails, and small-cohort early-stop policy."""

    pressure_limit_kpa: float = 24.5
    rework_ceiling: float = 0.08
    min_circuit_samples: int = 10
    safe_fallback_saddler: str = "master_wool_flock_baseline"
    high_wither_cm: float = 168.0
    high_wither_min_samples: int = 5
    evidence_confidence: float = 0.95
    evidence_method: str = "clopper_pearson"
    risk_weight_rework: float = 0.40
    risk_weight_breach: float = 0.30
    risk_weight_dispersion: float = 0.20
    risk_weight_excess: float = 0.10
    dispersion_scale: float = 1.0
    excess_cap: float = 2.0
    risk_cal_temp: float = 1.0
    risk_cal_bias: float = 0.0
    critical_pressure_kpa: float = 30.0
    checkpoint_every: int = 1
    trial_slug: str = "saddle_batch_trial"

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any] | None = None,
        *,
        policy_file: dict[str, Any] | None = None,
    ) -> "BatchEvalPolicy":
        """Build a policy from a batch section and/or the global policy JSON."""
        merged: dict[str, Any] = {}
        global_policy = dict(policy_file or {})
        section = dict((global_policy.get("batch_eval") or {}))
        if raw:
            # Explicit overrides may be flat or nested under "batch_eval" /
            # "policy" (the HTTP/CLI envelope uses "policy").
            nested = raw.get("batch_eval")
            if not isinstance(nested, dict) and isinstance(raw.get("policy"), dict):
                nested = raw["policy"]
            if isinstance(nested, dict):
                section.update(nested)
            merged.update(
                {k: v for k, v in raw.items() if k not in ("batch_eval", "policy")}
            )
        merged.update(section)

        def pick(key: str, global_key: str | None = None, default: Any = None) -> Any:
            if key in merged and merged[key] is not None:
                return merged[key]
            gk = global_key or key
            if gk in global_policy and global_policy[gk] is not None:
                return global_policy[gk]
            return default

        weights = merged.get("risk_weights") or {}
        return cls(
            pressure_limit_kpa=float(
                pick("pressure_limit_kpa", "peak_wither_kpa_limit", 24.5)
            ),
            rework_ceiling=float(pick("rework_ceiling", "rework_rate_ceiling", 0.08)),
            min_circuit_samples=int(pick("min_circuit_samples", "min_circuit_sample_size", 10)),
            safe_fallback_saddler=str(
                pick("safe_fallback_saddler", "safe_fallback_saddler",
                     "master_wool_flock_baseline")
            ),
            high_wither_cm=float(pick("high_wither_cm", None, 168.0)),
            high_wither_min_samples=int(pick("high_wither_min_samples", None, 5)),
            evidence_confidence=float(pick("evidence_confidence", None, 0.95)),
            evidence_method=str(pick("evidence_method", None, "clopper_pearson")),
            risk_weight_rework=float(weights.get("rework_rate", pick("risk_weight_rework", None, 0.40))),
            risk_weight_breach=float(weights.get("breach_rate", pick("risk_weight_breach", None, 0.30))),
            risk_weight_dispersion=float(
                weights.get("dispersion", pick("risk_weight_dispersion", None, 0.20))
            ),
            risk_weight_excess=float(weights.get("peak_excess", pick("risk_weight_excess", None, 0.10))),
            dispersion_scale=float(pick("dispersion_scale", None, 1.0)),
            excess_cap=float(pick("excess_cap", None, 2.0)),
            risk_cal_temp=float(pick("risk_cal_temp", None, 1.0)),
            risk_cal_bias=float(pick("risk_cal_bias", None, 0.0)),
            critical_pressure_kpa=float(pick("critical_pressure_kpa", None, 30.0)),
            checkpoint_every=int(pick("checkpoint_every", None, 1)),
            trial_slug=str(pick("trial_slug", None, "saddle_batch_trial")),
        )

    @property
    def risk_weights_sum(self) -> float:
        return (
            self.risk_weight_rework
            + self.risk_weight_breach
            + self.risk_weight_dispersion
            + self.risk_weight_excess
        )


@dataclass
class GroupBatchResult:
    """Per-saddle-type aggregated metrics, risk rank, and rollback destination."""

    group_slug: str
    n_samples: int = 0
    rework_count: int = 0
    fault_count: int = 0
    invalid_count: int = 0
    breach_rate: float = 0.0
    rework_rate: float = 0.0
    mean_pressure_kpa: float = 0.0
    peak_pressure_kpa: float = 0.0
    unbiased_variance_kpa: float = 0.0
    pressure_sigma_kpa: float = 0.0
    high_withers: dict[str, Any] = field(default_factory=dict)
    raw_risk: float = 0.0
    calibrated_risk: float = 0.0
    risk_rank: int = 0
    risk_tier: str = "LOW"
    decision: str = DECISION_KEEP
    circuit_open: bool = False
    diag_code: str = CODE_GROUP_OK
    routed_saddler: str = ""
    fallback_saddler: str = ""
    layer_slug: str | None = None
    early_stop: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    basis: list[str] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None
    persist_error: str | None = None

    def serialize(self) -> dict[str, Any]:
        return {
            "group_slug": self.group_slug,
            "saddle_type": self.group_slug,
            "arm": self.group_slug,
            "layer_slug": self.layer_slug,
            "n_samples": self.n_samples,
            "sample_count": self.n_samples,
            "rework_count": self.rework_count,
            "fault_count": self.fault_count,
            "breached_count": self.fault_count,
            "invalid_count": self.invalid_count,
            "breach_rate": round(self.breach_rate, 9),
            "fault_rate": round(self.breach_rate, 9),
            "rework_rate": round(self.rework_rate, 9),
            "mean_pressure_kpa": self.mean_pressure_kpa,
            "mean_wither_kpa": self.mean_pressure_kpa,
            "peak_pressure_kpa": self.peak_pressure_kpa,
            "unbiased_variance_kpa": self.unbiased_variance_kpa,
            "variance_kpa2": self.unbiased_variance_kpa,
            "pressure_sigma_kpa": self.pressure_sigma_kpa,
            "wither_kpa_sigma": self.pressure_sigma_kpa,
            "high_withers": self.high_withers,
            "raw_risk": round(self.raw_risk, 10),
            "risk_score": round(self.raw_risk, 10),
            "calibrated_risk": round(self.calibrated_risk, 10),
            "calibrated_risk_score": round(self.calibrated_risk, 10),
            "risk_rank": self.risk_rank,
            "rank": self.risk_rank,
            "risk_tier": self.risk_tier,
            "decision": self.decision,
            "rollback_decision": self.decision,
            "circuit_open": self.circuit_open,
            "rollback": self.circuit_open,
            "diag_code": self.diag_code,
            "routed_saddler": self.routed_saddler,
            "destination": self.routed_saddler,
            "fallback_saddler": self.fallback_saddler,
            "early_stop": self.early_stop,
            "evidence": self.evidence,
            "decision_basis": list(self.basis),
            "basis": list(self.basis),
            "status": self.status,
            "error": self.error,
            "persist_error": self.persist_error,
        }


@dataclass
class BatchTrialReport:
    """Full batch trial evaluation report with ranking and routing outcomes."""

    trial_slug: str
    total_records: int
    group_count: int
    generated_at_epoch: int | None = None
    elapsed_sec: float = 0.0
    diag_code: str = CODE_BATCH_OK
    coordinate: dict[str, Any] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    ranking: list[dict[str, Any]] = field(default_factory=list)
    risk_ranking: list[dict[str, Any]] = field(default_factory=list)
    groups: list[Any] = field(default_factory=list)
    group_results: list[Any] = field(default_factory=list)
    result_objects: list["GroupBatchResult"] = field(default_factory=list)
    rollbacks: list[dict[str, Any]] = field(default_factory=list)
    circuit_destinations: dict[str, str] = field(default_factory=dict)
    isolated_failures: list[dict[str, Any]] = field(default_factory=list)
    early_stop_summary: dict[str, Any] = field(default_factory=dict)
    streaming: dict[str, Any] = field(default_factory=dict)
    basis: list[str] = field(default_factory=list)
    build_tag: str = "2.1.0"

    def _group_dicts(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in self.groups:
            if hasattr(item, "serialize"):
                out.append(item.serialize())
            elif isinstance(item, dict):
                out.append(dict(item))
            else:
                out.append(dict(vars(item)))
        return out

    def serialize(self) -> dict[str, Any]:
        ranking_entries = [dict(item) for item in self.ranking]
        group_dicts = self._group_dicts()
        return {
            "trial_slug": self.trial_slug,
            "report_slug": self.trial_slug,
            "build_tag": self.build_tag,
            "generated_at_epoch": self.generated_at_epoch,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "diag_code": self.diag_code,
            "coordinate": dict(self.coordinate),
            "unit": self.coordinate.get("pressure_unit", PressureUnit.KPA.value),
            "pressure_unit": self.coordinate.get("pressure_unit", PressureUnit.KPA.value),
            "zero_offset": self.coordinate.get("zero_offset", 0.0),
            "canonical_unit": self.coordinate.get("canonical_unit", "KPA"),
            "kpa_per_psi": KPA_PER_PSI,
            "policy": dict(self.policy),
            "total_records": self.total_records,
            "sample_total": self.total_records,
            "group_count": self.group_count,
            "ranking": ranking_entries,
            "risk_ranking": ranking_entries,
            "ranked_saddle_types": ranking_entries,
            "groups": group_dicts,
            "group_results": group_dicts,
            "saddle_results": group_dicts,
            "rollbacks": [dict(r) for r in self.rollbacks],
            "rollback_groups": [dict(r) for r in self.rollbacks],
            "circuit_destinations": dict(self.circuit_destinations),
            "routes": dict(self.circuit_destinations),
            "isolated_failures": [dict(f) for f in self.isolated_failures],
            "group_failures": [dict(f) for f in self.isolated_failures],
            "early_stop_summary": dict(self.early_stop_summary),
            "streaming": dict(self.streaming),
            "decision_basis": list(self.basis),
            "basis": list(self.basis),
        }

    # Dict-style compatibility so callers may treat the report like the
    # serialized payload (``report["ranking"]`` / ``report.get("diag_code")``).
    def __getitem__(self, key: str) -> Any:
        return self.serialize()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.serialize().get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self.serialize()
