"""Pressure unit systems and affine coordinate normalization for batch evaluation.

The batch evaluator historically accepted readings in kilopascals (kPa).  When the
ingest path switched to pounds-force per square inch (PSI) the same physical
telemetry was numerically rescaled, and any downstream score that mixed raw
pressure magnitudes with kPa-tuned thresholds/coefficients silently changed
the saddle-type risk order.

Every pressure quantity entering the risk model is therefore canonicalized to
kPa coordinates first:

    p_kpa = (raw_reading - zero_offset) * kpa_scale(unit)

Variance is a quadratic quantity:

    var_kpa = var_raw * kpa_scale(unit) ** 2

A pure zero-point reset is a translation and leaves variance (and every
centered statistic) unchanged.  The helpers in this module are the single
source of truth for those affine transforms so that unit switches and sensor
zero resets cannot flip rankings or circuit destinations.
"""

from __future__ import annotations

import math
from enum import Enum

#: 1 pound-force per square inch = 6894.757293168 Pa = 6.894757293168 kPa.
KPA_PER_PSI: float = 6.894757293168

#: 1 kPa expressed in PSI.
PSI_PER_KPA: float = 1.0 / KPA_PER_PSI  # ≈ 0.14503773773020922

#: Directional aliases for the conversion constants.
PSI_TO_KPA: float = KPA_PER_PSI
KPA_TO_PSI: float = PSI_PER_KPA

#: Canonical reference unit used by all policy thresholds and risk weights.
CANONICAL_PRESSURE_UNIT: str = "KPA"


class PressureUnit(str, Enum):
    """Supported pressure measurement units."""

    KPA = "KPA"
    PSI = "PSI"

    @classmethod
    def coerce(cls, value: "PressureUnit | str | None") -> "PressureUnit":
        return normalize_pressure_unit(value)


_UNIT_ALIASES: dict[str, PressureUnit] = {
    "kpa": PressureUnit.KPA,
    "kilopascal": PressureUnit.KPA,
    "kilopascals": PressureUnit.KPA,
    "kpa pressure": PressureUnit.KPA,
    "psi": PressureUnit.PSI,
    "lbf/in2": PressureUnit.PSI,
    "lbf/in^2": PressureUnit.PSI,
    "lbf/in2 ": PressureUnit.PSI,
    "lb/in2": PressureUnit.PSI,
    "lb/in^2": PressureUnit.PSI,
    "pound/in2": PressureUnit.PSI,
    "pounds/in2": PressureUnit.PSI,
    "poundpersquareinch": PressureUnit.PSI,
    "pounds persquare inch": PressureUnit.PSI,
    "pounds per square inch": PressureUnit.PSI,
    "psi pressure": PressureUnit.PSI,
}


def _normalize_unit_key(unit: object) -> str:
    text = str(unit).strip().lower()
    # Drop whitespace/underscores and unify superscript / caret exponent forms.
    for ch in (" ", "_", "²"):
        text = text.replace(ch, "2" if ch == "²" else "")
    text = text.replace("^", "")
    return text


def normalize_pressure_unit(unit: "PressureUnit | str | None") -> PressureUnit:
    """Coerce a unit label (``"kPa"``, ``"psi"``, ``"lbf/in²"``, ...) to enum."""
    if unit is None or unit == "":
        return PressureUnit.KPA
    if isinstance(unit, PressureUnit):
        return unit
    if isinstance(unit, str) and unit.upper() in (PressureUnit.KPA.value, PressureUnit.PSI.value):
        return PressureUnit(unit.upper())
    key = _normalize_unit_key(unit)
    if key in _UNIT_ALIASES:
        return _UNIT_ALIASES[key]
    # Suffix-style keys such as "peak_wither_psi" / "peak_wither_kpa".
    if key.endswith("psi"):
        return PressureUnit.PSI
    if key.endswith("kpa"):
        return PressureUnit.KPA
    raise ValueError(f"Unsupported pressure unit: {unit!r} (expected KPA or PSI)")


def kpa_scale(unit: "PressureUnit | str | None") -> float:
    """Multiplier converting one raw unit of pressure to kPa."""
    return KPA_PER_PSI if normalize_pressure_unit(unit) is PressureUnit.PSI else 1.0


def pressure_to_kpa(
    reading: float,
    unit: "PressureUnit | str | None" = PressureUnit.KPA,
    zero_offset: float = 0.0,
) -> float:
    """Convert a raw reading to canonical kPa, removing the zero-point offset."""
    value = float(reading)
    zero = float(zero_offset or 0.0)
    return (value - zero) * kpa_scale(unit)


def kpa_to_pressure(
    kpa_value: float,
    unit: "PressureUnit | str | None" = PressureUnit.KPA,
) -> float:
    """Convert a canonical kPa value into the requested display/raw unit."""
    return float(kpa_value) / kpa_scale(unit)


def psi_to_kpa(value: float) -> float:
    """Convenience conversion of a PSI scalar to kPa."""
    return float(value) * KPA_PER_PSI


def kpa_to_psi(value: float) -> float:
    """Convenience conversion of a kPa scalar to PSI."""
    return float(value) / KPA_PER_PSI


def convert_pressure(
    value: float,
    src_unit: "PressureUnit | str",
    dst_unit: "PressureUnit | str",
) -> float:
    """Convert a pressure scalar between two units."""
    src = normalize_pressure_unit(src_unit)
    dst = normalize_pressure_unit(dst_unit)
    return float(value) * (kpa_scale(src) / kpa_scale(dst))


def convert_variance(
    variance: float,
    src_unit: "PressureUnit | str",
    dst_unit: "PressureUnit | str",
) -> float:
    """Convert a variance (unit squared) between pressure units.

    Variance scales with the square of the linear unit factor, e.g.
    ``var_kpa = var_psi * KPA_PER_PSI**2``.
    """
    src = normalize_pressure_unit(src_unit)
    dst = normalize_pressure_unit(dst_unit)
    factor = kpa_scale(src) / kpa_scale(dst)
    return float(variance) * factor * factor


def convert_std(
    std: float,
    src_unit: "PressureUnit | str",
    dst_unit: "PressureUnit | str",
) -> float:
    """Convert a standard deviation between pressure units (linear scaling)."""
    return convert_pressure(std, src_unit, dst_unit)


def variance_to_kpa(variance: float, unit: "PressureUnit | str") -> float:
    """Express a raw-unit variance in canonical ``kPa**2`` coordinates."""
    return convert_variance(variance, unit, PressureUnit.KPA)


def limit_in_unit(limit_kpa: float, unit: "PressureUnit | str") -> float:
    """Express a kPa policy limit in the target raw unit (e.g. PSI)."""
    return kpa_to_pressure(float(limit_kpa), unit)


def assert_variance_roundtrip(
    kpa_values,
    psi_values=None,
    *,
    places: int = 9,
) -> tuple[float, float, float]:
    """Debug/verification helper: variance(kPa) == variance(PSI) converted back.

    Returns ``(var_kpa_direct, var_psi_raw, var_kpa_roundtrip)``.  Uses a
    numerically stable Welford estimator so large zero offsets do not cancel.
    """
    from .statistics import unbiased_variance

    kpa_list = [float(v) for v in kpa_values]
    var_kpa = unbiased_variance(kpa_list)
    if psi_values is None:
        psi_list = [v / KPA_PER_PSI for v in kpa_list]
    else:
        psi_list = [float(v) for v in psi_values]
    var_psi = unbiased_variance(psi_list)
    var_back = variance_to_kpa(var_psi, PressureUnit.PSI)
    if not math.isfinite(var_back):
        raise AssertionError("non-finite round-tripped variance")
    if abs(var_back - var_kpa) > 10 ** (-places) * max(1.0, abs(var_kpa)):
        raise AssertionError(
            f"variance round-trip mismatch: {var_kpa!r} vs {var_back!r} (psi var {var_psi!r})"
        )
    return var_kpa, var_psi, var_back
