"""Pressure/rework guardrail evaluation and CAS-protected circuit breaker."""

from __future__ import annotations

import math
import time
from typing import Iterable

from saddle_fit_ab.tack_catalog import TackSqliteRepo
from saddle_fit_ab.withers_srm_watchdog.service import summarize_pressure_moments

from .contracts import (
    ReworkCircuitVerdict,
    ReworkTelemetryRecord,
    StaleCircuitVersionError,
)


def compute_rework_metrics(
    records: Iterable[ReworkTelemetryRecord],
    kpa_limit: float = 24.5,
    moment_eps: float = 1e-9,
) -> tuple[int, int, float, float, float]:
    """Compute pressure/rework breach count and anchor-shifted mean/sigma kPa."""
    items = list(records)
    if not items:
        return 0, 0, 0.0, 0.0, 0.0
    faults = 0
    kpa_vals: list[float] = []
    for rec in items:
        if not math.isfinite(rec.peak_wither_kpa) or rec.peak_wither_kpa < 0.0:
            faults += 1
            continue
        kpa_vals.append(rec.peak_wither_kpa)
        if rec.reworked or rec.peak_wither_kpa > kpa_limit:
            faults += 1
    total = len(items)
    ratio = faults / total
    if not kpa_vals:
        return total, faults, ratio, 0.0, 0.0
    moments = summarize_pressure_moments(kpa_vals, moment_eps=moment_eps)
    return total, faults, ratio, moments.sample_mean, math.sqrt(moments.unbiased_variance)


class PressureReworkBreaker:
    """Evaluates saddle rework telemetry, trips circuit with CAS, and invalidates on cfg_sha256."""

    def __init__(
        self,
        repo: TackSqliteRepo,
        kpa_limit: float = 24.5,
        rework_ceiling: float = 0.08,
        min_samples: int = 10,
        safe_fallback_saddler: str = "master_wool_flock_baseline",
    ) -> None:
        self.repo = repo
        self.kpa_limit = float(kpa_limit)
        self.rework_ceiling = float(rework_ceiling)
        self.min_samples = int(min_samples)
        self.safe_fallback_saddler = safe_fallback_saddler
        self._memo_sha: str | None = None
        self._memo_verdicts: dict[str, ReworkCircuitVerdict] = {}

    def sync_cfg_sha(self, live_cfg_sha: str) -> bool:
        if self._memo_sha is not None and self._memo_sha != live_cfg_sha:
            self._memo_verdicts.clear()
            self._memo_sha = live_cfg_sha
            return True
        self._memo_sha = live_cfg_sha
        return False

    def inspect_and_trip(
        self,
        layer_slug: str,
        arm: str,
        records: Iterable[ReworkTelemetryRecord],
        cfg_sha256: str,
        prior_seq: int | None = None,
        epoch_sec: int | None = None,
    ) -> ReworkCircuitVerdict:
        """Evaluate arm rework telemetry and persist circuit state via version_seq CAS."""
        self.sync_cfg_sha(cfg_sha256)
        arm_records = [r for r in records if r.arm == arm]
        total, faults, ratio, mean_kpa, sigma_kpa = compute_rework_metrics(
            arm_records,
            kpa_limit=self.kpa_limit,
        )
        current_state = self.repo.load_circuit(layer_slug)
        live_seq = int(current_state["version_seq"]) if current_state is not None else 0
        if prior_seq is not None and prior_seq != live_seq:
            raise StaleCircuitVersionError(
                f"Circuit {layer_slug} stale prior_seq={prior_seq}, live={live_seq}"
            )

        open_circuit = total >= self.min_samples and ratio > self.rework_ceiling
        diag = (
            "REWORK_CIRCUIT_OPEN"
            if open_circuit
            else ("CIRCUIT_WARMUP_LOW_N" if total < self.min_samples else "OK")
        )
        routed_saddler = self.safe_fallback_saddler if open_circuit else arm
        next_seq = live_seq + 1
        now_sec = int(epoch_sec if epoch_sec is not None else time.time())

        self.repo.save_circuit_cas(
            layer_slug=layer_slug,
            version_seq=next_seq,
            circuit_open=open_circuit,
            cfg_sha256=cfg_sha256,
            fallback_saddler=routed_saddler,
            diag_code=diag,
            rework_ratio=ratio,
            modified_epoch=now_sec,
            prior_seq=live_seq,
        )
        verdict = ReworkCircuitVerdict(
            layer_slug=layer_slug,
            arm=arm,
            version_seq=next_seq,
            cfg_sha256=cfg_sha256,
            observed_count=total,
            breached_count=faults,
            rework_ratio=round(ratio, 6),
            mean_wither_kpa=round(mean_kpa, 6),
            wither_kpa_sigma=round(sigma_kpa, 6),
            circuit_open=open_circuit,
            routed_saddler=routed_saddler,
            diag_code=diag,
        )
        self._memo_verdicts[f"{layer_slug}::{arm}"] = verdict
        return verdict

    def cached_verdict(self, layer_slug: str, arm: str, live_cfg_sha: str) -> ReworkCircuitVerdict | None:
        cached = self._memo_verdicts.get(f"{layer_slug}::{arm}")
        if cached is None:
            return None
        if cached.cfg_sha256 != live_cfg_sha:
            self._memo_verdicts.pop(f"{layer_slug}::{arm}", None)
            return None
        return cached

    def trip_group_metrics(
        self,
        layer_slug: str,
        arm: str,
        *,
        total: int,
        faults: int,
        ratio: float,
        mean_kpa: float,
        sigma_kpa: float,
        circuit_open: bool,
        diag_code: str,
        cfg_sha256: str,
        prior_seq: int | None = None,
        epoch_sec: int | None = None,
    ) -> ReworkCircuitVerdict:
        """Persist a batch-evaluation group decision via the same version_seq CAS.

        The streaming batch engine aggregates O(1) moments per group and does
        not retain raw records, so it feeds aggregated metrics here instead of
        :meth:`inspect_and_trip`.  CAS conflicts still raise
        :class:`StaleCircuitVersionError` (or the repo conflict) and are meant
        to be caught at the per-group isolation boundary.
        """
        self.sync_cfg_sha(cfg_sha256)
        current_state = self.repo.load_circuit(layer_slug)
        live_seq = int(current_state["version_seq"]) if current_state is not None else 0
        if prior_seq is not None and prior_seq != live_seq:
            raise StaleCircuitVersionError(
                f"Circuit {layer_slug} stale prior_seq={prior_seq}, live={live_seq}"
            )
        routed_saddler = self.safe_fallback_saddler if circuit_open else arm
        next_seq = live_seq + 1
        now_sec = int(epoch_sec if epoch_sec is not None else time.time())
        self.repo.save_circuit_cas(
            layer_slug=layer_slug,
            version_seq=next_seq,
            circuit_open=bool(circuit_open),
            cfg_sha256=cfg_sha256,
            fallback_saddler=routed_saddler,
            diag_code=diag_code,
            rework_ratio=float(ratio),
            modified_epoch=now_sec,
            prior_seq=live_seq,
        )
        verdict = ReworkCircuitVerdict(
            layer_slug=layer_slug,
            arm=arm,
            version_seq=next_seq,
            cfg_sha256=cfg_sha256,
            observed_count=int(total),
            breached_count=int(faults),
            rework_ratio=round(float(ratio), 6),
            mean_wither_kpa=round(float(mean_kpa), 6),
            wither_kpa_sigma=round(float(sigma_kpa), 6),
            circuit_open=bool(circuit_open),
            routed_saddler=routed_saddler,
            diag_code=diag_code,
        )
        self._memo_verdicts[f"{layer_slug}::{arm}"] = verdict
        return verdict
