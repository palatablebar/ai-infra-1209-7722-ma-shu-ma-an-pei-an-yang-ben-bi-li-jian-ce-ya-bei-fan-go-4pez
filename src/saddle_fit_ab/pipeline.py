"""Orchestrator coordinating all eight saddle_fit_ab subsystems."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from saddle_fit_ab.equine_ab_probe.service import run_equine_cohort_probe
from saddle_fit_ab.equine_uplift_eval.contracts import EquineBaselineStats
from saddle_fit_ab.equine_uplift_eval.service import evaluate_equine_uplift
from saddle_fit_ab.gullet_ortho_matrix.service import GulletOrthoMatrix
from saddle_fit_ab.pressure_rework_breaker.contracts import ReworkTelemetryRecord
from saddle_fit_ab.pressure_rework_breaker.service import PressureReworkBreaker
from saddle_fit_ab.saddle_batch_eval.contracts import BatchEvalPolicy
from saddle_fit_ab.saddle_batch_eval.service import evaluate_batch
from saddle_fit_ab.saddle_exp_registry.contracts import ManifestVersion
from saddle_fit_ab.saddle_exp_registry.service import SaddleManifestCatalog
from saddle_fit_ab.saddler_ab_ledger.service import SaddlerAbLedger
from saddle_fit_ab.saddler_req_router.contracts import OrthoLayerConfig
from saddle_fit_ab.saddler_req_router.service import assign_orthogonal_layers, parse_fitting_order
from saddle_fit_ab.tack_catalog import TackSqliteRepo
from saddle_fit_ab.withers_srm_watchdog.service import (
    evaluate_withers_srm,
    summarize_pressure_moments,
)


def package_root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def read_json_payload(file_path: Path) -> Any:
    return json.loads(file_path.read_text(encoding="utf-8"))


class SaddleOrchestrator:
    """High-level coordinator wiring catalog, routing, ortho matrix, watchdog, circuit, and journal."""

    def __init__(
        self,
        catalog_db: str | Path,
        policy_file: str | Path | None = None,
        seed_file: str | Path | None = None,
    ) -> None:
        root = package_root_dir()
        pol_path = Path(
            policy_file or os.environ.get("SADDLE_FIT_POLICY", root / "configs" / "equine_policy.json")
        )
        seed_path = Path(
            seed_file or os.environ.get("SADDLE_FIT_SEED", root / "configs" / "equine_seed.json")
        )
        self.policy: dict[str, Any] = read_json_payload(pol_path)
        self.seed_manifest: dict[str, Any] = read_json_payload(seed_path)
        self.build_tag = str(self.policy.get("build_tag", "2.1.0"))
        self.repo = TackSqliteRepo(catalog_db)
        self.catalog = SaddleManifestCatalog(self.repo, build_tag=self.build_tag)
        self.ortho_matrix = GulletOrthoMatrix()
        self.circuit_breaker = PressureReworkBreaker(
            repo=self.repo,
            kpa_limit=float(self.policy.get("peak_wither_kpa_limit", 24.5)),
            rework_ceiling=float(self.policy.get("rework_rate_ceiling", 0.08)),
            min_samples=int(self.policy.get("min_circuit_sample_size", 10)),
            safe_fallback_saddler=str(
                self.policy.get("safe_fallback_saddler", "master_wool_flock_baseline")
            ),
        )
        self.ledger = SaddlerAbLedger(self.repo, build_tag=self.build_tag)
        self.equine_baseline = EquineBaselineStats.from_dict(
            self.policy.get("horse_back_baseline", {})
        )

    def ensure_live_manifest(self) -> tuple[ManifestVersion, str]:
        live = self.repo.fetch_manifests(live_only=True)
        if live:
            top = live[-1]
            return ManifestVersion.from_payload(top["spec_dict"]), str(top["cfg_sha256"])
        seed = ManifestVersion.from_payload(self.seed_manifest)
        rollout = self.catalog.rollout_manifest(seed, prior_seq=0, epoch_sec=seed.valid_from_sec)
        return seed, rollout.cfg_sha256

    def assign_fitting(self, raw_request: dict[str, Any]) -> dict[str, Any]:
        """Run orthogonal allocation, rule arbitration, uplift OOD check, and journal logging."""
        order = parse_fitting_order(raw_request)
        resolved = self.catalog.resolve_live_manifest(order.epoch_sec)
        if resolved is None:
            manifest, cfg_sha = self.ensure_live_manifest()
        else:
            manifest, cfg_sha = resolved

        layers = [OrthoLayerConfig(**item) for item in manifest.ortho_layers]
        lead_layer = layers[0].layer_slug if layers else "gullet_tree_layer"
        modulus = int(self.policy.get("slot_modulus", 10000))
        assignments = assign_orthogonal_layers(
            raw_order=order,
            raw_layers=layers,
            hmac_secret=manifest.hmac_secret,
            modulus=modulus,
        )
        verdict = self.ortho_matrix.arbitrate(
            order=order,
            assignments=assignments,
            manifest=manifest,
            cfg_sha256=cfg_sha,
        )
        uplift = evaluate_equine_uplift(
            order=order,
            baseline=self.equine_baseline,
            temp_scale=float(self.policy.get("calibration_temp", 1.6)),
            ood_distance_cap=float(self.policy.get("ood_distance_cap", 3.1)),
            ood_energy_floor=float(self.policy.get("ood_energy_floor", -1.25)),
        )
        circuit_row = self.repo.load_circuit(lead_layer)
        journal = self.ledger.log_fitting_verdict(
            manifest_slug=manifest.manifest_slug,
            version_seq=manifest.version_seq,
            verdict=verdict,
            circuit=None,
            ood_blocked=uplift.ood_blocked,
            primary_layer=lead_layer,
            fallback_saddler=self.circuit_breaker.safe_fallback_saddler,
            epoch_sec=order.epoch_sec,
        )
        journal_dict = journal.serialize()
        if circuit_row and circuit_row["circuit_open"]:
            patched_arms = dict(journal_dict["layer_arms"])
            patched_arms[lead_layer] = self.circuit_breaker.safe_fallback_saddler
            journal_dict["layer_arms"] = patched_arms
            journal_dict["primary_saddler_arm"] = self.circuit_breaker.safe_fallback_saddler
            journal_dict["circuit_open"] = True
            journal_dict["diag_code"] = "REWORK_CIRCUIT_OPEN"

        return {
            "journal_entry": journal_dict,
            "layer_assignments": {k: v.as_payload() for k, v in assignments.items()},
            "ortho_verdict": verdict.serialize(),
            "uplift_score": uplift.serialize(),
            "catalog_degraded": self.repo.fallback_active,
        }

    def run_batch_payload(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        """Run the unit-invariant streaming saddle batch evaluation.

        The batch policy is merged from the global policy file's
        ``batch_eval`` section and any per-request ``policy``/flat overrides.
        When ``persist_circuits`` is set, every rollback group is committed
        through the existing version_seq CAS breaker; a persistence failure
        for one group is recorded on that group and never aborts the trial.
        """
        policy = BatchEvalPolicy.from_dict(raw_payload, policy_file=self.policy)
        report = evaluate_batch(raw_payload, policy=policy)
        if raw_payload.get("persist_circuits"):
            _, cfg_sha = self.ensure_live_manifest()
            effective_sha = str(raw_payload.get("cfg_sha256") or cfg_sha)
            for group in report.get("groups", []):
                if not group.get("circuit_open"):
                    continue
                layer_slug = group.get("layer_slug") or group["group_slug"]
                try:
                    self.circuit_breaker.trip_group_metrics(
                        layer_slug=str(layer_slug),
                        arm=str(group["group_slug"]),
                        total=int(group["n_samples"]),
                        faults=int(group["fault_count"]),
                        ratio=float(group["fault_rate"]),
                        mean_kpa=float(group["mean_pressure_kpa"]),
                        sigma_kpa=float(group["pressure_sigma_kpa"]),
                        circuit_open=True,
                        diag_code=str(group["diag_code"]),
                        cfg_sha256=effective_sha,
                    )
                    group["persisted_circuit"] = True
                except Exception as err:  # noqa: BLE001 - per-group isolation
                    group["persist_error"] = f"{type(err).__name__}: {err}"
            report["persistence_attempted"] = True
        report["catalog_degraded"] = self.repo.fallback_active
        return report

    def execute_demo_cycle(self) -> dict[str, Any]:
        root = package_root_dir()
        requests = read_json_payload(root / "sample_data" / "equestrian_fit_requests.json")
        telemetry = read_json_payload(root / "sample_data" / "withers_pressure_telemetry.json")
        manifest, cfg_sha = self.ensure_live_manifest()

        fit_outputs = [self.assign_fitting(req) for req in requests]
        watchdog = evaluate_withers_srm(
            actual_counts=telemetry["layer_counts"],
            target_weights=telemetry["target_weights"],
            significance_level=float(self.policy.get("watchdog_alpha", 0.001)),
        )
        moments = summarize_pressure_moments(
            telemetry["high_offset_kpa_stream"],
            moment_eps=float(self.policy.get("moment_eps", 1e-9)),
        )
        rework_recs = [ReworkTelemetryRecord.from_dict(r) for r in telemetry["rework_events"]]
        circuit_verdict = self.circuit_breaker.inspect_and_trip(
            layer_slug="gullet_tree_layer",
            arm="carbon_flex_tree",
            records=rework_recs,
            cfg_sha256=cfg_sha,
        )
        if circuit_verdict.circuit_open:
            self.catalog.bind_circuit_fallback(
                manifest_slug=manifest.manifest_slug,
                layer_slug="gullet_tree_layer",
                fallback_saddler=circuit_verdict.routed_saddler,
            )

        targets = [int(r["outcome_label"]) for r in requests]
        raw_probs = [max(item["uplift_score"]["uncalibrated_probs"]) for item in fit_outputs]
        cal_probs = [max(item["uplift_score"]["calibrated_probs"]) for item in fit_outputs]
        ood_flags = [bool(item["uplift_score"]["ood_blocked"]) for item in fit_outputs]
        probe = run_equine_cohort_probe(targets, raw_probs, cal_probs, ood_flags=ood_flags)
        return {
            "manifest_slug": manifest.manifest_slug,
            "initial_cfg_sha256": cfg_sha,
            "assigned_requests": len(fit_outputs),
            "watchdog_alert": watchdog.serialize(),
            "pressure_moments": moments.serialize(),
            "circuit_verdict": circuit_verdict.serialize(),
            "cohort_probe": probe.serialize(),
            "catalog_degraded": self.repo.fallback_active,
        }

    def execute_degraded_cycle(self) -> dict[str, Any]:
        root = package_root_dir()
        anomalies = read_json_payload(root / "sample_data" / "equestrian_anomalies.json")
        telemetry = read_json_payload(root / "sample_data" / "withers_pressure_telemetry.json")
        self.ensure_live_manifest()

        anomaly_outputs = [self.assign_fitting(req) for req in anomalies]
        flat_moments = summarize_pressure_moments(
            telemetry["flat_pressure_stream"],
            moment_eps=float(self.policy.get("moment_eps", 1e-9)),
        )
        zero_pos_probe = run_equine_cohort_probe(
            targets=[int(r["outcome_label"]) for r in anomalies],
            uncalibrated_probs=[max(x["uplift_score"]["uncalibrated_probs"]) for x in anomaly_outputs],
            calibrated_probs=[max(x["uplift_score"]["calibrated_probs"]) for x in anomaly_outputs],
            ood_flags=[bool(x["uplift_score"]["ood_blocked"]) for x in anomaly_outputs],
        )
        return {
            "anomaly_count": len(anomaly_outputs),
            "ood_blocked_count": sum(1 for x in anomaly_outputs if x["uplift_score"]["ood_blocked"]),
            "flat_pressure_moments": flat_moments.serialize(),
            "zero_positive_probe": zero_pos_probe.serialize(),
            "catalog_degraded": self.repo.fallback_active,
            "fallback_diagnostic": self.repo.fallback_diagnostic,
        }
