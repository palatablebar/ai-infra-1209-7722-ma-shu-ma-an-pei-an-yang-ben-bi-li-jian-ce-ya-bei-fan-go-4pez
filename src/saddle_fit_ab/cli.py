"""Command-line runner for saddle_fit_ab orthogonal allocation and rework breaker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from saddle_fit_ab.equine_ab_probe.service import run_equine_cohort_probe
from saddle_fit_ab.pipeline import SaddleOrchestrator, package_root_dir, read_json_payload
from saddle_fit_ab.saddle_exp_registry.contracts import ManifestVersion
from saddle_fit_ab.withers_srm_watchdog.service import evaluate_withers_srm


def create_cli_parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="saddle-fit-ab",
        description="Equestrian saddler orthogonal A/B allocator and rework circuit CLI",
    )
    cli.add_argument(
        "--catalog-db",
        default=os.environ.get(
            "SADDLE_FIT_CATALOG_DB",
            str(Path(tempfile.gettempdir()) / "saddle_fit_cli.sqlite"),
        ),
        help="SQLite WAL catalog database file",
    )
    cli.add_argument("--policy-file", default=None)
    cli.add_argument("--seed-file", default=None)

    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("demo", help="Execute normal orthogonal experiment demo cycle")
    actions.add_parser("degraded", help="Execute extreme equine anomaly and zero-variance checks")

    roll_cmd = actions.add_parser("rollout", help="Publish a manifest JSON file")
    roll_cmd.add_argument("--manifest-json", required=True)
    roll_cmd.add_argument("--prior-seq", type=int, default=None)
    roll_cmd.add_argument("--permit-overlap", action="store_true")

    assign_cmd = actions.add_parser("assign", help="Assign one horse-rider fitting JSON")
    assign_cmd.add_argument("--horse-json", required=True)

    wd_cmd = actions.add_parser("watchdog", help="Evaluate SRM G-test from telemetry JSON")
    wd_cmd.add_argument("--telemetry-json", default=None)

    probe_cmd = actions.add_parser("guard-eval", help="Evaluate cohort metrics from JSON payload")
    probe_cmd.add_argument("--cohort-json", required=True)
    return cli


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_cli_parser()
    opts = parser.parse_args(argv)
    orch = SaddleOrchestrator(
        catalog_db=opts.catalog_db,
        policy_file=opts.policy_file,
        seed_file=opts.seed_file,
    )

    if opts.action == "demo":
        out = orch.execute_demo_cycle()
    elif opts.action == "degraded":
        out = orch.execute_degraded_cycle()
    elif opts.action == "rollout":
        raw = read_json_payload(Path(opts.manifest_json))
        manifest = ManifestVersion.from_payload(raw)
        res = orch.catalog.rollout_manifest(
            manifest,
            prior_seq=opts.prior_seq,
            permit_overlap=opts.permit_overlap,
        )
        out = res.serialize()
    elif opts.action == "assign":
        req = read_json_payload(Path(opts.horse_json))
        out = orch.assign_fitting(req)
    elif opts.action == "watchdog":
        tel_path = Path(
            opts.telemetry_json
            or package_root_dir() / "sample_data" / "withers_pressure_telemetry.json"
        )
        tel = read_json_payload(tel_path)
        alert = evaluate_withers_srm(
            actual_counts=tel["layer_counts"],
            target_weights=tel["target_weights"],
            significance_level=float(orch.policy.get("watchdog_alpha", 0.001)),
        )
        out = alert.serialize()
    elif opts.action == "guard-eval":
        cohort = read_json_payload(Path(opts.cohort_json))
        summary = run_equine_cohort_probe(
            targets=cohort["targets"],
            uncalibrated_probs=cohort["uncalibrated_probs"],
            calibrated_probs=cohort["calibrated_probs"],
            ood_flags=cohort.get("ood_flags"),
        )
        out = summary.serialize()
    else:
        parser.error(f"Unsupported action: {opts.action}")
        return 2

    print(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
