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
from saddle_fit_ab.saddle_batch_eval.service import benchmark_batch_evaluation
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

    batch_cmd = actions.add_parser(
        "batch-eval",
        aliases=["batch", "batch_evaluate", "batch_eval"],
        help="Unit-invariant streaming saddle-type batch risk evaluation and rollback report",
    )
    batch_cmd.add_argument("--records-json", default=None,
                           help="JSON file with a record list or a batch envelope")
    batch_cmd.add_argument("--records-jsonl", default=None,
                           help="JSONL file with one batch record per line")
    batch_cmd.add_argument("--unit", default=None, choices=["KPA", "PSI", "kPa", "psi"],
                           help="Default pressure unit when the payload does not specify one")
    batch_cmd.add_argument("--zero-offset", type=float, default=None,
                           help="Pressure zero-point offset in the input unit to remove")
    batch_cmd.add_argument("--trial-slug", default=None)
    batch_cmd.add_argument("--persist", action="store_true",
                           help="Commit rollback groups through the CAS circuit breaker")

    bench_cmd = actions.add_parser(
        "bench", aliases=["bench-batch"],
        help="Benchmark streaming batch evaluation against the materializing legacy baseline",
    )
    bench_cmd.add_argument("--samples", type=int, default=120000)
    bench_cmd.add_argument("--groups", type=int, default=6)
    bench_cmd.add_argument("--repeats", type=int, default=3)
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
    elif opts.action in ("batch-eval", "batch_eval", "batch_evaluate", "batch"):
        payload: dict
        if opts.records_jsonl:
            jsonl_path = Path(opts.records_jsonl)
            records = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            payload = {"records": records}
        elif opts.records_json:
            raw = read_json_payload(Path(opts.records_json))
            payload = raw if isinstance(raw, dict) else {"records": raw}
        else:
            payload = read_json_payload(
                package_root_dir() / "sample_data" / "saddle_batch_trial.json"
            )
        if opts.unit:
            payload["pressure_unit"] = opts.unit.upper()
        if opts.zero_offset is not None:
            payload["zero_offset"] = opts.zero_offset
        if opts.trial_slug:
            payload["trial_slug"] = opts.trial_slug
        if opts.persist:
            payload["persist_circuits"] = True
        out = orch.run_batch_payload(payload)
    elif opts.action in ("bench", "bench-batch"):
        out = benchmark_batch_evaluation(
            n_samples=opts.samples,
            n_groups=opts.groups,
            repeats=opts.repeats,
        )
    else:
        parser.error(f"Unsupported action: {opts.action}")
        return 2

    print(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
