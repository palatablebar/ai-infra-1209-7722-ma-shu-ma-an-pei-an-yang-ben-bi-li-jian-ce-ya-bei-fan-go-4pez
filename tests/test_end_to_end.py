"""End-to-end tests for saddle_fit_ab CLI, HTTP router, propagation, and degraded catalog."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from saddle_fit_ab.cli import main as cli_main
from saddle_fit_ab.pipeline import SaddleOrchestrator, package_root_dir
from saddle_fit_ab.pressure_rework_breaker.contracts import ReworkTelemetryRecord
from saddle_fit_ab.server import handle_tack_request
from saddle_fit_ab.tack_catalog import TackSqliteRepo


class TestEndToEndSaddleFit(unittest.TestCase):
    def test_cli_demo_and_degraded_run_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_db = str(Path(tmp) / "cli_tack.sqlite")
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(["--catalog-db", cat_db, "demo"])
            self.assertEqual(rc1, 0)
            demo_data = json.loads(buf1.getvalue())
            self.assertEqual(demo_data["assigned_requests"], 6)
            self.assertTrue(demo_data["circuit_verdict"]["circuit_open"])

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--catalog-db", cat_db, "degraded"])
            self.assertEqual(rc2, 0)
            deg_data = json.loads(buf2.getvalue())
            self.assertGreaterEqual(deg_data["ood_blocked_count"], 2)
            self.assertEqual(deg_data["zero_positive_probe"]["cohort_status"], "COHORT_ZERO_POSITIVES")

    def test_http_endpoints_assign_and_export_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_db = Path(tmp) / "http_tack.sqlite"
            status, health = handle_tack_request("GET", "/healthz", catalog_db=cat_db)
            self.assertEqual(status, 200)
            self.assertTrue(health["ok"])

            status, routes = handle_tack_request("GET", "/routes", catalog_db=cat_db)
            self.assertEqual(status, 200)
            self.assertGreaterEqual(routes["meta"]["count"], 8)

            reqs = json.loads(
                (package_root_dir() / "sample_data" / "equestrian_fit_requests.json").read_text(
                    encoding="utf-8"
                )
            )
            status, assigned = handle_tack_request("POST", "/tack/v2/assign", reqs[0], catalog_db=cat_db)
            self.assertEqual(status, 200)
            self.assertEqual(
                assigned["payload"]["journal_entry"]["rider_horse_id"],
                reqs[0]["rider_horse_id"],
            )

            status, journal = handle_tack_request("GET", "/tack/v2/journal", catalog_db=cat_db)
            self.assertEqual(status, 200)
            self.assertEqual(journal["payload"]["total"], 1)

    def test_manifest_rollout_and_breaker_invalidate_downstream_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_db = Path(tmp) / "prop_tack.sqlite"
            orch = SaddleOrchestrator(catalog_db=cat_db)
            manifest, sha1 = orch.ensure_live_manifest()

            memo_v1 = orch.ledger.save_memo(
                pipeline_stage="gullet_ortho_matrix",
                live_cfg_sha=sha1,
                upstream_payload={"rider_horse_id": "RH-PROP-1"},
                snapshot={"arm": "carbon_flex_tree"},
            )
            recs = [
                ReworkTelemetryRecord(f"RH-T-{i}", "carbon_flex_tree", 29.0, True)
                for i in range(10)
            ]
            circuit = orch.circuit_breaker.inspect_and_trip(
                layer_slug="gullet_tree_layer",
                arm="carbon_flex_tree",
                records=recs,
                cfg_sha256=sha1,
            )
            self.assertTrue(circuit.circuit_open)

            rollout2 = orch.catalog.bind_circuit_fallback(
                manifest_slug=manifest.manifest_slug,
                layer_slug="gullet_tree_layer",
                fallback_saddler=circuit.routed_saddler,
            )
            self.assertNotEqual(rollout2.cfg_sha256, sha1)

            self.assertIsNone(
                orch.circuit_breaker.cached_verdict(
                    "gullet_tree_layer", "carbon_flex_tree", rollout2.cfg_sha256
                )
            )
            probe = orch.ledger.probe_memo(
                pipeline_stage="gullet_ortho_matrix",
                live_cfg_sha=rollout2.cfg_sha256,
                upstream_payload={"rider_horse_id": "RH-PROP-1"},
                prior_memo_key=memo_v1,
            )
            self.assertTrue(probe.invalidated_stale)
            self.assertEqual(probe.diag_code, "MEMO_INVALIDATED")

    def test_regular_file_parent_triggers_catalog_degraded_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker_file = Path(tmp) / "regular_blocker_file"
            blocker_file.write_text("cannot host sqlite dir", encoding="utf-8")
            unwritable_db = blocker_file / "nested.sqlite"

            repo = TackSqliteRepo(unwritable_db)
            self.assertTrue(repo.fallback_active)
            self.assertIn("CATALOG_DEGRADED", repo.fallback_diagnostic)

            orch = SaddleOrchestrator(catalog_db=unwritable_db)
            res = orch.execute_degraded_cycle()
            self.assertTrue(res["catalog_degraded"])

    def test_atomic_snapshot_write_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = TackSqliteRepo(Path(tmp) / "snap.sqlite")
            dest = repo.write_atomic_snapshot(
                Path(tmp) / "nested" / "tack_bundle.json",
                {"manifest": "m1", "entries": 4},
            )
            self.assertTrue(dest.is_file())
            parsed = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(parsed["manifest"], "m1")

    def test_http_validation_and_not_found_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_db = Path(tmp) / "err.sqlite"
            st400, err400 = handle_tack_request(
                "POST", "/tack/v2/assign", {"rider_horse_id": ""}, catalog_db=cat_db
            )
            self.assertEqual(st400, 400)
            self.assertFalse(err400["ok"])

            st404, err404 = handle_tack_request("GET", "/tack/v2/missing", catalog_db=cat_db)
            self.assertEqual(st404, 404)
            self.assertEqual(err404["error"]["code"], "ENDPOINT_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
