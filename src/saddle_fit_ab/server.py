"""Standard library ThreadingHTTPServer and pure dispatch router for saddle_fit_ab."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from saddle_fit_ab.equine_ab_probe.contracts import ProbeInputMismatch
from saddle_fit_ab.equine_ab_probe.service import run_equine_cohort_probe
from saddle_fit_ab.equine_uplift_eval.contracts import EquineScoringError
from saddle_fit_ab.equine_uplift_eval.service import evaluate_equine_uplift
from saddle_fit_ab.pipeline import SaddleOrchestrator
from saddle_fit_ab.pressure_rework_breaker.contracts import (
    ReworkTelemetryRecord,
    StaleCircuitVersionError,
)
from saddle_fit_ab.saddle_exp_registry.contracts import (
    InvalidManifestError,
    ManifestVersion,
    ManifestWindowCollision,
)
from saddle_fit_ab.saddler_req_router.contracts import MalformedFittingOrder
from saddle_fit_ab.saddler_req_router.service import parse_fitting_order
from saddle_fit_ab.tack_catalog import OptimisticRevisionConflict
from saddle_fit_ab.withers_srm_watchdog.contracts import WatchdogValidationError
from saddle_fit_ab.withers_srm_watchdog.service import evaluate_withers_srm

TACK_ENDPOINTS = (
    ("GET", "/healthz", "Catalog and HTTP health status"),
    ("GET", "/routes", "Registered tack experiment endpoints"),
    ("POST", "/tack/v2/manifests", "Roll out orthogonal manifest version"),
    ("POST", "/tack/v2/assign", "Assign fitting order across orthogonal layers"),
    ("POST", "/tack/v2/watchdog", "Inspect SRM drift via G-test watchdog"),
    ("POST", "/tack/v2/circuit", "Evaluate withers rework circuit breaker"),
    ("POST", "/tack/v2/score", "Score calibrated equine uplift & OOD block"),
    ("POST", "/tack/v2/probe", "Evaluate skewed cohort guard metrics"),
    ("POST", "/tack/v2/batch-eval", "Unit-invariant streaming saddle batch risk & rollback report"),
    ("GET", "/tack/v2/journal", "Fetch fitting decision journal entries"),
)


def handle_tack_request(
    verb: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
    catalog_db: str | Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Stateless pure HTTP router for in-process testing and ThreadingHTTPServer."""
    http_verb = verb.upper().strip()
    endpoint = urlparse(raw_path).path
    data = body or {}
    db_target = catalog_db or os.environ.get(
        "SADDLE_FIT_CATALOG_DB",
        str(Path(tempfile.gettempdir()) / "saddle_fit_http.sqlite"),
    )

    if http_verb == "GET" and endpoint == "/healthz":
        orch = SaddleOrchestrator(catalog_db=db_target)
        return HTTPStatus.OK, {
            "ok": True,
            "payload": {
                "service": "saddle_fit_ab",
                "catalog_degraded": orch.repo.fallback_active,
                "fallback_diagnostic": orch.repo.fallback_diagnostic,
            },
            "meta": {"build_tag": orch.build_tag},
        }

    if http_verb == "GET" and endpoint == "/routes":
        return HTTPStatus.OK, {
            "ok": True,
            "payload": [
                {"verb": m, "endpoint": p, "description": d} for m, p, d in TACK_ENDPOINTS
            ],
            "meta": {"count": len(TACK_ENDPOINTS)},
        }

    orch = SaddleOrchestrator(catalog_db=db_target)

    try:
        if http_verb == "POST" and endpoint == "/tack/v2/manifests":
            manifest = ManifestVersion.from_payload(data["manifest"])
            out = orch.catalog.rollout_manifest(
                manifest,
                prior_seq=data.get("prior_seq"),
                permit_overlap=bool(data.get("permit_overlap", False)),
            )
            return HTTPStatus.OK, {
                "ok": True,
                "payload": out.serialize(),
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "POST" and endpoint == "/tack/v2/assign":
            assigned = orch.assign_fitting(data)
            return HTTPStatus.OK, {
                "ok": True,
                "payload": assigned,
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "POST" and endpoint == "/tack/v2/watchdog":
            alert = evaluate_withers_srm(
                actual_counts=data["actual_counts"],
                target_weights=data["target_weights"],
                significance_level=float(
                    data.get("significance_level", orch.policy.get("watchdog_alpha", 0.001))
                ),
            )
            return HTTPStatus.OK, {
                "ok": True,
                "payload": alert.serialize(),
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "POST" and endpoint == "/tack/v2/circuit":
            manifest, cfg_sha = orch.ensure_live_manifest()
            records = [ReworkTelemetryRecord.from_dict(r) for r in data.get("records", ())]
            verdict = orch.circuit_breaker.inspect_and_trip(
                layer_slug=str(data.get("layer_slug", "gullet_tree_layer")),
                arm=str(data.get("arm", "carbon_flex_tree")),
                records=records,
                cfg_sha256=str(data.get("cfg_sha256", cfg_sha)),
                prior_seq=data.get("prior_seq"),
            )
            if verdict.circuit_open:
                orch.catalog.bind_circuit_fallback(
                    manifest_slug=manifest.manifest_slug,
                    layer_slug=verdict.layer_slug,
                    fallback_saddler=verdict.routed_saddler,
                )
            return HTTPStatus.OK, {
                "ok": True,
                "payload": verdict.serialize(),
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "POST" and endpoint == "/tack/v2/score":
            order = parse_fitting_order(data)
            scored = evaluate_equine_uplift(
                order=order,
                baseline=orch.equine_baseline,
                temp_scale=float(data.get("temp_scale", orch.policy.get("calibration_temp", 1.6))),
            )
            return HTTPStatus.OK, {
                "ok": True,
                "payload": scored.serialize(),
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "POST" and endpoint == "/tack/v2/probe":
            summary = run_equine_cohort_probe(
                targets=data["targets"],
                uncalibrated_probs=data["uncalibrated_probs"],
                calibrated_probs=data["calibrated_probs"],
                ood_flags=data.get("ood_flags"),
                cutoff=float(data.get("cutoff", 0.5)),
            )
            return HTTPStatus.OK, {
                "ok": True,
                "payload": summary.serialize(),
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "POST" and endpoint == "/tack/v2/batch-eval":
            batch_report = orch.run_batch_payload(data)
            return HTTPStatus.OK, {
                "ok": True,
                "payload": batch_report,
                "meta": {"build_tag": orch.build_tag},
            }

        if http_verb == "GET" and endpoint == "/tack/v2/journal":
            rows = orch.repo.read_journal()
            return HTTPStatus.OK, {
                "ok": True,
                "payload": {"entries": rows, "total": len(rows)},
                "meta": {"build_tag": orch.build_tag},
            }

    except (
        OptimisticRevisionConflict,
        StaleCircuitVersionError,
        ManifestWindowCollision,
    ) as err:
        return HTTPStatus.CONFLICT, {
            "ok": False,
            "error": {"code": "VERSION_OR_WINDOW_CONFLICT", "message": str(err)},
        }
    except (
        MalformedFittingOrder,
        InvalidManifestError,
        WatchdogValidationError,
        EquineScoringError,
        ProbeInputMismatch,
        KeyError,
        TypeError,
        ValueError,
    ) as err:
        return HTTPStatus.BAD_REQUEST, {
            "ok": False,
            "error": {"code": "INVALID_INPUT", "message": str(err)},
        }

    return HTTPStatus.NOT_FOUND, {
        "ok": False,
        "error": {"code": "ENDPOINT_NOT_FOUND", "message": f"Unknown route {http_verb} {endpoint}"},
    }


def build_tack_handler(catalog_db: str | Path | None = None) -> type[BaseHTTPRequestHandler]:
    class TackHttpHandler(BaseHTTPRequestHandler):
        def _reply(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, payload = handle_tack_request("GET", self.path, None, catalog_db=catalog_db)
            self._reply(status_code, payload)

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(size) if size > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as err:
                self._reply(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": {"code": "MALFORMED_JSON", "message": str(err)}},
                )
                return
            status_code, payload = handle_tack_request("POST", self.path, body, catalog_db=catalog_db)
            self._reply(status_code, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return TackHttpHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HTTP server for saddle_fit_ab")
    parser.add_argument("--bind", default=os.environ.get("SADDLE_FIT_BIND", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SADDLE_FIT_PORT", "8000")))
    parser.add_argument("--catalog-db", default=os.environ.get("SADDLE_FIT_CATALOG_DB"))
    args = parser.parse_args(argv)
    httpd = ThreadingHTTPServer((args.bind, args.port), build_tack_handler(args.catalog_db))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
