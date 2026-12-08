"""Kahn's iterative DAG cycle detection, cfg_sha256 memo invalidation, and journal storage."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from typing import Any

from saddle_fit_ab.gullet_ortho_matrix.contracts import OrthoMatrixVerdict
from saddle_fit_ab.pressure_rework_breaker.contracts import ReworkCircuitVerdict
from saddle_fit_ab.tack_catalog import TackSqliteRepo

from .contracts import FittingJournalEntry, MemoProbeResult, PipelineCycleViolation


def kahn_topological_sort(adj_deps: dict[str, tuple[str, ...] | list[str]]) -> list[str]:
    """Verify pipeline dependency graph is a DAG using Kahn's in-degree queue."""
    all_nodes = sorted(set(adj_deps.keys()) | {dep for deps in adj_deps.values() for dep in deps})
    in_degree: dict[str, int] = {node: 0 for node in all_nodes}
    dependents: dict[str, list[str]] = {node: [] for node in all_nodes}

    for stage, deps in adj_deps.items():
        for dep in deps:
            dependents[dep].append(stage)
            in_degree[stage] += 1

    queue = deque(sorted(node for node, deg in in_degree.items() if deg == 0))
    ordered: list[str] = []
    while queue:
        node = queue.popleft()
        ordered.append(node)
        for nxt in sorted(dependents[node]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(all_nodes):
        stuck = sorted(node for node, deg in in_degree.items() if deg > 0)
        raise PipelineCycleViolation(f"Cyclic dependency involving stages: {', '.join(stuck)}")
    return ordered


def compose_memo_key(
    pipeline_stage: str,
    build_tag: str,
    cfg_sha256: str,
    upstream_payload: dict[str, Any],
) -> tuple[str, str]:
    """Construct (memo_key, input_fp) bound to build_tag, cfg_sha256, and upstream inputs."""
    canonical = json.dumps(upstream_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    input_fp = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    composite = f"{pipeline_stage}::{build_tag}::{cfg_sha256}::{input_fp}"
    return hashlib.sha256(composite.encode("utf-8")).hexdigest(), input_fp


class SaddlerAbLedger:
    """Persists orthogonal fitting verdicts and enforces cfg_sha256 cache invalidation."""

    PIPELINE_GRAPH = {
        "saddler_req_router": (),
        "saddle_exp_registry": (),
        "withers_srm_watchdog": (),
        "gullet_ortho_matrix": ("saddle_exp_registry", "saddler_req_router"),
        "pressure_rework_breaker": ("saddle_exp_registry", "withers_srm_watchdog"),
        "equine_uplift_eval": ("saddler_req_router",),
        "saddler_ab_ledger": ("saddle_exp_registry", "gullet_ortho_matrix", "pressure_rework_breaker"),
        "equine_ab_probe": ("equine_uplift_eval", "withers_srm_watchdog"),
    }

    def __init__(self, repo: TackSqliteRepo, build_tag: str = "2.1.0") -> None:
        self.repo = repo
        self.build_tag = build_tag
        kahn_topological_sort(self.PIPELINE_GRAPH)

    def save_memo(
        self,
        pipeline_stage: str,
        live_cfg_sha: str,
        upstream_payload: dict[str, Any],
        snapshot: dict[str, Any],
        epoch_sec: int | None = None,
    ) -> str:
        memo_key, input_fp = compose_memo_key(
            pipeline_stage=pipeline_stage,
            build_tag=self.build_tag,
            cfg_sha256=live_cfg_sha,
            upstream_payload=upstream_payload,
        )
        ts = int(epoch_sec if epoch_sec is not None else time.time())
        self.repo.write_memo(
            memo_key=memo_key,
            pipeline_stage=pipeline_stage,
            cfg_sha256=live_cfg_sha,
            input_fp=input_fp,
            snapshot=snapshot,
            logged_epoch=ts,
        )
        return memo_key

    def probe_memo(
        self,
        pipeline_stage: str,
        live_cfg_sha: str,
        upstream_payload: dict[str, Any],
        prior_memo_key: str | None = None,
    ) -> MemoProbeResult:
        memo_key, _ = compose_memo_key(
            pipeline_stage=pipeline_stage,
            build_tag=self.build_tag,
            cfg_sha256=live_cfg_sha,
            upstream_payload=upstream_payload,
        )
        if prior_memo_key and prior_memo_key != memo_key:
            prior = self.repo.read_memo(prior_memo_key)
            if prior is not None and prior["cfg_sha256"] != live_cfg_sha:
                return MemoProbeResult(
                    hit=False,
                    invalidated_stale=True,
                    memo_key=memo_key,
                    live_cfg_sha=live_cfg_sha,
                    cached_cfg_sha=str(prior["cfg_sha256"]),
                    diag_code="MEMO_INVALIDATED",
                    snapshot=None,
                )
        row = self.repo.read_memo(memo_key)
        if row is None:
            return MemoProbeResult(
                hit=False,
                invalidated_stale=False,
                memo_key=memo_key,
                live_cfg_sha=live_cfg_sha,
                cached_cfg_sha=None,
                diag_code="MEMO_MISS",
                snapshot=None,
            )
        if row["cfg_sha256"] != live_cfg_sha:
            return MemoProbeResult(
                hit=False,
                invalidated_stale=True,
                memo_key=memo_key,
                live_cfg_sha=live_cfg_sha,
                cached_cfg_sha=str(row["cfg_sha256"]),
                diag_code="MEMO_INVALIDATED",
                snapshot=None,
            )
        return MemoProbeResult(
            hit=True,
            invalidated_stale=False,
            memo_key=memo_key,
            live_cfg_sha=live_cfg_sha,
            cached_cfg_sha=str(row["cfg_sha256"]),
            diag_code="MEMO_HIT",
            snapshot=dict(row["snapshot"]),
        )

    def log_fitting_verdict(
        self,
        manifest_slug: str,
        version_seq: int,
        verdict: OrthoMatrixVerdict,
        circuit: ReworkCircuitVerdict | None,
        ood_blocked: bool,
        primary_layer: str,
        fallback_saddler: str = "master_wool_flock_baseline",
        epoch_sec: int | None = None,
    ) -> FittingJournalEntry:
        ts = int(epoch_sec if epoch_sec is not None else time.time())
        circuit_open = bool(circuit and circuit.circuit_open)
        arms = dict(verdict.final_layer_arms)
        chosen = arms.get(primary_layer, fallback_saddler)
        diag = "OK"
        if circuit_open:
            chosen = fallback_saddler
            arms[primary_layer] = fallback_saddler
            diag = "REWORK_CIRCUIT_OPEN"
        elif ood_blocked:
            chosen = fallback_saddler
            arms[primary_layer] = fallback_saddler
            diag = "EQUINE_OOD_BLOCKED"
        elif verdict.diag_code != "OK":
            diag = verdict.diag_code

        memo_key, _ = compose_memo_key(
            pipeline_stage="saddler_ab_ledger",
            build_tag=self.build_tag,
            cfg_sha256=verdict.cfg_sha256,
            upstream_payload={"rider_horse_id": verdict.rider_horse_id, "seq": version_seq},
        )
        uid = hashlib.sha256(
            f"{verdict.rider_horse_id}|{manifest_slug}|{version_seq}|{verdict.cfg_sha256}".encode("utf-8")
        ).hexdigest()[:20]
        entry = FittingJournalEntry(
            journal_uid=uid,
            rider_horse_id=verdict.rider_horse_id,
            manifest_slug=manifest_slug,
            version_seq=version_seq,
            cfg_sha256=verdict.cfg_sha256,
            primary_saddler_arm=chosen,
            layer_arms=arms,
            top_rule_slug=verdict.top_rule_slug,
            circuit_open=circuit_open,
            ood_blocked=ood_blocked,
            diag_code=diag,
            memo_key=memo_key,
            logged_epoch=ts,
        )
        self.repo.append_journal(entry.serialize())
        return entry
