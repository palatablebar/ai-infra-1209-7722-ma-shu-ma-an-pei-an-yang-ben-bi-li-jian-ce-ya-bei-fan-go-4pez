"""Tests for the unit-invariant streaming saddle batch evaluation subsystem.

Covers the acceptance criteria from the task brief:
  * PSI/kPa unit switch and pressure zero reset keep unbiased variance
    (converted back to the original unit), calibrated risk ranking, and
    circuit destinations identical;
  * large-batch single pass is at most 70% of the materializing legacy time
    and peak memory stays flat as sample count grows;
  * one group's rollback/failure inside a trial never interrupts other groups;
  * the small high-withers cohort uses evidence-gated early rollback so usable
    saddle types are not falsely stopped, and every report states its basis.
"""

from __future__ import annotations

import io
import json
import tempfile
import tracemalloc
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from saddle_fit_ab.cli import main as cli_main
from saddle_fit_ab.pipeline import SaddleOrchestrator, package_root_dir
from saddle_fit_ab.server import handle_tack_request
from saddle_fit_ab.saddle_batch_eval import (
    KPA_PER_PSI,
    BatchEvalPolicy,
    benchmark_batch_evaluation,
    clopper_pearson_lower,
    convert_pressure,
    convert_variance,
    evaluate_batch,
    evaluate_evidence_gate,
    legacy_batch_evaluate,
    run_batch_evaluation,
    run_grouped_trials,
    unbiased_variance,
    wilson_lower_bound,
    measure_streaming_peak_memory,
    iter_batch_records,
)
from saddle_fit_ab.saddle_batch_eval.contracts import (
    CODE_BATCH_PARTIAL,
    CODE_HW_INSUFFICIENT,
    CODE_HW_ROLLBACK,
    CODE_HW_WARMUP,
    BatchRecord,
)
from saddle_fit_ab.withers_srm_watchdog.service import summarize_pressure_moments


K = KPA_PER_PSI


def _kpa_batch() -> list[dict]:
    """Deterministic multi-group batch with close risk ordering."""
    rows: list[dict] = []
    for i, p in enumerate((17.8, 18.4, 19.0, 18.7, 19.3, 18.1, 18.9, 19.2)):
        rows.append({"group_slug": "G_STABLE", "pressure": p,
                     "reworked": False, "wither_height_cm": 158 + (i % 6)})
    for i, p in enumerate((16.0, 22.5, 15.2, 23.1, 17.0, 21.8, 16.4, 22.9)):
        rows.append({"group_slug": "G_VAR", "pressure": p,
                     "reworked": False, "wither_height_cm": 160 + (i % 5)})
    # High-withers small cohort: one mild rework among six -> must be held.
    for horse, p, rw, w in (
        ("HWG-1", 18.5, False, 170.2), ("HWG-2", 19.4, False, 172.6),
        ("HWG-3", 20.1, False, 169.8), ("HWG-4", 20.6, True, 174.1),
        ("HWG-5", 19.8, False, 171.5), ("HWG-6", 21.2, False, 176.3),
    ):
        rows.append({"rider_horse_id": horse, "group_slug": "G_HW_GOOD",
                     "pressure": p, "reworked": rw, "wither_height_cm": w})
    # High-withers small cohort: five severe/reworked -> system rolls back.
    for horse, p, w in (
        ("HWB-1", 26.5, 171.4), ("HWB-2", 28.2, 175.0), ("HWB-3", 27.0, 172.8),
        ("HWB-4", 29.5, 178.2), ("HWB-5", 27.6, 173.6),
    ):
        rows.append({"rider_horse_id": horse, "group_slug": "G_HW_BAD",
                     "pressure": p, "reworked": True, "wither_height_cm": w})
    # Larger group crossing the legacy rate ceiling.
    for i in range(12):
        rows.append({"group_slug": "G_BIG_BAD",
                     "pressure": 27.0 if i % 2 else 26.0,
                     "reworked": i < 3, "wither_height_cm": 160})
    return rows


def _to_psi(rows: list[dict]) -> list[dict]:
    return [
        {**r, "pressure": r["pressure"] / K, "pressure_unit": "PSI"}
        for r in rows
    ]


def _to_zero_reset_psi(psi_rows: list[dict], shift: float = 0.42) -> list[dict]:
    return [{**r, "pressure": r["pressure"] + shift} for r in psi_rows]


class TestUnitAndVarianceInvariance(unittest.TestCase):
    def test_unit_constants_and_conversions(self) -> None:
        self.assertAlmostEqual(K, 6.894757293168, places=10)
        self.assertAlmostEqual(convert_pressure(1.0, "PSI", "KPA"), K, places=12)
        self.assertAlmostEqual(convert_pressure(K, "KPA", "PSI"), 1.0, places=12)
        # Variance is quadratic in the unit scale.
        self.assertAlmostEqual(convert_variance(1.0, "PSI", "KPA"), K * K, places=9)
        self.assertAlmostEqual(convert_variance(4.0, "KPA", "PSI"), 4.0 / (K * K), places=9)

    def test_unbiased_variance_matches_statistics_and_is_zero_translation_invariant(self) -> None:
        import statistics

        stream = [14.2, 16.5, 19.1, 15.0, 21.3, 17.8, 18.9, 16.1]
        v_welford = unbiased_variance(stream)
        self.assertAlmostEqual(v_welford, statistics.variance(stream), places=12)
        # The repo's anchor-shifted estimator must agree.
        moments = summarize_pressure_moments(stream, moment_eps=1e-9)
        self.assertAlmostEqual(moments.unbiased_variance, v_welford, places=12)
        # Resetting the zero point by a large offset is a pure translation.
        for offset in (0.0, 5.0, 1e6, -1234.5):
            shifted = [x + offset for x in stream]
            self.assertAlmostEqual(
                unbiased_variance(shifted), v_welford, places=9,
                msg=f"zero reset offset={offset}",
            )
        # Huge-offset cancellation scenario from the watchdog sample.
        huge = [100000.0012, 100000.0015, 100000.0011, 100000.0014, 100000.0013]
        self.assertAlmostEqual(unbiased_variance(huge), statistics.variance(huge), places=9)

    def test_variance_roundtrip_psi_back_to_original_unit(self) -> None:
        stream = [14.2, 16.5, 19.1, 15.0, 21.3, 17.8, 18.9]
        var_kpa = unbiased_variance(stream)
        psi_stream = [x / K for x in stream]
        var_psi = unbiased_variance(psi_stream)
        var_back_kpa = convert_variance(var_psi, "PSI", "KPA")
        self.assertAlmostEqual(var_back_kpa, var_kpa, places=9)
        # Zero reset on top of the PSI encoding must not move variance either.
        zeroed_psi = [x + 0.37 for x in psi_stream]
        var_zero = convert_variance(unbiased_variance(zeroed_psi), "PSI", "KPA")
        self.assertAlmostEqual(var_zero, var_kpa, places=9)

    def test_batch_ranking_and_destinations_invariant_to_unit_and_zero_reset(self) -> None:
        rows_kpa = _kpa_batch()
        rows_psi = _to_psi(rows_kpa)
        shift = 0.42
        rows_zero = _to_zero_reset_psi(rows_psi, shift)

        rep_kpa = evaluate_batch({"trial_slug": "kpa", "records": rows_kpa})
        rep_psi = evaluate_batch(
            {"trial_slug": "psi", "pressure_unit": "PSI", "records": rows_psi}
        )
        rep_zero = evaluate_batch(
            {"trial_slug": "zero", "pressure_unit": "PSI",
             "zero_offset": shift, "records": rows_zero}
        )

        order_kpa = [e["group_slug"] for e in rep_kpa["ranking"]]
        order_psi = [e["group_slug"] for e in rep_psi["ranking"]]
        order_zero = [e["group_slug"] for e in rep_zero["ranking"]]
        self.assertEqual(order_kpa, order_psi)
        self.assertEqual(order_kpa, order_zero)
        self.assertEqual(
            rep_kpa["circuit_destinations"], rep_psi["circuit_destinations"]
        )
        self.assertEqual(
            rep_kpa["circuit_destinations"], rep_zero["circuit_destinations"]
        )

        kpa_by_group = {g["group_slug"]: g for g in rep_kpa["groups"]}
        psi_by_group = {g["group_slug"]: g for g in rep_psi["groups"]}
        zero_by_group = {g["group_slug"]: g for g in rep_zero["groups"]}
        self.assertEqual(set(kpa_by_group), set(psi_by_group))
        self.assertEqual(set(kpa_by_group), set(zero_by_group))
        for slug in kpa_by_group:
            gk, gp, gz = kpa_by_group[slug], psi_by_group[slug], zero_by_group[slug]
            self.assertAlmostEqual(gk["calibrated_risk"], gp["calibrated_risk"], places=8)
            self.assertAlmostEqual(gk["calibrated_risk"], gz["calibrated_risk"], places=8)
            self.assertAlmostEqual(
                gk["unbiased_variance_kpa"], gp["unbiased_variance_kpa"], places=6
            )
            self.assertEqual(gk["circuit_open"], gp["circuit_open"])
            self.assertEqual(gk["circuit_open"], gz["circuit_open"])
            self.assertEqual(gk["diag_code"], gp["diag_code"])
            self.assertEqual(gk["diag_code"], gz["diag_code"])
            self.assertEqual(gk["routed_saddler"], gp["routed_saddler"])
            self.assertEqual(gk["routed_saddler"], gz["routed_saddler"])

    def test_calibration_is_monotonic_and_ranking_preserved(self) -> None:
        from saddle_fit_ab.saddle_batch_eval import calibrate_risk

        scores = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95]
        for temp in (0.7, 1.0, 1.6):
            cal = [calibrate_risk(s, temp=temp) for s in scores]
            self.assertEqual(cal, sorted(cal))
            self.assertTrue(all(0.0 < c < 1.0 for c in cal))


class TestHighWithersEarlyStop(unittest.TestCase):
    def _objects(self, records: list[dict]):
        report = run_batch_evaluation(records)
        return report, {g.group_slug: g for g in report.result_objects}

    def test_small_high_withers_good_saddle_is_not_falsely_stopped(self) -> None:
        records = [
            {"rider_horse_id": f"HWG-{i}", "group_slug": "HW_SOFT",
             "pressure": p, "reworked": rw, "wither_height_cm": w}
            for i, (p, rw, w) in enumerate((
                (18.5, False, 170.2), (19.4, False, 172.6), (20.1, False, 169.8),
                (20.6, True, 174.1), (19.8, False, 171.5), (21.2, False, 176.3),
            ))
        ]
        report, by = self._objects(records)
        group = by["HW_SOFT"]
        self.assertFalse(group.circuit_open)
        self.assertEqual(group.decision, "KEEP")
        self.assertEqual(group.routed_saddler, "HW_SOFT")
        self.assertEqual(group.diag_code, CODE_HW_INSUFFICIENT)
        gate = group.evidence
        self.assertFalse(gate["gate_passed"])
        self.assertLess(gate["lower_bound"], 0.08)
        self.assertIsNone(group.early_stop["high_withers"]["first_trigger_record_index"])
        basis_text = "\n".join(group.basis)
        self.assertIn("高鬐甲", basis_text)
        self.assertIn("置信下界", basis_text)
        self.assertIn("证据不足", basis_text)
        # The report itself carries the system's written basis.
        self.assertTrue(report.serialize()["basis"])

    def test_small_high_withers_bad_saddle_rolls_back_with_evidence(self) -> None:
        records = [
            {"rider_horse_id": f"HWB-{i}", "group_slug": "HW_RIGID",
             "pressure": p, "reworked": True, "wither_height_cm": w}
            for i, (p, w) in enumerate((
                (26.5, 171.4), (28.2, 175.0), (27.0, 172.8),
                (29.5, 178.2), (27.6, 173.6),
            ))
        ]
        report, by = self._objects(records)
        group = by["HW_RIGID"]
        self.assertTrue(group.circuit_open)
        self.assertEqual(group.decision, "ROLLBACK")
        self.assertEqual(group.diag_code, CODE_HW_ROLLBACK)
        self.assertEqual(group.routed_saddler, "master_wool_flock_baseline")
        self.assertGreater(group.evidence["lower_bound"], 0.08)
        self.assertAlmostEqual(group.evidence["lower_bound"], 0.5493, places=3)
        # System timing: the boundary is first crossed at the 5th record.
        self.assertEqual(
            group.early_stop["high_withers"]["first_trigger_record_index"], 4
        )
        rollback = next(r for r in report.rollbacks if r["group_slug"] == "HW_RIGID")
        self.assertTrue(rollback["basis"])
        self.assertIn("HW_RIGID", report.circuit_destinations)

    def test_below_sample_floor_uses_warmup_code_and_keeps_saddle(self) -> None:
        records = [
            {"group_slug": "HW_TINY", "pressure": 27.0, "reworked": True, "wither_height_cm": 172},
            {"group_slug": "HW_TINY", "pressure": 28.0, "reworked": True, "wither_height_cm": 173},
            {"group_slug": "HW_TINY", "pressure": 18.0, "reworked": False, "wither_height_cm": 170},
            {"group_slug": "HW_TINY", "pressure": 19.0, "reworked": False, "wither_height_cm": 171},
        ]
        _, by = self._objects(records)
        group = by["HW_TINY"]
        self.assertFalse(group.circuit_open)
        self.assertEqual(group.diag_code, CODE_HW_WARMUP)
        self.assertEqual(group.routed_saddler, "HW_TINY")

    def test_evidence_bounds_are_statistically_correct(self) -> None:
        self.assertAlmostEqual(clopper_pearson_lower(5, 5, 0.05), 0.05 ** 0.2, places=4)
        self.assertAlmostEqual(clopper_pearson_lower(2, 6, 0.05), 0.06285, places=3)
        self.assertAlmostEqual(wilson_lower_bound(2, 6, 0.95), 0.09677, places=4)
        gate_weak = evaluate_evidence_gate(1, 6, 0.08, min_samples=5)
        self.assertFalse(gate_weak["gate_passed"])
        self.assertEqual(gate_weak["decision_code"], CODE_HW_INSUFFICIENT)
        gate_strong = evaluate_evidence_gate(5, 5, 0.08, min_samples=5)
        self.assertTrue(gate_strong["gate_passed"])
        self.assertEqual(gate_strong["decision_code"], CODE_HW_ROLLBACK)

    def test_sequential_guard_reports_earliest_decision_timing(self) -> None:
        from saddle_fit_ab.saddle_batch_eval import SequentialEarlyStopGuard

        policy = BatchEvalPolicy()
        bad = [
            {"group_slug": "G", "pressure": 26.5, "reworked": True, "wither_height_cm": 172},
            {"group_slug": "G", "pressure": 28.2, "reworked": True, "wither_height_cm": 175},
            {"group_slug": "G", "pressure": 27.0, "reworked": True, "wither_height_cm": 173},
            {"group_slug": "G", "pressure": 29.5, "reworked": True, "wither_height_cm": 178},
            {"group_slug": "G", "pressure": 27.6, "reworked": True, "wither_height_cm": 174},
        ]
        guard = SequentialEarlyStopGuard(policy)
        for i, raw in enumerate(bad):
            guard.observe(BatchRecord.from_dict(raw), i)
        decision = guard.decision()
        self.assertTrue(decision["rollback"])
        self.assertEqual(decision["trigger_index"], 4)


class TestTrialGroupIsolation(unittest.TestCase):
    def test_one_group_stream_failure_does_not_interrupt_others(self) -> None:
        def exploding_stream():
            yield {"group_slug": "EXPLODING", "pressure": 20.0}
            raise RuntimeError("group stream boom")

        def ok_a_stream():
            yield {"group_slug": "OK_A", "pressure": 15.0}
            yield {"group_slug": "OK_A", "pressure": 16.0}

        def ok_b_stream():
            yield {"group_slug": "OK_B", "pressure": 27.5, "reworked": True,
                   "wither_height_cm": 172}
            yield {"group_slug": "OK_B", "pressure": 28.5, "reworked": True,
                   "wither_height_cm": 174}

        report = run_grouped_trials(
            {
                "EXPLODING": exploding_stream(),
                "OK_A": ok_a_stream(),
                "OK_B": ok_b_stream(),
            },
            policy={"high_wither_min_samples": 2},
        )
        self.assertEqual(report.diag_code, CODE_BATCH_PARTIAL)
        statuses = {g.group_slug: g.status for g in report.result_objects}
        self.assertEqual(statuses["EXPLODING"], "error")
        self.assertEqual(statuses["OK_A"], "ok")
        self.assertEqual(statuses["OK_B"], "ok")
        self.assertEqual(len(report.isolated_failures), 1)
        self.assertIn("boom", report.isolated_failures[0]["error"])
        # Other groups still received their routing decisions.
        self.assertEqual(report.circuit_destinations["OK_A"], "OK_A")
        self.assertEqual(
            report.circuit_destinations["OK_B"], "master_wool_flock_baseline"
        )
        self.assertIn("EXPLODING", report.circuit_destinations)

    def test_persistence_callback_failure_is_contained_per_group(self) -> None:
        records = [
            {"group_slug": "ROLLER", "pressure": p, "reworked": True, "wither_height_cm": w}
            for p, w in ((26.5, 171), (28.2, 175), (27.0, 173), (29.5, 178), (27.6, 174))
        ] + [
            {"group_slug": "SAFE", "pressure": 16.0, "reworked": False, "wither_height_cm": 160}
            for _ in range(6)
        ]
        invoked: list[str] = []

        def callback(result) -> None:
            invoked.append(result.group_slug)
            if result.group_slug == "ROLLER":
                raise RuntimeError("CAS unavailable")

        report = run_batch_evaluation(records, persist_callback=callback)
        by = {g.group_slug: g for g in report.result_objects}
        self.assertEqual(invoked, ["ROLLER"])
        self.assertIsNotNone(by["ROLLER"].persist_error)
        self.assertIn("CAS unavailable", by["ROLLER"].persist_error or "")
        self.assertIsNone(by["SAFE"].persist_error)
        self.assertTrue(
            any(f["group_slug"] == "ROLLER" and f["stage"] == "persist"
                for f in report.isolated_failures)
        )
        # The failed persistence must not hide the rollback verdict.
        self.assertTrue(by["ROLLER"].circuit_open)
        self.assertEqual(report.diag_code, CODE_BATCH_PARTIAL)

    def test_flat_trial_rolls_back_one_group_while_others_continue(self) -> None:
        report = run_batch_evaluation(_kpa_batch())
        by = {g.group_slug: g for g in report.result_objects}
        self.assertEqual(report.group_count, 5)
        self.assertTrue(by["G_HW_BAD"].circuit_open)
        self.assertTrue(by["G_BIG_BAD"].circuit_open)
        for slug in ("G_STABLE", "G_VAR", "G_HW_GOOD"):
            self.assertFalse(by[slug].circuit_open, msg=slug)
        # Every group is present in the ranking and destination map.
        self.assertEqual(len(report.ranking), 5)
        self.assertEqual(set(report.circuit_destinations), set(by))


class TestPerformanceAndMemory(unittest.TestCase):
    def test_streaming_pass_is_at_most_70_percent_of_legacy_time(self) -> None:
        bm = benchmark_batch_evaluation(
            n_samples=60_000, n_groups=6, repeats=2, legacy_repeats=2
        )
        self.assertLessEqual(
            bm["time_ratio_streaming_over_legacy"], 0.70,
            msg=f"ratio={bm['time_ratio_streaming_over_legacy']} bm={bm}",
        )
        self.assertTrue(bm["meets_70_percent_target"])

    def test_peak_memory_does_not_grow_with_sample_count(self) -> None:
        peak_10k = measure_streaming_peak_memory(
            lambda: iter_batch_records(10_000, 6, seed=2611)
        )
        peak_80k = measure_streaming_peak_memory(
            lambda: iter_batch_records(80_000, 6, seed=2611)
        )
        growth = peak_80k / max(peak_10k, 1)
        self.assertLess(growth, 3.0, msg=f"peaks {peak_10k} -> {peak_80k}")
        self.assertLess(peak_80k, 2_000_000)

    def test_tracemalloc_direct_generator_scaling(self) -> None:
        def run(n: int) -> int:
            tracemalloc.start()
            try:
                report = run_batch_evaluation(iter_batch_records(n, 4, seed=7))
                _, peak = tracemalloc.get_traced_memory()
                self.assertEqual(report.group_count, 4)
                return int(peak)
            finally:
                tracemalloc.stop()

        p_small = run(5_000)
        p_large = run(50_000)
        self.assertLess(p_large / max(p_small, 1), 3.0)


class TestReportShapeAndEntryPoints(unittest.TestCase):
    def test_empty_batch_returns_empty_report(self) -> None:
        report = run_batch_evaluation([])
        self.assertEqual(report.total_records, 0)
        self.assertEqual(report.group_count, 0)
        self.assertEqual(report.serialize()["ranking"], [])

    def test_payload_envelope_and_both_access_styles(self) -> None:
        payload = {
            "trial_slug": "shape",
            "pressure_unit": "KPA",
            "records": [
                {"group_slug": "A", "pressure": 15.0},
                {"group_slug": "A", "pressure": 16.0},
                {"group_slug": "B", "pressure": 28.0, "reworked": True,
                 "wither_height_cm": 172},
                {"group_slug": "B", "pressure": 29.0, "reworked": True,
                 "wither_height_cm": 173},
                {"group_slug": "B", "pressure": 27.0, "reworked": True,
                 "wither_height_cm": 174},
                {"group_slug": "B", "pressure": 28.5, "reworked": True,
                 "wither_height_cm": 175},
                {"group_slug": "B", "pressure": 27.5, "reworked": True,
                 "wither_height_cm": 176},
            ],
            "policy": {"high_wither_min_samples": 5},
        }
        dict_report = evaluate_batch(payload)
        self.assertEqual(dict_report["trial_slug"], "shape")
        self.assertIn("ranking", dict_report)
        self.assertIn("circuit_destinations", dict_report)
        self.assertIn("basis", dict_report)
        # Object report supports attribute and dict-style access.
        obj_report = run_batch_evaluation(
            payload["records"],
            policy=BatchEvalPolicy.from_dict(payload["policy"]),
        )
        self.assertEqual(obj_report.diag_code, "BATCH_EVAL_OK")
        self.assertEqual(obj_report["group_count"], 2)
        self.assertTrue(any(g.group_slug == "B" and g.circuit_open
                            for g in obj_report.result_objects))

    def test_legacy_matches_streaming_ranking_and_destinations(self) -> None:
        sample_path = package_root_dir() / "sample_data" / "saddle_batch_trial.json"
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        stream = evaluate_batch(payload)
        legacy = legacy_batch_evaluate(payload["records"])
        self.assertEqual(
            [e["group_slug"] for e in stream["ranking"]],
            [e["group_slug"] for e in legacy["ranking"]],
        )
        self.assertEqual(
            stream["circuit_destinations"], legacy["circuit_destinations"]
        )
        gen_records = [dict(r) for r in list(iter_batch_records(3000, 4))]
        s2 = evaluate_batch({"records": gen_records})
        l2 = legacy_batch_evaluate(gen_records)
        self.assertEqual(
            [e["group_slug"] for e in s2["ranking"]],
            [e["group_slug"] for e in l2["ranking"]],
        )

    def test_legacy_telemetry_shapes_and_exotic_units(self) -> None:
        # Existing ReworkTelemetryRecord-style rows with unit-implied
        # peak_wither_psi fields and an ``arm`` identity alias.
        rows = [
            {"rider_horse_id": f"R{i}", "arm": "carbon_flex_tree",
             "peak_wither_psi": p, "reworked": rw}
            for i, (p, rw) in enumerate((
                (3.92, True), (3.85, True), (2.10, False), (2.05, False),
                (2.20, False), (2.15, False), (2.00, False), (2.25, False),
                (2.10, False), (2.08, False),
            ))
        ]
        report = evaluate_batch({"records": rows})
        group = report["groups"][0]
        self.assertEqual(group["group_slug"], "carbon_flex_tree")
        self.assertAlmostEqual(group["peak_pressure_kpa"], 3.92 * K, places=4)
        self.assertTrue(group["circuit_open"])
        # Unicode / spelled-out unit aliases resolve through the robust parser.
        exotic = run_batch_evaluation([
            {"group_slug": "X", "pressure": 3.55, "pressure_unit": "lbf/in²"},
            {"group_slug": "X", "pressure": 3.60, "pressure_unit": "lbf/in²"},
        ])
        self.assertAlmostEqual(
            exotic.result_objects[0].mean_pressure_kpa, 3.575 * K, places=3
        )
        # Unknown units are rejected as validation errors (ValueError family).
        with self.assertRaises(ValueError):
            run_batch_evaluation([{"group_slug": "X", "pressure": 1.0,
                                   "pressure_unit": "bar"}])
        # Positional tuple shorthand.
        tuple_report = run_batch_evaluation([
            ("T", 20.0, "KPA", False, 160.0),
            ("T", 21.0, "KPA", False, 161.0),
        ])
        self.assertEqual(tuple_report.result_objects[0].n_samples, 2)

    def test_alternative_import_paths(self) -> None:
        from saddle_fit_ab.batch_eval import evaluate_batch as short_evaluate
        from saddle_fit_ab.saddle_batch import run_batch_evaluation as alias_run
        from saddle_fit_ab.batch_evaluation import benchmark_batch_evaluation as bm_alias
        from saddle_fit_ab.saddle_batch_evaluation.service import (
            run_batch_evaluation as long_alias_run,
        )

        self.assertTrue(callable(short_evaluate))
        self.assertTrue(callable(alias_run))
        self.assertTrue(callable(bm_alias))
        self.assertIs(long_alias_run, alias_run)
        report = alias_run([{"group_slug": "X", "pressure": 15.0}])
        self.assertEqual(report.group_count, 1)
        self.assertEqual(report["diag_code"], "BATCH_EVAL_OK")

    def test_cli_batch_eval_sample_zero_reset_and_bench(self) -> None:
        root = package_root_dir()
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli_batch.sqlite")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "--catalog-db", db, "batch-eval",
                    "--records-json", str(root / "sample_data" / "saddle_batch_trial.json"),
                ])
            self.assertEqual(rc, 0)
            primary = json.loads(buf.getvalue())
            self.assertEqual(primary["total_records"], 49)
            self.assertEqual(primary["group_count"], 5)
            self.assertTrue(
                any(e["group_slug"] == "high_wither_rigid_tree" and e["circuit_open"]
                    for e in primary["ranking"])
            )

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main([
                    "--catalog-db", db, "batch-eval",
                    "--records-json",
                    str(root / "sample_data" / "saddle_batch_zero_reset.json"),
                ])
            self.assertEqual(rc2, 0)
            zero = json.loads(buf2.getvalue())
            self.assertEqual(
                [e["group_slug"] for e in primary["ranking"]],
                [e["group_slug"] for e in zero["ranking"]],
            )

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli_main([
                    "--catalog-db", db, "bench", "--samples", "20000", "--repeats", "1",
                ])
            self.assertEqual(rc3, 0)
            bench = json.loads(buf3.getvalue())
            self.assertIn("meets_70_percent_target", bench)
            self.assertIn("peak_memory_growth_ratio", bench)

    def test_http_batch_eval_endpoint_and_validation(self) -> None:
        root = package_root_dir()
        payload = json.loads(
            (root / "sample_data" / "saddle_batch_trial.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "http_batch.sqlite"
            status, body = handle_tack_request(
                "POST", "/tack/v2/batch-eval", payload, catalog_db=db
            )
            self.assertEqual(status, 200, msg=body)
            self.assertTrue(body["ok"])
            self.assertEqual(body["payload"]["group_count"], 5)
            self.assertIn("circuit_destinations", body["payload"])

            bad_status, bad_body = handle_tack_request(
                "POST", "/tack/v2/batch-eval",
                {"records": [{"pressure": 10.0}]},
                catalog_db=db,
            )
            self.assertEqual(bad_status, 400)
            self.assertFalse(bad_body["ok"])

            routes_status, routes = handle_tack_request("GET", "/routes", catalog_db=db)
            self.assertEqual(routes_status, 200)
            self.assertGreaterEqual(routes["meta"]["count"], 9)


class TestOrchestratorPersistence(unittest.TestCase):
    def test_batch_persists_rollback_groups_through_cas_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            orch = SaddleOrchestrator(catalog_db=Path(tmp) / "orch_batch.sqlite")
            payload = {
                "trial_slug": "persist_trial",
                "persist_circuits": True,
                "records": [
                    # Distinct layer key for the rollback high-withers group.
                    *[
                        {"group_slug": "HW_BAD_A", "layer_slug": "layer_a",
                         "pressure": p, "reworked": True, "wither_height_cm": w}
                        for p, w in (
                            (26.5, 171), (28.2, 175), (27.0, 173),
                            (29.5, 178), (27.6, 174),
                        )
                    ],
                    # Safe group on another layer must not be persisted.
                    *[
                        {"group_slug": "SAFE_B", "layer_slug": "layer_b",
                         "pressure": 16.0 + i * 0.2, "reworked": False,
                         "wither_height_cm": 160}
                        for i in range(6)
                    ],
                ],
            }
            out = orch.run_batch_payload(payload)
            persisted = {
                g["group_slug"]: g for g in out["groups"] if g.get("persisted_circuit")
            }
            self.assertIn("HW_BAD_A", persisted)
            row_a = orch.repo.load_circuit("layer_a")
            self.assertIsNotNone(row_a)
            self.assertTrue(row_a["circuit_open"])
            self.assertEqual(row_a["fallback_saddler"], "master_wool_flock_baseline")
            self.assertEqual(row_a["diag_code"], CODE_HW_ROLLBACK)
            self.assertIsNone(orch.repo.load_circuit("layer_b"))
            # The orchestrator still exposes the catalog degradation flag.
            self.assertIn("catalog_degraded", out)


if __name__ == "__main__":
    unittest.main()
