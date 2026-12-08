"""Unit tests for gullet_ortho_matrix rule precedence and sweep-line collision checks."""

from __future__ import annotations

import unittest

from saddle_fit_ab.gullet_ortho_matrix.contracts import (
    ConflictRuleSpec,
    StaleOrthoMatrixSnapshot,
)
from saddle_fit_ab.gullet_ortho_matrix.service import (
    GulletOrthoMatrix,
    solve_ortho_conflicts,
    sweep_rule_windows,
)
from saddle_fit_ab.saddle_exp_registry.contracts import ManifestVersion
from saddle_fit_ab.saddler_req_router.contracts import (
    DisciplineKind,
    FittingOrder,
    OrthoAssignment,
)


def _fit_order(**kwargs) -> FittingOrder:
    base = dict(
        rider_horse_id="RH-M-1",
        club_code="EQ-CD-1",
        discipline=DisciplineKind.EVENTING,
        wither_height_cm=170.0,
        shoulder_angle_deg=44.5,
        gullet_width_mm=102.0,
        loin_length_mm=475.0,
        epoch_sec=1765100500,
        raw_affinities=(0.5, 2.0),
    )
    base.update(kwargs)
    return FittingOrder(**base)


def _ortho_assignments() -> dict[str, OrthoAssignment]:
    return {
        "gullet_tree_layer": OrthoAssignment(
            rider_horse_id="RH-M-1",
            layer_slug="gullet_tree_layer",
            ortho_domain="tree_geometry",
            bucket_idx=7400,
            modulus=10000,
            selected_arm="carbon_flex_tree",
            hmac_tag="aaa111",
            conformation_tier="high_wither_narrow_tree",
        ),
        "flocking_pad_layer": OrthoAssignment(
            rider_horse_id="RH-M-1",
            layer_slug="flocking_pad_layer",
            ortho_domain="panel_cushion",
            bucket_idx=6800,
            modulus=10000,
            selected_arm="memory_wool_hybrid",
            hmac_tag="bbb222",
            conformation_tier="high_wither_narrow_tree",
        ),
    }


class TestGulletOrthoMatrix(unittest.TestCase):
    def test_shuffled_rules_produce_identical_verdict(self) -> None:
        order = _fit_order()
        assigns = _ortho_assignments()
        low_rule = ConflictRuleSpec(
            rule_slug="LOW_PRECEDENCE",
            precedence_rank=30,
            layer_slug="gullet_tree_layer",
            suppressed_arms=(),
            disciplines=("EVENTING",),
        )
        high_rule = ConflictRuleSpec(
            rule_slug="HIGH_WITHER_SUPPRESS",
            precedence_rank=95,
            layer_slug="gullet_tree_layer",
            suppressed_arms=("carbon_flex_tree",),
            min_wither_cm=168.0,
        )
        v1 = solve_ortho_conflicts(order, assigns, [low_rule, high_rule], cfg_sha256="sha1")
        v2 = solve_ortho_conflicts(order, assigns, [high_rule, low_rule], cfg_sha256="sha1")
        self.assertEqual(v1.top_rule_slug, "HIGH_WITHER_SUPPRESS")
        self.assertEqual(v1.top_rule_slug, v2.top_rule_slug)
        self.assertEqual(v1.final_layer_arms, v2.final_layer_arms)
        self.assertEqual(v1.final_layer_arms["gullet_tree_layer"], "baseline")

    def test_independent_orthogonal_layers_preserve_unblocked_treatments(self) -> None:
        order = _fit_order(wither_height_cm=160.0, gullet_width_mm=115.0)
        assigns = _ortho_assignments()
        verdict = solve_ortho_conflicts(order, assigns, [], cfg_sha256="sha2")
        self.assertEqual(verdict.final_layer_arms["gullet_tree_layer"], "carbon_flex_tree")
        self.assertEqual(verdict.final_layer_arms["flocking_pad_layer"], "memory_wool_hybrid")

    def test_sweepline_adjacent_half_open_windows_do_not_collide(self) -> None:
        r1 = ConflictRuleSpec(rule_slug="W1", precedence_rank=10, layer_slug="gullet_tree_layer", valid_from_sec=1000, valid_until_sec=2000)
        r2 = ConflictRuleSpec(rule_slug="W2", precedence_rank=20, layer_slug="gullet_tree_layer", valid_from_sec=2000, valid_until_sec=3000)
        self.assertEqual(sweep_rule_windows([r1, r2]), ())

    def test_sweepline_detects_overlapping_rule_windows(self) -> None:
        r1 = ConflictRuleSpec(rule_slug="W1", precedence_rank=10, layer_slug="gullet_tree_layer", valid_from_sec=1000, valid_until_sec=2200)
        r2 = ConflictRuleSpec(rule_slug="W2", precedence_rank=20, layer_slug="gullet_tree_layer", valid_from_sec=1800, valid_until_sec=3000)
        hits = sweep_rule_windows([r1, r2])
        self.assertEqual(len(hits), 1)
        self.assertIn("W1<->W2", hits[0])
        verdict = solve_ortho_conflicts(_fit_order(), _ortho_assignments(), [r1, r2], cfg_sha256="sha3")
        self.assertEqual(verdict.diag_code, "RULE_WINDOW_COLLISION")

    def test_matrix_rejects_stale_manifest_sha(self) -> None:
        manifest = ManifestVersion(
            manifest_slug="m1",
            version_seq=1,
            valid_from_sec=100,
            valid_until_sec=900,
            hmac_secret="sec",
            conflict_rules=({"rule_slug": "R1", "precedence_rank": 50, "layer_slug": "gullet_tree_layer"},),
        )
        matrix = GulletOrthoMatrix()
        matrix.sync_manifest(manifest, "sha_v1")
        with self.assertRaises(StaleOrthoMatrixSnapshot):
            matrix.verify_sha_current("sha_v2")

    def test_circuit_fallback_overrides_layer_arm(self) -> None:
        manifest = ManifestVersion(
            manifest_slug="m1",
            version_seq=2,
            valid_from_sec=100,
            valid_until_sec=1767225600,
            hmac_secret="sec",
            circuit_fallbacks={"gullet_tree_layer": "master_wool_flock_baseline"},
        )
        matrix = GulletOrthoMatrix()
        verdict = matrix.arbitrate(_fit_order(), _ortho_assignments(), manifest, "sha_v2")
        self.assertEqual(verdict.final_layer_arms["gullet_tree_layer"], "master_wool_flock_baseline")


if __name__ == "__main__":
    unittest.main()
