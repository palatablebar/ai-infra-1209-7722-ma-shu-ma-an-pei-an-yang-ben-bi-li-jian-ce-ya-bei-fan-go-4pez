"""Unit tests for saddler_req_router HMAC orthogonal bucketing."""

from __future__ import annotations

import unittest

from saddle_fit_ab.saddler_req_router.contracts import (
    DisciplineKind,
    MalformedFittingOrder,
    OrthoLayerConfig,
)
from saddle_fit_ab.saddler_req_router.service import (
    assign_orthogonal_layers,
    determine_conformation_tier,
    hmac_bucket_slot,
    parse_fitting_order,
)


def _horse_req(**kwargs) -> dict:
    payload = {
        "rider_horse_id": "RH-TEST-01",
        "club_code": "EQ-BJ-01",
        "discipline": "DRESSAGE",
        "wither_height_cm": 163.0,
        "shoulder_angle_deg": 45.5,
        "gullet_width_mm": 112.0,
        "loin_length_mm": 472.0,
        "epoch_sec": 1765100100,
        "raw_affinities": [0.7, 2.2, 0.3],
    }
    payload.update(kwargs)
    return payload


class TestSaddlerReqRouter(unittest.TestCase):
    def test_hmac_orthogonal_assignment_repeatable(self) -> None:
        layers = [
            OrthoLayerConfig(layer_slug="gullet_tree_layer", layer_order=1, split_weights={"baseline": 0.5, "carbon_flex_tree": 0.5}),
            OrthoLayerConfig(layer_slug="flocking_pad_layer", layer_order=2, split_weights={"baseline": 0.5, "memory_wool_hybrid": 0.5}),
        ]
        run_a = assign_orthogonal_layers(_horse_req(), layers, hmac_secret="key_a")
        run_b = assign_orthogonal_layers(_horse_req(), layers, hmac_secret="key_a")
        self.assertEqual(run_a["gullet_tree_layer"].bucket_idx, run_b["gullet_tree_layer"].bucket_idx)
        self.assertEqual(run_a["flocking_pad_layer"].selected_arm, run_b["flocking_pad_layer"].selected_arm)

    def test_orthogonal_layers_hash_independently(self) -> None:
        b1, _ = hmac_bucket_slot("RH-TEST-01", "gullet_tree_layer", "key_a", 10000)
        b2, _ = hmac_bucket_slot("RH-TEST-01", "flocking_pad_layer", "key_a", 10000)
        self.assertNotEqual(b1, b2)

    def test_conformation_tier_classification(self) -> None:
        high_wither = parse_fitting_order(_horse_req(wither_height_cm=171.0, gullet_width_mm=101.0))
        steep = parse_fitting_order(_horse_req(shoulder_angle_deg=41.0))
        balanced = parse_fitting_order(_horse_req())
        self.assertEqual(determine_conformation_tier(high_wither), "high_wither_narrow_tree")
        self.assertEqual(determine_conformation_tier(steep), "steep_shoulder_short_back")
        self.assertEqual(determine_conformation_tier(balanced), "balanced_sport_back")

    def test_invalid_discipline_or_negative_measure_rejected(self) -> None:
        with self.assertRaises(MalformedFittingOrder):
            parse_fitting_order(_horse_req(discipline="POLO_UNKNOWN"))
        with self.assertRaises(MalformedFittingOrder):
            parse_fitting_order(_horse_req(wither_height_cm=-10.0))
        with self.assertRaises(MalformedFittingOrder):
            parse_fitting_order(_horse_req(rider_horse_id=""))

    def test_layer_split_weights_must_sum_to_unity(self) -> None:
        bad = OrthoLayerConfig(layer_slug="bad_layer", layer_order=1, split_weights={"a": 0.4, "b": 0.3})
        with self.assertRaises(MalformedFittingOrder):
            bad.check_weights()

    def test_orthogonal_layers_remain_uncorrelated_over_population(self) -> None:
        layers = [
            OrthoLayerConfig(layer_slug="gullet_tree_layer", layer_order=1, split_weights={"baseline": 0.5, "carbon_flex_tree": 0.5}),
            OrthoLayerConfig(layer_slug="flocking_pad_layer", layer_order=2, split_weights={"baseline": 0.5, "memory_wool_hybrid": 0.5}),
        ]
        joint = {(a, b): 0 for a in ("baseline", "carbon_flex_tree") for b in ("baseline", "memory_wool_hybrid")}
        for idx in range(400):
            res = assign_orthogonal_layers(_horse_req(rider_horse_id=f"RH-{idx:04d}"), layers, hmac_secret="ortho_sec")
            joint[(res["gullet_tree_layer"].selected_arm, res["flocking_pad_layer"].selected_arm)] += 1
        for cell_count in joint.values():
            self.assertGreater(cell_count, 65)


if __name__ == "__main__":
    unittest.main()
