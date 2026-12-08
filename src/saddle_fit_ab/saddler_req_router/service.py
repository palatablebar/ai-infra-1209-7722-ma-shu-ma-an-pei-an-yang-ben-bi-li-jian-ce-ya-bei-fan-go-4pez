"""HMAC-SHA256 orthogonal layer hashing and bisect cumulative interval selection."""

from __future__ import annotations

import bisect
import hashlib
import hmac
import math
from typing import Any

from .contracts import (
    DisciplineKind,
    FittingOrder,
    MalformedFittingOrder,
    OrthoAssignment,
    OrthoLayerConfig,
)


def parse_fitting_order(raw: dict[str, Any] | FittingOrder) -> FittingOrder:
    """Parse and validate incoming equestrian fitting request."""
    if isinstance(raw, FittingOrder):
        order = raw
    else:
        rh_id = str(raw.get("rider_horse_id", "")).strip()
        club = str(raw.get("club_code", "")).strip()
        if not rh_id or not club:
            raise MalformedFittingOrder("rider_horse_id and club_code are mandatory")
        try:
            discipline = DisciplineKind(str(raw["discipline"]).strip().upper())
        except (KeyError, ValueError) as exc:
            raise MalformedFittingOrder(f"Invalid riding discipline: {raw.get('discipline')}") from exc
        order = FittingOrder(
            rider_horse_id=rh_id,
            club_code=club,
            discipline=discipline,
            wither_height_cm=float(raw["wither_height_cm"]),
            shoulder_angle_deg=float(raw["shoulder_angle_deg"]),
            gullet_width_mm=float(raw["gullet_width_mm"]),
            loin_length_mm=float(raw["loin_length_mm"]),
            epoch_sec=int(raw["epoch_sec"]),
            raw_affinities=tuple(float(v) for v in raw.get("raw_affinities", ())),
        )
    for num, label in (
        (order.wither_height_cm, "wither_height_cm"),
        (order.shoulder_angle_deg, "shoulder_angle_deg"),
        (order.gullet_width_mm, "gullet_width_mm"),
        (order.loin_length_mm, "loin_length_mm"),
    ):
        if not math.isfinite(num) or num <= 0.0:
            raise MalformedFittingOrder(f"{label} must be finite and positive")
    if order.epoch_sec < 0:
        raise MalformedFittingOrder("epoch_sec cannot be negative")
    return order


def determine_conformation_tier(order: FittingOrder) -> str:
    """Classify horse back conformation risk profile from wither height and gullet width."""
    if order.wither_height_cm >= 168.0 and order.gullet_width_mm <= 105.0:
        return "high_wither_narrow_tree"
    if order.shoulder_angle_deg <= 43.0 or order.loin_length_mm <= 440.0:
        return "steep_shoulder_short_back"
    return "balanced_sport_back"


def hmac_bucket_slot(
    rider_horse_id: str,
    layer_slug: str,
    hmac_secret: str,
    modulus: int = 10000,
) -> tuple[int, str]:
    """Compute orthogonal per-layer slot in [0, modulus) via HMAC-SHA256."""
    if modulus <= 0:
        raise MalformedFittingOrder("modulus must be positive")
    if not hmac_secret.strip():
        raise MalformedFittingOrder("hmac_secret must be non-empty")
    mac = hmac.new(
        hmac_secret.encode("utf-8"),
        f"{layer_slug}|{rider_horse_id}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    bucket = int.from_bytes(mac[:8], "big") % modulus
    return bucket, mac.hex()[:10]


def _build_cumulative_cuts(split_weights: dict[str, float], modulus: int) -> tuple[list[str], list[int]]:
    """Build exact integer cumulative cutpoints via largest-remainder apportionment."""
    arm_names = sorted(split_weights.keys())
    exact = [float(split_weights[name]) * modulus for name in arm_names]
    counts = [int(math.floor(val)) for val in exact]
    deficit = modulus - sum(counts)
    rank_idx = sorted(
        range(len(arm_names)),
        key=lambda idx: (-(exact[idx] - counts[idx]), arm_names[idx]),
    )
    for pos in range(deficit):
        counts[rank_idx[pos]] += 1
    cuts: list[int] = []
    running = 0
    for cnt in counts:
        running += cnt
        cuts.append(running)
    return arm_names, cuts


def assign_single_layer(
    order: FittingOrder,
    layer: OrthoLayerConfig,
    hmac_secret: str,
    modulus: int = 10000,
) -> OrthoAssignment:
    """Assign an order into one orthogonal layer using bisect_right over cumulative cuts."""
    layer.check_weights()
    bucket, mac_tag = hmac_bucket_slot(order.rider_horse_id, layer.layer_slug, hmac_secret, modulus)
    arm_names, cuts = _build_cumulative_cuts(layer.split_weights, modulus)
    arm_pos = bisect.bisect_right(cuts, bucket)
    if arm_pos >= len(arm_names):
        arm_pos = len(arm_names) - 1
    tier = determine_conformation_tier(order)
    return OrthoAssignment(
        rider_horse_id=order.rider_horse_id,
        layer_slug=layer.layer_slug,
        ortho_domain=layer.ortho_domain,
        bucket_idx=bucket,
        modulus=modulus,
        selected_arm=arm_names[arm_pos],
        hmac_tag=mac_tag,
        conformation_tier=tier,
    )


def assign_orthogonal_layers(
    raw_order: dict[str, Any] | FittingOrder,
    raw_layers: list[dict[str, Any] | OrthoLayerConfig],
    hmac_secret: str,
    modulus: int = 10000,
) -> dict[str, OrthoAssignment]:
    """Route a fitting order independently across all configured orthogonal layers."""
    order = parse_fitting_order(raw_order)
    parsed_layers = [
        item if isinstance(item, OrthoLayerConfig) else OrthoLayerConfig(**item)
        for item in raw_layers
    ]
    parsed_layers.sort(key=lambda cfg: (cfg.layer_order, cfg.layer_slug))
    return {
        layer.layer_slug: assign_single_layer(order, layer, hmac_secret, modulus)
        for layer in parsed_layers
    }
