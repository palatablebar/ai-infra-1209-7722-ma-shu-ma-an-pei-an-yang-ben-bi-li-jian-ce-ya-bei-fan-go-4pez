#!/usr/bin/env python3
"""Generate deterministic PSI batch-evaluation sample payloads.

Emits:
  - sample_data/saddle_batch_trial.json
      Same physical telemetry encoded in PSI (the unit migration scenario).
  - sample_data/saddle_batch_zero_reset.json
      The same batch after a pressure-sensor zero reset: every PSI reading is
      shifted by ``ZERO_SHIFT_PSI`` and the envelope carries ``zero_offset`` so
      the evaluator restores canonical kPa coordinates.

Run from the repository root:  python3 scripts/generate_batch_sample.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from saddle_fit_ab.saddle_batch_eval.units import KPA_PER_PSI  # noqa: E402

OUT_DIR = ROOT / "sample_data"
ZERO_SHIFT_PSI = 0.42  # arbitrary sensor zero-point shift in PSI


def psi(kpa: float) -> float:
    return round(kpa / KPA_PER_PSI, 4)


def rec(
    horse: str,
    group: str,
    kpa_pressure: float,
    *,
    reworked: bool = False,
    wither_cm: float | None = None,
    layer: str | None = None,
) -> dict:
    row = {
        "rider_horse_id": horse,
        "group_slug": group,
        "pressure": psi(kpa_pressure),
        "pressure_unit": "PSI",
        "reworked": bool(reworked),
    }
    if wither_cm is not None:
        row["wither_height_cm"] = wither_cm
    if layer is not None:
        row["layer_slug"] = layer
    return row


def build_records() -> list[dict]:
    records: list[dict] = []

    # 1) Stable baseline saddle: 14 healthy fittings, low pressures.
    baseline_pressures = [15.2, 16.0, 16.8, 17.1, 17.5, 17.9, 18.2, 18.6,
                          19.0, 19.3, 19.7, 20.1, 18.8, 17.4]
    for i, p in enumerate(baseline_pressures):
        records.append(rec(
            f"RH-BASE-{i + 1:02d}", "master_wool_flock_baseline", p,
            wither_cm=round(150.0 + (i % 16) + 0.3, 1),
            layer="flocking_pad_layer",
        ))

    # 2) Memory wool hybrid: 14 fittings, one rework (1/14 = 7.1% <= 8%).
    hybrid_pressures = [17.0, 17.8, 18.4, 18.9, 19.2, 19.6, 20.0, 20.4,
                        20.8, 21.1, 21.5, 21.9, 22.2, 21.0]
    for i, p in enumerate(hybrid_pressures):
        reworked = i == 13  # the 21.0 kPa fitting ended in a rework
        wither = 160.0 + (i % 9)
        records.append(rec(
            f"RH-HYBRID-{i + 1:02d}", "memory_wool_hybrid", p,
            reworked=reworked, wither_cm=round(wither + 0.2, 1),
            layer="flocking_pad_layer",
        ))

    # 3) Carbon flex tree: the ten rework telemetry events in PSI.  Three
    #    severe peaks + reworks drive the whole-group rate gate (3/10 > 8%).
    carbon_events = [
        ("RH-CARB-R01", 28.4, True),
        ("RH-CARB-R02", 26.9, True),
        ("RH-CARB-R03", 14.2, False),
        ("RH-CARB-R04", 27.1, True),
        ("RH-CARB-R05", 15.8, False),
        ("RH-CARB-R06", 16.3, False),
        ("RH-CARB-R07", 14.9, False),
        ("RH-CARB-R08", 15.1, False),
        ("RH-CARB-R09", 13.7, False),
        ("RH-CARB-R10", 14.5, False),
    ]
    for horse, p, reworked in carbon_events:
        records.append(rec(
            horse, "carbon_flex_tree", p, reworked=reworked,
            wither_cm=162.0 + (int(horse[-2:]) % 12),
            layer="gullet_tree_layer",
        ))

    # 4) High-withers soft pad: small cohort n=6, only one mild rework and no
    #    pressure over the 24.5 kPa guard -> evidence gate must suppress the
    #    early stop and keep the usable saddle type.
    hw_soft = [
        ("RH-HWSOFT-01", 18.5, False, 170.2),
        ("RH-HWSOFT-02", 19.4, False, 172.6),
        ("RH-HWSOFT-03", 20.1, False, 169.8),
        ("RH-HWSOFT-04", 20.6, True, 174.1),
        ("RH-HWSOFT-05", 19.8, False, 171.5),
        ("RH-HWSOFT-06", 21.2, False, 176.3),
    ]
    for horse, p, reworked, wither in hw_soft:
        records.append(rec(
            horse, "high_wither_soft_pad", p, reworked=reworked,
            wither_cm=wither, layer="flocking_pad_layer",
        ))

    # 5) High-withers rigid tree: n=5, all severe/reworked -> the system's
    #    evidence gate (Clopper-Pearson lower bound > 8%) rolls back early.
    hw_bad = [
        ("RH-HWBAD-01", 26.5, 171.4),
        ("RH-HWBAD-02", 28.2, 175.0),
        ("RH-HWBAD-03", 27.0, 172.8),
        ("RH-HWBAD-04", 29.5, 178.2),
        ("RH-HWBAD-05", 27.6, 173.6),
    ]
    for horse, p, wither in hw_bad:
        records.append(rec(
            horse, "high_wither_rigid_tree", p, reworked=True,
            wither_cm=wither, layer="gullet_tree_layer",
        ))

    return records


def main() -> int:
    records = build_records()
    primary = {
        "trial_slug": "equine_winter_batch_psi_2026",
        "description": "配鞍批量评估 PSI 迁移样例：同一试验五个鞍型组，含高鬐甲小样本早停守卫场景",
        "pressure_unit": "PSI",
        "zero_offset": 0.0,
        "records": records,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    primary_path = OUT_DIR / "saddle_batch_trial.json"
    primary_path.write_text(
        json.dumps(primary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    zero_records = []
    for row in records:
        shifted = dict(row)
        shifted["pressure"] = round(float(row["pressure"]) + ZERO_SHIFT_PSI, 4)
        zero_records.append(shifted)
    zero_payload = {
        "trial_slug": "equine_winter_batch_psi_zero_reset_2026",
        "description": (
            "测压零点重设样例：PSI 读数整体平移 +0.42，envelope.zero_offset 记录零点偏移，"
            "评估器还原 KPA 坐标后排名与熔断去向须与 saddle_batch_trial.json 完全一致"
        ),
        "pressure_unit": "PSI",
        "zero_offset": ZERO_SHIFT_PSI,
        "records": zero_records,
    }
    zero_path = OUT_DIR / "saddle_batch_zero_reset.json"
    zero_path.write_text(
        json.dumps(zero_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {primary_path} ({len(records)} records)")
    print(f"wrote {zero_path} ({len(zero_records)} records, zero shift {ZERO_SHIFT_PSI} PSI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
