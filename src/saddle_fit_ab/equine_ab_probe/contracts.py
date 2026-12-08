"""Contracts for equine cohort guardrail evaluation and calibration metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ProbeInputMismatch(ValueError):
    """Raised when target labels, score arrays, or OOD flags differ in length."""


@dataclass(frozen=True)
class EquineProbeSummary:
    """Comprehensive cohort evaluation report safe under zero-positive cohorts."""

    total_cases: int
    pos_cases: int
    neg_cases: int
    pred_pos_cases: int
    cohort_status: str
    accuracy: float
    precision: float
    recall: float
    macro_f1: float
    micro_f1: float
    mcc: float
    pr_auc: float
    uncalibrated_ece: float
    calibrated_ece: float
    ece_gain: float
    ood_blocked_total: int

    def serialize(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "pos_cases": self.pos_cases,
            "neg_cases": self.neg_cases,
            "pred_pos_cases": self.pred_pos_cases,
            "cohort_status": self.cohort_status,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "macro_f1": self.macro_f1,
            "micro_f1": self.micro_f1,
            "mcc": self.mcc,
            "pr_auc": self.pr_auc,
            "uncalibrated_ece": self.uncalibrated_ece,
            "calibrated_ece": self.calibrated_ece,
            "ece_gain": self.ece_gain,
            "ood_blocked_total": self.ood_blocked_total,
        }
