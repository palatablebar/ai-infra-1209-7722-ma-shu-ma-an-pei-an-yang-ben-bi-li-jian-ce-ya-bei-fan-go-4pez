"""Orthogonal layer conflict solver and schedule sweep-line verifier."""

from .contracts import ConflictRuleSpec, OrthoMatrixVerdict
from .service import GulletOrthoMatrix, solve_ortho_conflicts, sweep_rule_windows

__all__ = [
    "ConflictRuleSpec",
    "GulletOrthoMatrix",
    "OrthoMatrixVerdict",
    "solve_ortho_conflicts",
    "sweep_rule_windows",
]
