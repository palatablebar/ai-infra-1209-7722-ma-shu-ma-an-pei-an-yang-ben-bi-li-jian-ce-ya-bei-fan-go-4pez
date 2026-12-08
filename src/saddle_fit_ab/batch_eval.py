"""Convenience alias for :mod:`saddle_fit_ab.saddle_batch_eval`.

The batch evaluation subsystem lives in the ``saddle_batch_eval`` package
(following the repository's per-subsystem layout); this module re-exports its
public API for callers that import the shorter ``saddle_fit_ab.batch_eval``
path.
"""

from __future__ import annotations

from saddle_fit_ab.saddle_batch_eval import *  # noqa: F401,F403
from saddle_fit_ab.saddle_batch_eval import (  # noqa: F401
    BatchEvalError,
    BatchEvalPolicy,
    BatchRecord,
    BatchTrialReport,
    BatchTrialRunner,
    GroupBatchResult,
    SaddleBatchEvaluator,
    evaluate_batch,
    legacy_batch_evaluate,
    run_batch_evaluation,
)

__all__ = [name for name in dir() if not name.startswith("_")]
