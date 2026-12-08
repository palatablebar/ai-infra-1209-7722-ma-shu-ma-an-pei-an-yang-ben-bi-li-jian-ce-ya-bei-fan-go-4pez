"""Alias package for :mod:`saddle_fit_ab.saddle_batch_eval`.

The canonical implementation lives in the ``saddle_batch_eval`` package
(following the repository's per-subsystem ``contracts.py``/``service.py``
layout).  This package mirrors its public surface so callers using the longer
``saddle_batch_evaluation`` name, including its ``service``/``contracts``/
``units``/``statistics`` submodules, resolve to the same code.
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
    PressureUnit,
    SaddleBatchEvaluator,
    evaluate_batch,
    run_batch_evaluation,
)

__all__ = [name for name in dir() if not name.startswith("_")]
