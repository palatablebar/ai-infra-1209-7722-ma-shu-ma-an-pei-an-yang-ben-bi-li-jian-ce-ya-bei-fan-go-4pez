"""Re-export alias for :mod:`saddle_fit_ab.saddle_batch_eval.service`."""

from __future__ import annotations

from saddle_fit_ab.saddle_batch_eval.service import *  # noqa: F401,F403
from saddle_fit_ab.saddle_batch_eval.service import (  # noqa: F401
    BatchTrialRunner,
    SaddleBatchEvaluator,
    evaluate_batch,
    legacy_batch_evaluate,
    run_batch_evaluation,
    benchmark_batch_evaluation,
)
