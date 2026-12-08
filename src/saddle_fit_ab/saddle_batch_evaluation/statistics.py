"""Re-export alias for :mod:`saddle_fit_ab.saddle_batch_eval.statistics`."""

from __future__ import annotations

from saddle_fit_ab.saddle_batch_eval.statistics import *  # noqa: F401,F403
from saddle_fit_ab.saddle_batch_eval.statistics import (  # noqa: F401
    StreamingMoments,
    clopper_pearson_lower,
    evaluate_evidence_gate,
    unbiased_variance,
    wilson_lower_bound,
)
