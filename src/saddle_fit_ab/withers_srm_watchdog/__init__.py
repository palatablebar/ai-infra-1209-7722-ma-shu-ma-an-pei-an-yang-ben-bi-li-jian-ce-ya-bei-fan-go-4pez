"""G-test SRM watchdog and anchor-shifted pressure variance monitor."""

from .contracts import PressureMomentReport, WatchdogAlert
from .service import RunningMomentTracker, evaluate_withers_srm, summarize_pressure_moments

__all__ = [
    "PressureMomentReport",
    "RunningMomentTracker",
    "WatchdogAlert",
    "evaluate_withers_srm",
    "summarize_pressure_moments",
]
