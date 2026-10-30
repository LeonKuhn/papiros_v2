"""Collection of shared functions shared across modules."""

from datetime import timedelta
from time import monotonic

def estimate_eta(started, completed, total):
    """
    Estimate remaining time of a task, based on its starting time (a time.monotonic object), the number of completed steps, and number of total steps.
    """

    if completed == 0:
        return "--:--:--"
    remaining = (monotonic() - started) / completed * (total - completed)
    return str(timedelta(seconds=int(remaining)))