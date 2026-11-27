"""Timing helpers: per-stage request timers with monotonic clocks.

Used by the query path to record embed/retrieve/assemble/generate/validate
latency without depending on a tracing framework.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator


class StageTimer:
    """Records elapsed milliseconds for a named stage."""

    def __init__(self) -> None:
        self._start = time.monotonic()

    def elapsed_ms(self) -> int:
        return max(0, int((time.monotonic() - self._start) * 1000))

    def lap(self) -> int:
        """Return elapsed so far and restart the clock."""
        elapsed = self.elapsed_ms()
        self._start = time.monotonic()
        return elapsed


@contextmanager
def timed(stage: str, sink: dict[str, int]) -> Generator[None, None, None]:
    """Context manager that records a stage's elapsed ms into ``sink[stage]``."""
    timer = StageTimer()
    try:
        yield
    finally:
        sink[stage] = timer.elapsed_ms()


__all__ = ["StageTimer", "timed"]
