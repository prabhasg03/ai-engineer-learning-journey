"""Monotonic deadline budget for bounding outbound calls.

A deadline is a point in time after which no more work should be attempted. It
is shared across the retry/sleep/budget arithmetic so a request never exceeds its
overall time budget, even across retries.
"""

from __future__ import annotations

import time


class DeadlineExceededError(TimeoutError):
    """Raised when the monotonic budget expires during processing."""


class Deadline:
    """A monotonic time budget with an optional fixed expiry."""

    def __init__(self, *, timeout_seconds: float | None = None, deadline_at: float | None = None) -> None:
        if timeout_seconds is not None and deadline_at is not None:
            raise ValueError("specify either timeout_seconds or deadline_at, not both")
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._start = time.monotonic()
        self._deadline_at = (
            deadline_at if deadline_at is not None else self._start + timeout_seconds
        )

    @property
    def remaining(self) -> float:
        """Seconds left before the deadline, floored at 0."""
        return max(0.0, self._deadline_at - time.monotonic())

    @property
    def expired(self) -> bool:
        return self.remaining <= 0.0

    def check(self) -> None:
        """Raise :class:`DeadlineExceededError` if the budget is exhausted."""
        if self.expired:
            raise DeadlineExceededError(
                f"deadline expired after {self._deadline_at - self._start:.3f}s budget"
            )

    def sleep(self, seconds: float) -> bool:
        """Sleep for at most ``seconds`` without crossing the deadline.

        Returns ``True`` if the full sleep completed, ``False`` if the deadline
        interrupted it early.
        """
        self.check()
        if seconds <= 0:
            return True
        to_sleep = min(seconds, self.remaining)
        if to_sleep <= 0:
            return False
        time.sleep(to_sleep)
        return not self.expired


__all__ = ["Deadline", "DeadlineExceededError"]
