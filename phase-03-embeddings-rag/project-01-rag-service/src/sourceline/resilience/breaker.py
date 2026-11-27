"""Circuit breaker per dependency.

States: closed -> (failures exceed threshold) -> open -> (open seconds elapse) ->
half-open -> (one success) closed / (one failure) open.

The breaker is thread-unaware by design: the service is single-process async and
requests are sequential per dependency within an event loop tick. Tests drive it
directly.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from sourceline.resilience.errors import ClassifiedError, KIND_CIRCUIT_OPEN
from sourceline.resilience.retry import classify_exception

T = TypeVar("T")


class CircuitBreaker:
    """A failure-count circuit breaker with optional half-open probe."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        open_seconds: float = 30.0,
        half_open_max_calls: int = 1,
        now: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if open_seconds <= 0:
            raise ValueError("open_seconds must be positive")
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self.half_open_max_calls = half_open_max_calls
        self._now = now or time.monotonic
        self._failures = 0
        self._state = "closed"  # closed | open | half_open
        self._opened_at: float | None = None
        self._half_open_calls = 0

    @property
    def state(self) -> str:
        self._maybe_expire()
        return self._state

    @property
    def failures(self) -> int:
        return self._failures

    def _maybe_expire(self) -> None:
        if self._state == "open" and self._opened_at is not None:
            if self._now() - self._opened_at >= self.open_seconds:
                self._state = "half_open"
                self._half_open_calls = 0

    def _record_success(self) -> None:
        self._failures = 0
        if self._state == "half_open":
            self._state = "closed"
            self._opened_at = None
        elif self._state == "closed":
            self._state = "closed"

    def _record_failure(self) -> None:
        self._failures += 1
        if self._state == "half_open":
            self._open()
        elif self._failures >= self.failure_threshold:
            self._open()

    def _open(self) -> None:
        self._state = "open"
        self._opened_at = self._now()
        self._half_open_calls = 0

    def allow(self) -> bool:
        """Return True if a call may proceed; False if the breaker is open."""
        self._maybe_expire()
        if self._state == "open":
            return False
        if self._state == "half_open" and self._half_open_calls >= self.half_open_max_calls:
            return False
        return True

    def call(self, func: Callable[[], T]) -> T:
        """Run ``func``, recording success/failure; raise on circuit open."""
        if not self.allow():
            raise ClassifiedError(
                "circuit breaker is open",
                kind=KIND_CIRCUIT_OPEN,
                retryable=True,
            )
        if self._state == "half_open":
            self._half_open_calls += 1
        try:
            result = func()
        except BaseException as exc:
            classified = classify_exception(exc)
            if classified.retryable:
                self._record_failure()
            raise
        else:
            self._record_success()
            return result


__all__ = ["CircuitBreaker"]
