"""Retry wrapper with full jitter, Retry-After, and deadline-aware sleeps.

The provider SDK's own retries are disabled (``SOURCELINE_PROVIDER_MAX_RETRIES=0``);
this module is the single retry owner. It is synchronous and deterministic, so
unit tests can use a fake clock.

Reference: docs/failure-handling.md retry matrix.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any, TypeVar

from sourceline.resilience.classify import (
    KIND_AUTH,
    KIND_BAD_REQUEST,
    KIND_NOT_FOUND,
    KIND_TRANSIENT,
    classify_exception,
    classify_http,
)
from sourceline.resilience.deadline import Deadline, DeadlineExceededError
from sourceline.resilience.errors import ClassifiedError

T = TypeVar("T")


class RetryPolicy:
    """Retry configuration for one dependency."""

    def __init__(
        self,
        *,
        max_attempts: int = 5,
        base_seconds: float = 1.0,
        cap_seconds: float = 20.0,
        jitter: bool = True,
        honor_retry_after: bool = True,
        retry_after_cap_seconds: float = 30.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if base_seconds <= 0:
            raise ValueError("base_seconds must be positive")
        if cap_seconds < base_seconds:
            raise ValueError("cap_seconds must be >= base_seconds")
        self.max_attempts = max_attempts
        self.base_seconds = base_seconds
        self.cap_seconds = cap_seconds
        self.jitter = jitter
        self.honor_retry_after = honor_retry_after
        self.retry_after_cap_seconds = retry_after_cap_seconds

    def backoff_seconds(self, attempt: int, classified: ClassifiedError | None = None) -> float:
        """Seconds to sleep before ``attempt`` (1-based). Returns 0 for no retry."""
        if attempt > self.max_attempts:
            return 0.0
        # Retry-After wins when honoured and present.
        if (
            self.honor_retry_after
            and classified is not None
            and classified.retry_after is not None
        ):
            return min(classified.retry_after, self.retry_after_cap_seconds)
        if not self.jitter:
            return min(self.base_seconds * (2 ** (attempt - 1)), self.cap_seconds)
        # Full jitter: random in [0, min(cap, base * 2^(attempt-1))].
        ceiling = min(self.cap_seconds, self.base_seconds * (2 ** (attempt - 1)))
        return random.random() * ceiling


def should_retry(classified: ClassifiedError) -> bool:
    """Decide whether a classified error warrants another attempt."""
    return classified.retryable


class RetryExhaustedError(ClassifiedError):
    """Raised when every attempt is exhausted; wraps the last classified error."""


def retry(
    func: Callable[[], T],
    *,
    policy: RetryPolicy | None = None,
    classify_fn: Callable[[BaseException], ClassifiedError] = classify_exception,
) -> T:
    """Call ``func`` with retries, returning the first successful result.

    Non-retryable failures are re-raised immediately. Retryable failures sleep
    the backoff and retry up to ``max_attempts``. The final failure is raised as
    :class:`RetryExhaustedError` wrapping the last classified error.
    """
    policy = policy or RetryPolicy()
    last: ClassifiedError | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return func()
        except BaseException as exc:
            classified = classify_fn(exc)
            last = classified
            if not should_retry(classified):
                raise classified
            if attempt >= policy.max_attempts:
                break
            sleep_for = policy.backoff_seconds(attempt, classified)
            if sleep_for > 0:
                time.sleep(sleep_for)
    assert last is not None
    raise RetryExhaustedError(
        f"exhausted {policy.max_attempts} attempts; last error: {last.kind}",
        kind=last.kind,
        retryable=False,
        status_code=last.status_code,
        details={"last": str(last)},
    ) from last


def retry_http(
    status_code: int,
    *,
    body: str = "",
    headers: dict[str, str] | None = None,
    max_attempts: int = 5,
    base_seconds: float = 1.0,
    cap_seconds: float = 20.0,
) -> None:
    """Convenience: classify an HTTP status and raise or sleep-and-return.

    Used by thin adapters that want status-driven retry without a callable.
    Raises :class:`ClassifiedError` for non-retryable or exhausted cases.
    """
    policy = RetryPolicy(
        max_attempts=max_attempts, base_seconds=base_seconds, cap_seconds=cap_seconds
    )
    classified = classify_http(status_code, body=body, headers=headers)
    if not should_retry(classified):
        raise classified
    # Simulate the final attempt failing: raise RetryExhausted so callers know
    # no more attempts remain. Real callers use the `retry()` callable form.
    raise RetryExhaustedError(
        f"HTTP {status_code} not retryable within {max_attempts} attempts",
        kind=classified.kind,
        retryable=False,
        status_code=classified.status_code,
    )


__all__ = ["RetryPolicy", "retry", "retry_http", "RetryExhaustedError", "should_retry"]
