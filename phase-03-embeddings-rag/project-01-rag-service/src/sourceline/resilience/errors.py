"""Error taxonomy for the resilience layer.

Providers and external dependencies are classified into retryable / non-retryable
kinds so the internal retry wrapper (not the provider SDK) owns backoff policy.
"""

from __future__ import annotations

from typing import Any

from sourceline.errors import (
    DeadlineExceededError,
    SourcelineError,
    UpstreamDependencyError,
    UpstreamUnavailableError,
)


class ResilienceError(SourcelineError):
    """Base for resilience-layer failures."""


class ClassifiedError(SourcelineError):
    """An upstream failure with a classified kind and retryable flag."""

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        retryable: bool,
        status_code: int | None = None,
        retry_after: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, details=details)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


# Error kinds emitted by the classifier.
KIND_TRANSIENT = "transient"      # 5xx, 429, network, timeout
KIND_RATE_LIMIT = "rate_limit"    # 429 specifically
KIND_AUTH = "auth"                # 401/403 - never retry
KIND_BAD_REQUEST = "bad_request"  # 400/422 - never retry
KIND_NOT_FOUND = "not_found"      # 404 - never retry
KIND_DEADLINE = "deadline"        # client deadline exceeded
KIND_CIRCUIT_OPEN = "circuit_open"  # breaker is open
KIND_UNKNOWN = "unknown"


__all__ = [
    "ResilienceError",
    "ClassifiedError",
    "KIND_TRANSIENT",
    "KIND_RATE_LIMIT",
    "KIND_AUTH",
    "KIND_BAD_REQUEST",
    "KIND_NOT_FOUND",
    "KIND_DEADLINE",
    "KIND_CIRCUIT_OPEN",
    "KIND_UNKNOWN",
    "DeadlineExceededError",
    "SourcelineError",
    "UpstreamDependencyError",
    "UpstreamUnavailableError",
]
