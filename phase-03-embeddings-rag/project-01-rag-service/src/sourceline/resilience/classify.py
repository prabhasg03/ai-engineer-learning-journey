"""Classify provider and dependency failures into retryable kinds.

The classifier turns HTTP status codes, exceptions, and provider error bodies into
a :class:`ClassifiedError` with a stable ``kind`` and ``retryable`` flag. It never
does I/O and is pure, so it can be unit-tested without the network.

Reference: docs/failure-handling.md retry matrix.
"""

from __future__ import annotations

import socket
from typing import Any

import psycopg

from sourceline.resilience.errors import (
    ClassifiedError,
    KIND_AUTH,
    KIND_BAD_REQUEST,
    KIND_CIRCUIT_OPEN,
    KIND_DEADLINE,
    KIND_NOT_FOUND,
    KIND_RATE_LIMIT,
    KIND_TRANSIENT,
    KIND_UNKNOWN,
)

# HTTP status codes that are always safe to retry (idempotent reads / transient).
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
# 4xx codes that are never retried (client errors).
NON_RETRYABLE_CLIENT_STATUS = {400, 401, 403, 404, 409, 422}


def classify_http(
    status_code: int,
    *,
    body: str = "",
    headers: dict[str, str] | None = None,
) -> ClassifiedError:
    """Classify an HTTP response into a :class:`ClassifiedError`."""
    headers = headers or {}
    retry_after = _parse_retry_after(headers.get("Retry-After"))

    if status_code == 429:
        return ClassifiedError(
            f"HTTP {status_code}: rate limited",
            kind=KIND_RATE_LIMIT,
            retryable=True,
            status_code=status_code,
            retry_after=retry_after,
            details={"body": body[:200]},
        )
    if status_code in RETRYABLE_STATUS:
        return ClassifiedError(
            f"HTTP {status_code}: transient server error",
            kind=KIND_TRANSIENT,
            retryable=True,
            status_code=status_code,
            retry_after=retry_after,
            details={"body": body[:200]},
        )
    if status_code in {401, 403}:
        return ClassifiedError(
            f"HTTP {status_code}: authentication/authorization failure",
            kind=KIND_AUTH,
            retryable=False,
            status_code=status_code,
            details={"body": body[:200]},
        )
    if status_code in {400, 422}:
        return ClassifiedError(
            f"HTTP {status_code}: bad request",
            kind=KIND_BAD_REQUEST,
            retryable=False,
            status_code=status_code,
            details={"body": body[:200]},
        )
    if status_code == 404:
        return ClassifiedError(
            f"HTTP {status_code}: not found",
            kind=KIND_NOT_FOUND,
            retryable=False,
            status_code=status_code,
            details={"body": body[:200]},
        )
    if status_code == 409:
        return ClassifiedError(
            f"HTTP {status_code}: conflict",
            kind=KIND_TRANSIENT,
            retryable=True,
            status_code=status_code,
            details={"body": body[:200]},
        )
    # Any other status is treated conservatively as non-retryable client error
    # when it's a 4xx, transient when it's a 5xx.
    if 400 <= status_code < 500:
        return ClassifiedError(
            f"HTTP {status_code}: client error",
            kind=KIND_BAD_REQUEST,
            retryable=False,
            status_code=status_code,
        )
    if 500 <= status_code < 600:
        return ClassifiedError(
            f"HTTP {status_code}: server error",
            kind=KIND_TRANSIENT,
            retryable=True,
            status_code=status_code,
            retry_after=retry_after,
        )
    return ClassifiedError(
        f"HTTP {status_code}: unclassified",
        kind=KIND_UNKNOWN,
        retryable=False,
        status_code=status_code,
    )


def classify_exception(exc: BaseException) -> ClassifiedError:
    """Classify a raised exception into a :class:`ClassifiedError`."""
    from sourceline.resilience.errors import DeadlineExceededError

    if isinstance(exc, DeadlineExceededError):
        return ClassifiedError(
            str(exc) or "deadline exceeded",
            kind=KIND_DEADLINE,
            retryable=False,
        )
    if isinstance(exc, (ConnectionError, socket.gaierror, OSError)):
        return ClassifiedError(
            str(exc) or "network error",
            kind=KIND_TRANSIENT,
            retryable=True,
        )
    if isinstance(exc, psycopg.Error):
        return ClassifiedError(
            str(exc) or "database error",
            kind=KIND_TRANSIENT,
            retryable=True,
        )
    if isinstance(exc, TimeoutError):
        return ClassifiedError(
            str(exc) or "timeout",
            kind=KIND_TRANSIENT,
            retryable=True,
        )
    return ClassifiedError(
        str(exc) or "unclassified exception",
        kind=KIND_UNKNOWN,
        retryable=False,
    )


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header (HTTP-date or delta-seconds) into seconds."""
    if not value:
        return None
    value = value.strip()
    # Delta seconds.
    try:
        seconds = float(value)
        if seconds >= 0:
            return seconds
    except ValueError:
        pass
    # HTTP-date.
    try:
        from email.utils import parsedate_to_datetime

        retry_at = parsedate_to_datetime(value)
        from datetime import UTC, datetime

        now = datetime.now(UTC)
        delta = (retry_at - now).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


__all__ = ["classify_http", "classify_exception", "RETRYABLE_STATUS"]
