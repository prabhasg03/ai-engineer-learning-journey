"""Resilience primitives: classify, retry, deadline, breaker, rate limit."""

from sourceline.resilience.breaker import CircuitBreaker
from sourceline.resilience.classify import classify_exception, classify_http
from sourceline.resilience.deadline import Deadline, DeadlineExceededError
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
    ResilienceError,
    UpstreamDependencyError,
    UpstreamUnavailableError,
)
from sourceline.resilience.ratelimit import RateLimiter, TokenBucket
from sourceline.resilience.retry import RetryExhaustedError, RetryPolicy, retry, retry_http

__all__ = [
    "CircuitBreaker",
    "ClassifiedError",
    "Deadline",
    "DeadlineExceededError",
    "KIND_AUTH",
    "KIND_BAD_REQUEST",
    "KIND_CIRCUIT_OPEN",
    "KIND_DEADLINE",
    "KIND_NOT_FOUND",
    "KIND_RATE_LIMIT",
    "KIND_TRANSIENT",
    "KIND_UNKNOWN",
    "RateLimiter",
    "RetryExhaustedError",
    "RetryPolicy",
    "ResilienceError",
    "TokenBucket",
    "classify_exception",
    "classify_http",
    "retry",
    "retry_http",
    "UpstreamDependencyError",
    "UpstreamUnavailableError",
]
