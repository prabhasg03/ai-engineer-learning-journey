"""Token-bucket rate limiter for per-client and global concurrency.

Synchronous and deterministic: tests drive it with a fake clock. Used to reject
incoming requests before any provider or database work is spent.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class TokenBucket:
    """A token bucket with refill rate (tokens/sec) and burst capacity."""

    def __init__(
        self,
        *,
        rate_per_sec: float,
        burst: int,
        now: Callable[[], float] | None = None,
    ) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        self.rate_per_sec = rate_per_sec
        self.burst = float(burst)
        self._tokens = float(burst)
        self._last = (now or time.monotonic)()
        self._now = now or time.monotonic
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self._now()
        elapsed = max(0.0, now - self._last)
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_sec)
        self._last = now

    def try_consume(self, tokens: float = 1.0) -> bool:
        """Attempt to consume ``tokens``; return False when insufficient."""
        with self._lock:
            self._refill()
            if tokens <= 0:
                return True
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def consume(self, tokens: float = 1.0) -> bool:
        """Alias for :meth:`try_consume` (keeps the naming consistent across callers)."""
        return self.try_consume(tokens)

    @property
    def available(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens


class RateLimiter:
    """Named token buckets keyed by client identifier."""

    def __init__(self) -> None:
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, *, rate_per_sec: float, burst: int) -> bool:
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None or bucket.rate_per_sec != rate_per_sec or bucket.burst != burst:
                bucket = TokenBucket(rate_per_sec=rate_per_sec, burst=burst)
                self._buckets[key] = bucket
            return bucket.try_consume(1.0)


__all__ = ["TokenBucket", "RateLimiter"]
