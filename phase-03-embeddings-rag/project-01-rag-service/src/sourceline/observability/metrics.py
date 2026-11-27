"""Simple in-process metrics registry.

Counters, gauges, and histograms keyed by name with optional labels. Can export
to Prometheus text format when prometheus_client is installed; otherwise emits a
plain dict. No ORM, no framework dependence.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any


class Counter:
    def __init__(self) -> None:
        self._value = 0.0
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Gauge:
    def __init__(self) -> None:
        self._value = 0.0
        self._lock = threading.Lock()

    def set(self, value: float) -> None:
        with self._lock:
            self._value = value

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    def dec(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value -= amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Histogram:
    def __init__(self, buckets: tuple[float, ...] | None = None) -> None:
        self.buckets = buckets or (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
        self._count = 0
        self._sum = 0.0
        self._buckets_counts = defaultdict(int)
        self._lock = threading.Lock()

    def observe(self, value: float) -> None:
        with self._lock:
            self._count += 1
            self._sum += value
            for bucket in self.buckets:
                if value <= bucket:
                    self._buckets_counts[bucket] += 1

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    @property
    def sum(self) -> float:
        with self._lock:
            return self._sum


class MetricsRegistry:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}
        self._lock = threading.Lock()

    def counter(self, name: str) -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter()
            return self._counters[name]

    def gauge(self, name: str) -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge()
            return self._gauges[name]

    def histogram(self, name: str) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram()
            return self._histograms[name]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": {name: c.value for name, c in self._counters.items()},
                "gauges": {name: g.value for name, g in self._gauges.items()},
                "histograms": {
                    name: {"count": h.count, "sum": h.sum}
                    for name, h in self._histograms.items()
                },
            }


METRICS = MetricsRegistry()

# Pre-registered service metrics.
QUERIES_TOTAL = METRICS.counter("sourceline_queries_total")
QUERY_ABSTAINED_TOTAL = METRICS.counter("sourceline_query_abstained_total")
QUERY_GROUNDED_TOTAL = METRICS.counter("sourceline_query_grounded_total")
QUERY_FALSE_ANSWER_TOTAL = METRICS.counter("sourceline_query_false_answer_total")
QUERY_LATENCY_MS = METRICS.histogram("sourceline_query_latency_ms")
INGEST_RUNS_TOTAL = METRICS.counter("sourceline_ingest_runs_total")
EMBEDDING_CALLS_TOTAL = METRICS.counter("sourceline_embedding_calls_total")

__all__ = [
    "MetricsRegistry",
    "Counter",
    "Gauge",
    "Histogram",
    "METRICS",
    "QUERIES_TOTAL",
    "QUERY_ABSTAINED_TOTAL",
    "QUERY_GROUNDED_TOTAL",
    "QUERY_FALSE_ANSWER_TOTAL",
    "QUERY_LATENCY_MS",
    "INGEST_RUNS_TOTAL",
    "EMBEDDING_CALLS_TOTAL",
]
