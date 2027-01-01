"""Bounded operational metrics and feature distribution monitoring."""

from bisect import bisect_right
from collections import deque
from math import log
from threading import Lock
from time import time

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from fraud_detection.contracts import FEATURE_NAMES, Features
from fraud_detection.model import HistogramReference


class ServingMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.duration = Histogram(
            "fraud_http_request_duration_seconds",
            "Request time, including rejected requests",
            ("route",),
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
            registry=self.registry,
        )
        self.decisions = Counter(
            "fraud_score_decisions",
            "Successful score responses by action and reason",
            ("action", "reason"),
            registry=self.registry,
        )
        self.failures = Counter(
            "fraud_score_failures",
            "Retryable scoring failures",
            ("reason",),
            registry=self.registry,
        )
        self.score = Histogram(
            "fraud_risk_score",
            "Champion scores for unique observations",
            ("model_version",),
            buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1),
            registry=self.registry,
        )
        self.drift = Gauge(
            "fraud_drift_psi",
            "Population Stability Index per feature",
            ("feature", "model_version"),
            registry=self.registry,
        )
        self.samples = Gauge(
            "fraud_drift_window_samples",
            "Unique observations in the local rolling window",
            ("model_version",),
            registry=self.registry,
        )
        self.last_sample = Gauge(
            "fraud_drift_last_sample_timestamp_seconds",
            "Latest sample time",
            ("model_version",),
            registry=self.registry,
        )
        self.shadow_attempts = Counter(
            "fraud_shadow_attempts",
            "Shadow dispatch outcomes",
            ("outcome",),
            registry=self.registry,
        )
        for outcome in ("compared", "error", "dropped"):
            self.shadow_attempts.labels(outcome)
        self.shadow_delta = Histogram(
            "fraud_shadow_absolute_score_delta",
            "Absolute paired score difference",
            ("champion", "candidate"),
            buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1),
            registry=self.registry,
        )
        self.shadow_disagreement = Counter(
            "fraud_shadow_disagreements",
            "Paired actions that differ",
            ("champion", "candidate"),
            registry=self.registry,
        )


def population_stability_index(baseline: tuple[float, ...], counts: list[int]) -> float:
    """Use a probability floor and renormalize to keep empty bins comparable."""
    epsilon = 1e-6
    size = sum(counts)
    scale = 1 + len(counts) * epsilon
    result = 0.0
    for reference, count in zip(baseline, counts, strict=True):
        expected = (reference + epsilon) / scale
        observed = (count / size + epsilon) / scale
        result += (observed - expected) * log(observed / expected)
    return result


class DriftWindow:
    def __init__(
        self,
        references: dict[str, HistogramReference],
        metrics: ServingMetrics,
        version: str,
        *,
        size: int = 1000,
        minimum: int = 200,
        refresh_every: int = 25,
    ) -> None:
        if not (0 < minimum <= size and refresh_every > 0):
            raise ValueError("Invalid drift window configuration")
        self.references = references
        self.size = size
        self.minimum = minimum
        self.refresh_every = refresh_every
        self.lock = Lock()
        self.window: deque[tuple[int, ...]] = deque()
        self.counts = [[0] * len(references[name].proportions) for name in FEATURE_NAMES]
        self.drift = [metrics.drift.labels(name, version) for name in FEATURE_NAMES]
        self.samples = metrics.samples.labels(version)
        self.last_sample = metrics.last_sample.labels(version)
        self.total = 0

    def observe(self, features: Features) -> None:
        bins = tuple(
            bisect_right(self.references[name].edges, value)
            for name, value in zip(FEATURE_NAMES, features.vector(), strict=True)
        )
        with self.lock:
            if len(self.window) == self.size:
                for counts, index in zip(self.counts, self.window.popleft(), strict=True):
                    counts[index] -= 1
            self.window.append(bins)
            for counts, index in zip(self.counts, bins, strict=True):
                counts[index] += 1
            self.total += 1
            self.samples.set(len(self.window))
            self.last_sample.set(time())
            if self.total >= self.minimum and (self.total - self.minimum) % self.refresh_every == 0:
                for name, counts, gauge in zip(FEATURE_NAMES, self.counts, self.drift, strict=True):
                    gauge.set(population_stability_index(self.references[name].proportions, counts))
