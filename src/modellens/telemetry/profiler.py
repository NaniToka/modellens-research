"""Inference latency profiler tracking p50, p95, p99 latencies and sample throughput."""
import time
from dataclasses import dataclass
from typing import Callable, List


@dataclass
class LatencyReport:
    n_iterations: int
    batch_size: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_samples_per_sec: float


class LatencyProfiler:
    """Profiles inference or explanation callables across repeated warm-up and measurement runs."""

    def profile_inference(self, fn: Callable[[List[List[float]]], object], X: List[List[float]], n_runs: int = 20) -> LatencyReport:
        if n_runs <= 0:
            n_runs = 1
        # Warm-up
        fn(X[:min(5, len(X))])
        latencies_ms: List[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn(X)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

        latencies_ms.sort()
        mean_ms = sum(latencies_ms) / float(len(latencies_ms))
        p50 = latencies_ms[int(0.50 * (len(latencies_ms) - 1))]
        p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
        p99 = latencies_ms[int(0.99 * (len(latencies_ms) - 1))]
        throughput = (len(X) * 1000.0) / max(1e-6, mean_ms)

        return LatencyReport(
            n_iterations=n_runs,
            batch_size=len(X),
            mean_ms=mean_ms,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            throughput_samples_per_sec=throughput,
        )
