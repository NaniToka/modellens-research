"""Non-parametric bootstrap confidence interval estimation."""
import random
from typing import List, Tuple, Callable

def bootstrap_confidence_interval(data: List[float], stat_fn: Callable[[List[float]], float] = None,
                                  n_bootstraps: int = 500, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    """
    Estimates non-parametric bootstrap (1 - alpha) confidence interval:
    Returns (point_estimate, ci_lower, ci_upper).
    """
    if stat_fn is None:
        stat_fn = lambda x: sum(x) / len(x)

    point_estimate = stat_fn(data)
    n = len(data)
    rng = random.Random(seed)

    bootstrap_estimates = []
    for _ in range(n_bootstraps):
        resample = [data[rng.randint(0, n - 1)] for _ in range(n)]
        bootstrap_estimates.append(stat_fn(resample))

    bootstrap_estimates.sort()
    low_idx = int(n_bootstraps * (alpha / 2.0))
    high_idx = int(n_bootstraps * (1.0 - alpha / 2.0))
    high_idx = min(n_bootstraps - 1, high_idx)

    return point_estimate, bootstrap_estimates[low_idx], bootstrap_estimates[high_idx]
