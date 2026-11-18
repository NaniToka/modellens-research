"""Rank correlation metrics for feature attribution stability."""
from typing import List

def _get_ranks(values: List[float]) -> List[float]:
    n = len(values)
    # Sort indices by value descending
    sorted_indices = sorted(range(n), key=lambda i: values[i], reverse=True)
    ranks = [0.0] * n
    for rank_idx, original_idx in enumerate(sorted_indices):
        ranks[original_idx] = float(rank_idx + 1)
    return ranks

def spearman_rank_correlation(a: List[float], b: List[float]) -> float:
    """
    Computes Spearman's rank correlation coefficient between two attribution vectors:
    rho = 1 - (6 * sum d_i^2) / (n * (n^2 - 1)).
    """
    if len(a) != len(b):
        raise ValueError("Attribution vectors must have matching length.")
    n = len(a)
    if n <= 1:
        return 1.0

    rank_a = _get_ranks(a)
    rank_b = _get_ranks(b)

    d_squared_sum = sum((ra - rb) ** 2 for ra, rb in zip(rank_a, rank_b))
    rho = 1.0 - (6.0 * d_squared_sum) / (n * (n**2 - 1))
    return max(-1.0, min(1.0, rho))

def kendall_tau_correlation(a: List[float], b: List[float]) -> float:
    """
    Computes Kendall's tau correlation: (Concordant - Discordant) / (0.5 * n * (n - 1)).
    """
    n = len(a)
    if n <= 1:
        return 1.0

    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            sign_a = 1 if a[i] > a[j] else (-1 if a[i] < a[j] else 0)
            sign_b = 1 if b[i] > b[j] else (-1 if b[i] < b[j] else 0)
            prod = sign_a * sign_b
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1

    total_pairs = n * (n - 1) / 2.0
    return (concordant - discordant) / total_pairs if total_pairs > 0 else 1.0
