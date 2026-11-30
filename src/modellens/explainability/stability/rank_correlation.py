"""Tie-aware rank correlation metrics for feature attribution stability."""
import math
from typing import List


def _get_fractional_ranks(values: List[float]) -> List[float]:
    """Assign descending ranks using fractional averaging for tied values."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1], reverse=True)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_correlation(a: List[float], b: List[float]) -> float:
    """
    Computes tie-adjusted Spearman's rank correlation coefficient via Pearson correlation
    over fractional ranks. Returns 1.0 when both vectors are constant/zero.
    """
    if len(a) != len(b):
        raise ValueError("Attribution vectors must have matching length.")
    n = len(a)
    if n <= 1:
        return 1.0

    rank_a = _get_fractional_ranks(a)
    rank_b = _get_fractional_ranks(b)

    mean_a = sum(rank_a) / float(n)
    mean_b = sum(rank_b) / float(n)

    cov = sum((ra - mean_a) * (rb - mean_b) for ra, rb in zip(rank_a, rank_b))
    var_a = sum((ra - mean_a) ** 2 for ra in rank_a)
    var_b = sum((rb - mean_b) ** 2 for rb in rank_b)

    if var_a < 1e-12 and var_b < 1e-12:
        return 1.0
    if var_a < 1e-12 or var_b < 1e-12:
        return 0.0

    rho = cov / math.sqrt(var_a * var_b)
    return max(-1.0, min(1.0, rho))


def kendall_tau_correlation(a: List[float], b: List[float]) -> float:
    """Computes Kendall's tau-b correlation adjusting for ties."""
    n = len(a)
    if n <= 1:
        return 1.0

    concordant = 0
    discordant = 0
    ties_a = 0
    ties_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            sign_a = 1 if da > 1e-12 else (-1 if da < -1e-12 else 0)
            sign_b = 1 if db > 1e-12 else (-1 if db < -1e-12 else 0)
            if sign_a == 0 and sign_b == 0:
                continue
            if sign_a == 0:
                ties_a += 1
            elif sign_b == 0:
                ties_b += 1
            elif sign_a * sign_b > 0:
                concordant += 1
            else:
                discordant += 1

    denom = math.sqrt((concordant + discordant + ties_a) * (concordant + discordant + ties_b))
    if denom < 1e-12:
        return 1.0
    return max(-1.0, min(1.0, (concordant - discordant) / denom))
