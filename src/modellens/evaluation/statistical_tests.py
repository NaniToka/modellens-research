"""Paired statistical hypothesis tests: Wilcoxon signed-rank and paired t-test."""
import math
from typing import List, Tuple

def _normal_cdf(z: float) -> float:
    # Error function approximation of standard normal CDF
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def paired_t_test(a: List[float], b: List[float]) -> Tuple[float, float]:
    """
    Computes paired Student's t-test on differences d_i = a_i - b_i.
    Returns (t_stat, two_tailed_p_value).
    """
    if len(a) != len(b):
        raise ValueError("Samples must have identical length.")
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d)**2 for d in diffs) / max(1, n - 1)
    std_err = math.sqrt(var_d / n)

    if std_err < 1e-12:
        return 0.0, 1.0

    t_stat = mean_d / std_err
    # Normal approximation for p-value
    p_val = 2.0 * (1.0 - _normal_cdf(abs(t_stat)))
    return t_stat, max(0.0, min(1.0, p_val))

def wilcoxon_signed_rank_test(a: List[float], b: List[float]) -> Tuple[float, float]:
    """
    Computes non-parametric Wilcoxon signed-rank test on paired observations.
    Returns (W_statistic, two_tailed_p_value).
    """
    if len(a) != len(b):
        raise ValueError("Samples must have identical length.")
    
    diffs = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-9]
    n = len(diffs)
    if n < 4:
        return 0.0, 1.0

    # Sort absolute differences
    abs_diffs = [abs(d) for d in diffs]
    sorted_indices = sorted(range(n), key=lambda i: abs_diffs[i])
    
    ranks = [0.0] * n
    for rank_idx, orig_idx in enumerate(sorted_indices):
        ranks[orig_idx] = float(rank_idx + 1)

    w_pos = sum(ranks[i] for i in range(n) if diffs[i] > 0)
    w_neg = sum(ranks[i] for i in range(n) if diffs[i] < 0)
    w_stat = min(w_pos, w_neg)

    # Normal approximation for W
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    std_w = math.sqrt(var_w)

    z = (w_stat - mean_w) / std_w if std_w > 0 else 0.0
    p_val = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return w_stat, max(0.0, min(1.0, p_val))
