"""Quantification of explanation sparsity and complexity."""
from typing import List

def explanation_sparsity(attributions: List[float], threshold: float = 0.05) -> float:
    """
    Computes fraction of feature attributions below threshold magnitude:
    Sparsity = count(|phi_j| < threshold * max |phi|) / d.
    """
    if not attributions:
        return 0.0
    max_abs = max(abs(v) for v in attributions) or 1.0
    cutoff = threshold * max_abs
    sparse_count = sum(1 for v in attributions if abs(v) < cutoff)
    return sparse_count / float(len(attributions))

def gini_index(attributions: List[float]) -> float:
    """
    Computes Gini inequality index of absolute attributions.
    A high Gini index indicates explanation is concentrated in very few features (high sparsity).
    """
    values = sorted([abs(v) for v in attributions])
    n = len(values)
    total = sum(values)
    if total < 1e-12:
        return 0.0

    accum = 0.0
    for i, val in enumerate(values):
        accum += (2 * (i + 1) - n - 1) * val
    return accum / (n * total)
