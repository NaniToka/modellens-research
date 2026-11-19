"""Information-theoretic predictive uncertainty metrics."""
import math
from typing import List

def predictive_entropy(probs: List[float]) -> float:
    """
    Computes Shannon entropy: H(p) = - sum_k p_k * log2(p_k).
    For binary class: input is [p0, p1] or p1.
    """
    if isinstance(probs, float):
        p1 = max(1e-12, min(1.0 - 1e-12, probs))
        p0 = 1.0 - p1
        dist = [p0, p1]
    else:
        dist = [max(1e-12, min(1.0 - 1e-12, p)) for p in probs]
        
    s = sum(dist)
    dist = [p / s for p in dist]
    return -sum(p * math.log2(p) for p in dist)

def normalized_entropy(probs: List[float]) -> float:
    """Normalized entropy bounded in [0, 1] by dividing by log2(K)."""
    k = 2 if isinstance(probs, float) else len(probs)
    if k <= 1:
        return 0.0
    return predictive_entropy(probs) / math.log2(k)

def variation_ratio(probs: List[float]) -> float:
    """Computes variation ratio: 1 - max_k p_k."""
    if isinstance(probs, float):
        p1 = probs
        p0 = 1.0 - p1
        return 1.0 - max(p0, p1)
    return 1.0 - max(probs)
