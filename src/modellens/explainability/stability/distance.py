"""Vector distance and similarity metrics for feature attributions."""
import math
from typing import List

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """
    Computes cosine similarity: (a . b) / (||a|| * ||b||).
    Returns 1.0 if both vectors are zero.
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x**2 for x in a))
    norm_b = math.sqrt(sum(y**2 for y in b))
    if norm_a < 1e-12 and norm_b < 1e-12:
        return 1.0
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    cos = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, cos))

def normalized_attribution_distance(a: List[float], b: List[float]) -> float:
    """
    Computes normalized Euclidean distance: ||a - b||_2 / (||a||_2 + ||b||_2).
    Bounded in [0.0, 1.0].
    """
    diff_norm = math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))
    norm_a = math.sqrt(sum(x**2 for x in a))
    norm_b = math.sqrt(sum(y**2 for y in b))
    denom = norm_a + norm_b
    if denom < 1e-12:
        return 0.0
    return min(1.0, diff_norm / denom)
