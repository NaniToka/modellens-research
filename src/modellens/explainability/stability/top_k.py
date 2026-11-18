"""Top-K attribution consistency metrics."""
from typing import List, Set

def _top_k_indices(values: List[float], k: int) -> Set[int]:
    abs_vals = [abs(v) for v in values]
    sorted_idx = sorted(range(len(values)), key=lambda i: abs_vals[i], reverse=True)
    return set(sorted_idx[:k])

def top_k_overlap(a: List[float], b: List[float], k: int = 3) -> float:
    """
    Measures the fraction of top-k features shared between two attribution vectors:
    |TopK(a) intersection TopK(b)| / k.
    """
    k = max(1, min(k, len(a)))
    top_a = _top_k_indices(a, k)
    top_b = _top_k_indices(b, k)
    shared = len(top_a.intersection(top_b))
    return shared / float(k)

def top_k_jaccard(a: List[float], b: List[float], k: int = 3) -> float:
    """
    Computes Jaccard similarity between top-k feature sets:
    |TopK(a) intersection TopK(b)| / |TopK(a) union TopK(b)|.
    """
    k = max(1, min(k, len(a)))
    top_a = _top_k_indices(a, k)
    top_b = _top_k_indices(b, k)
    intersection = len(top_a.intersection(top_b))
    union = len(top_a.union(top_b))
    return intersection / float(union) if union > 0 else 1.0
