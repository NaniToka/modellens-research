"""Standardized effect sizes: Cohen's d and Cliff's delta."""
import math
from typing import List

def cohens_d(a: List[float], b: List[float]) -> float:
    """Computes Cohen's d standardized mean difference."""
    n_a = len(a)
    n_b = len(b)
    m_a = sum(a) / n_a
    m_b = sum(b) / n_b
    var_a = sum((x - m_a)**2 for x in a) / max(1, n_a - 1)
    var_b = sum((x - m_b)**2 for x in b) / max(1, n_b - 1)
    
    # Pooled standard deviation
    s_pooled = math.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / max(1, n_a + n_b - 2))
    if s_pooled < 1e-12:
        return 0.0
    return (m_a - m_b) / s_pooled

def cliffs_delta(a: List[float], b: List[float]) -> float:
    """
    Computes non-parametric Cliff's delta:
    delta = sum( [a > b] - [a < b] ) / (n_a * n_b).
    """
    n_a = len(a)
    n_b = len(b)
    gt = 0
    lt = 0
    for x in a:
        for y in b:
            if x > y:
                gt += 1
            elif x < y:
                lt += 1
    total = n_a * n_b
    return (gt - lt) / float(total) if total > 0 else 0.0
