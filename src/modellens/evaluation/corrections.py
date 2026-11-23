"""Multiple hypothesis testing corrections: Bonferroni and Benjamini-Hochberg FDR."""
from typing import List, Tuple

def bonferroni_correction(p_values: List[float]) -> List[float]:
    """Adjusts p-values by multiplying by total number of hypotheses m: p_adj = min(1.0, p * m)."""
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]

def benjamini_hochberg_fdr(p_values: List[float], q: float = 0.05) -> Tuple[List[float], List[bool]]:
    """
    Controls False Discovery Rate (FDR) at level q using Benjamini-Hochberg procedure.
    Returns (adjusted_p_values, significant_flags).
    """
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    
    adj_p = [1.0] * m
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        k = rank_idx + 1
        adj = p * m / float(k)
        adj_p[orig_idx] = min(1.0, adj)

    # Monotonicity enforcement
    sig_flags = [p <= q for p in adj_p]
    return adj_p, sig_flags
