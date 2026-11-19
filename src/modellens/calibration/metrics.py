"""Standard calibration metrics: ECE, MCE, Brier Score, and NLL."""
import math
from typing import List, Dict, Any, Tuple

def expected_calibration_error(y_true: List[int], y_probs: List[float], n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE):
    ECE = sum_m (|B_m| / N) * |acc(B_m) - conf(B_m)|.
    """
    n = len(y_true)
    if n == 0:
        return 0.0

    bin_boundaries = [i / float(n_bins) for i in range(n_bins + 1)]
    ece = 0.0

    for m in range(n_bins):
        low = bin_boundaries[m]
        high = bin_boundaries[m + 1]
        
        # Bin members
        bin_indices = [
            i for i, p in enumerate(y_probs)
            if (p >= low and p < high) or (m == n_bins - 1 and p >= low and p <= high)
        ]
        
        if not bin_indices:
            continue
            
        bin_size = len(bin_indices)
        bin_acc = sum(y_true[i] for i in bin_indices) / float(bin_size)
        bin_conf = sum(y_probs[i] for i in bin_indices) / float(bin_size)
        
        ece += (bin_size / float(n)) * abs(bin_acc - bin_conf)
        
    return ece

def maximum_calibration_error(y_true: List[int], y_probs: List[float], n_bins: int = 10) -> float:
    """Computes Maximum Calibration Error (MCE) across all confidence bins."""
    n = len(y_true)
    if n == 0:
        return 0.0

    bin_boundaries = [i / float(n_bins) for i in range(n_bins + 1)]
    mce = 0.0

    for m in range(n_bins):
        low = bin_boundaries[m]
        high = bin_boundaries[m + 1]
        bin_indices = [
            i for i, p in enumerate(y_probs)
            if (p >= low and p < high) or (m == n_bins - 1 and p >= low and p <= high)
        ]
        if not bin_indices:
            continue
            
        bin_acc = sum(y_true[i] for i in bin_indices) / float(len(bin_indices))
        bin_conf = sum(y_probs[i] for i in bin_indices) / float(len(bin_indices))
        gap = abs(bin_acc - bin_conf)
        if gap > mce:
            mce = gap
            
    return mce

def brier_score(y_true: List[int], y_probs: List[float]) -> float:
    """Computes mean squared error between probabilities and binary labels."""
    n = len(y_true)
    if n == 0:
        return 0.0
    return sum((p - float(y)) ** 2 for p, y in zip(y_probs, y_true)) / float(n)

def negative_log_likelihood(y_true: List[int], y_probs: List[float]) -> float:
    """Computes cross-entropy loss (NLL) with probability clipping."""
    n = len(y_true)
    if n == 0:
        return 0.0
    loss = 0.0
    for p, y in zip(y_probs, y_true):
        p_clipped = max(1e-12, min(1.0 - 1e-12, p))
        if y == 1:
            loss -= math.log(p_clipped)
        else:
            loss -= math.log(1.0 - p_clipped)
    return loss / float(n)
