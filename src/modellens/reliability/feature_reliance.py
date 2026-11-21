"""Tracking model reliance on spurious vs stable features."""
from typing import List, Dict

def track_feature_reliance(attributions: List[List[float]],
                           spurious_indices: List[int],
                           stable_indices: List[int]) -> Dict[str, float]:
    """
    Computes the proportion of total feature attribution assigned to
    spurious features vs stable features:
    Spurious Reliance Ratio = sum_{j in spurious} |phi_j| / sum_all |phi_j|.
    """
    total_spurious_attr = 0.0
    total_stable_attr = 0.0
    total_all_attr = 0.0

    for row in attributions:
        for j, val in enumerate(row):
            mag = abs(val)
            total_all_attr += mag
            if j in spurious_indices:
                total_spurious_attr += mag
            elif j in stable_indices:
                total_stable_attr += mag

    denom = total_all_attr if total_all_attr > 1e-12 else 1.0
    return {
        "spurious_reliance_ratio": total_spurious_attr / denom,
        "stable_reliance_ratio": total_stable_attr / denom,
        "nuisance_reliance_ratio": (total_all_attr - total_spurious_attr - total_stable_attr) / denom
    }
