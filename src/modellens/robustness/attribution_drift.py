"""Attribution drift quantification between training and shifted distributions."""
import math
from typing import List, Dict

def track_attribution_drift(train_attributions: List[List[float]],
                            shifted_attributions: List[List[float]]) -> Dict[str, float]:
    """
    Computes mean attribution shift vector and Euclidean drift norm
    between clean training explanations and shifted test explanations.
    """
    n_train = len(train_attributions)
    n_shift = len(shifted_attributions)
    d = len(train_attributions[0])

    train_mean = [sum(train_attributions[i][j] for i in range(n_train)) / n_train for j in range(d)]
    shift_mean = [sum(shifted_attributions[i][j] for i in range(n_shift)) / n_shift for j in range(d)]

    drift_vector = [s - t for t, s in zip(train_mean, shift_mean)]
    euclidean_drift = math.sqrt(sum(v**2 for v in drift_vector))
    max_drift = max(abs(v) for v in drift_vector)

    return {
        "euclidean_drift": euclidean_drift,
        "max_feature_drift": max_drift
    }
