"""Identification of stable-but-wrong counterexample predictions."""
from typing import List, Dict, Any

def analyze_stable_wrong_predictions(y_true: List[int], y_pred: List[int],
                                     stability_scores: List[float],
                                     stability_threshold: float = 0.85) -> Dict[str, Any]:
    """
    Isolates counterexamples where local explanation stability is exceptionally high (rho >= 0.85)
    yet the model's prediction is completely incorrect.
    Demonstrates that explanation stability alone is NOT a sufficient guarantee of reliability.
    """
    n = len(y_true)
    counterexample_indices = []

    for i in range(n):
        is_error = (y_pred[i] != y_true[i])
        is_stable = (stability_scores[i] >= stability_threshold)
        if is_error and is_stable:
            counterexample_indices.append(i)

    return {
        "n_counterexamples": len(counterexample_indices),
        "counterexample_rate": len(counterexample_indices) / float(n) if n > 0 else 0.0,
        "indices": counterexample_indices
    }
