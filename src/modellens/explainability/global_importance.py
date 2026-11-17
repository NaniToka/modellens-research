"""Aggregation and ranking of local attributions into global metrics."""
from typing import List, Dict, Tuple
from .base import AttributionResult

def aggregate_global_importance(results: List[AttributionResult]) -> List[Tuple[str, float]]:
    """
    Computes mean absolute attribution for each feature across a set of instances:
    GlobalImportance(j) = (1 / N) * sum_n |phi_j(x_n)|.
    Returns list of (feature_name, score) sorted descending.
    """
    if not results:
        return []

    n_features = len(results[0].attributions)
    feature_names = results[0].feature_names or [f"feature_{j+1}" for j in range(n_features)]
    n_samples = len(results)

    scores = [0.0] * n_features
    for res in results:
        for j, val in enumerate(res.attributions):
            scores[j] += abs(val)

    mean_scores = [s / n_samples for s in scores]
    ranked = sorted(zip(feature_names, mean_scores), key=lambda x: x[1], reverse=True)
    return ranked
