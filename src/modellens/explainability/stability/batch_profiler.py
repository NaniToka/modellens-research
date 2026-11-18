"""Batch stability profiler for evaluating full dataset splits."""
from typing import List, Dict, Any
from .evaluator import ExplanationStabilityEvaluator

def profile_dataset_stability(explainer, X: List[List[float]], max_samples: int = 50,
                              noise_std: float = 0.05, random_seed: int = 42) -> Dict[str, float]:
    """
    Profiles explanation stability across a subset of observations in a dataset.
    Returns mean and standard deviation of stability metrics.
    """
    evaluator = ExplanationStabilityEvaluator(
        explainer=explainer,
        n_perturbations=5,
        noise_std=noise_std,
        random_seed=random_seed
    )
    
    samples_to_eval = X[:max_samples]
    spearmans = []
    cosines = []
    distances = []
    top_ks = []

    for row in samples_to_eval:
        metrics = evaluator.evaluate_instance(row)
        spearmans.append(metrics.spearman_rank_corr)
        cosines.append(metrics.cosine_sim)
        distances.append(metrics.normalized_distance)
        top_ks.append(metrics.top_k_overlap)

    n = len(samples_to_eval)
    return {
        "mean_spearman": sum(spearmans) / n,
        "mean_cosine": sum(cosines) / n,
        "mean_distance": sum(distances) / n,
        "mean_top_k": sum(top_ks) / n,
        "n_evaluated": n
    }
