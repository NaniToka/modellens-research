"""Monte Carlo Dropout uncertainty decomposition."""
from typing import List, Dict
from .entropy import predictive_entropy

def estimate_mc_uncertainty(sample_passes: List[List[List[float]]]) -> Dict[str, List[float]]:
    """
    Computes predictive mean, sample variance, and predictive entropy
    across T stochastic forward passes.
    sample_passes shape: (n_passes, n_samples, n_classes).
    """
    n_passes = len(sample_passes)
    n_samples = len(sample_passes[0])

    mean_probs: List[float] = []
    variances: List[float] = []
    entropies: List[float] = []

    for i in range(n_samples):
        p1_samples = [sample_passes[s][i][1] for s in range(n_passes)]
        mean_p1 = sum(p1_samples) / n_passes
        var = sum((p - mean_p1)**2 for p in p1_samples) / max(1, n_passes - 1)
        ent = predictive_entropy([1.0 - mean_p1, mean_p1])

        mean_probs.append(mean_p1)
        variances.append(var)
        entropies.append(ent)

    return {
        "mean_probabilities": mean_probs,
        "sample_variances": variances,
        "predictive_entropies": entropies
    }
