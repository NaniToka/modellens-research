"""Epistemic and Aleatoric uncertainty decomposition for ensembles."""
from typing import List, Dict
from .entropy import predictive_entropy

def decompose_ensemble_uncertainty(member_probabilities: List[List[List[float]]]) -> Dict[str, List[float]]:
    """
    Decomposes total ensemble uncertainty into aleatoric and epistemic components:
    Total Uncertainty: H(bar_p)
    Aleatoric Uncertainty: (1 / M) * sum_m H(p_m)
    Epistemic Uncertainty: Total - Aleatoric (Mutual Information I(Y; W | x)).
    member_probabilities shape: (n_models, n_samples, n_classes).
    """
    n_models = len(member_probabilities)
    n_samples = len(member_probabilities[0])

    total_uncertainty: List[float] = []
    aleatoric_uncertainty: List[float] = []
    epistemic_uncertainty: List[float] = []

    for i in range(n_samples):
        # Average probability across ensemble members
        p1_avg = sum(member_probabilities[m][i][1] for m in range(n_models)) / n_models
        bar_p = [1.0 - p1_avg, p1_avg]
        
        tot = predictive_entropy(bar_p)
        ale = sum(predictive_entropy(member_probabilities[m][i]) for m in range(n_models)) / n_models
        epi = max(0.0, tot - ale)

        total_uncertainty.append(tot)
        aleatoric_uncertainty.append(ale)
        epistemic_uncertainty.append(epi)

    return {
        "total_uncertainty": total_uncertainty,
        "aleatoric_uncertainty": aleatoric_uncertainty,
        "epistemic_uncertainty": epistemic_uncertainty
    }
