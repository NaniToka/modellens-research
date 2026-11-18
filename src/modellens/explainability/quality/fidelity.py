"""Local explanation fidelity and faithfulness evaluation."""
import math
import random
from typing import List

def local_fidelity_score(model, x: List[float], attributions: List[float],
                         n_samples: int = 20, noise_std: float = 0.05, seed: int = 42) -> float:
    """
    Measures local fidelity: Pearson correlation between linear attribution approximation
    delta_y_hat = sum(phi_j * delta_x_j) and actual model output delta_y = f(x + delta_x) - f(x).
    """
    d = len(x)
    rng = random.Random(seed)
    
    base_prob = model.predict_proba([x])[0][1]
    predicted_deltas: List[float] = []
    actual_deltas: List[float] = []

    for _ in range(n_samples):
        delta_x = [rng.gauss(0.0, noise_std) for _ in range(d)]
        x_perturbed = [x[j] + delta_x[j] for j in range(d)]
        
        pred_prob = model.predict_proba([x_perturbed])[0][1]
        actual_delta = pred_prob - base_prob
        predicted_delta = sum(attributions[j] * delta_x[j] for j in range(d))
        
        actual_deltas.append(actual_delta)
        predicted_deltas.append(predicted_delta)

    # Compute correlation
    n = len(actual_deltas)
    mean_act = sum(actual_deltas) / n
    mean_pred = sum(predicted_deltas) / n
    
    cov = sum((a - mean_act) * (p - mean_pred) for a, p in zip(actual_deltas, predicted_deltas))
    std_act = math.sqrt(sum((a - mean_act)**2 for a in actual_deltas))
    std_pred = math.sqrt(sum((p - mean_pred)**2 for p in predicted_deltas))
    
    if std_act < 1e-9 or std_pred < 1e-9:
        return 0.5
    r = cov / (std_act * std_pred)
    return max(-1.0, min(1.0, r))
