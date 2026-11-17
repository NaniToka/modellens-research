"""LIME (Local Interpretable Model-agnostic Explanations) surrogate explainer."""
import math
import random
from typing import List, Optional
from .base import BaseExplainer, AttributionResult

class LIMEExplainer(BaseExplainer):
    """
    Fits an interpretable sparse linear surrogate in the local perturbation
    neighborhood of the query instance.
    """
    def __init__(self, model, background_data: List[List[float]], n_perturbations: int = 80,
                 kernel_width: float = 0.75, feature_names: Optional[List[str]] = None, random_seed: int = 42):
        super().__init__(model, background_data, feature_names, random_seed)
        self.n_perturbations = n_perturbations
        self.kernel_width = kernel_width

    def explain_instance(self, x: List[float]) -> AttributionResult:
        d = self.n_features
        rng = random.Random(self.random_seed)
        
        # Perturbations
        perturbed_X: List[List[float]] = [x]
        weights: List[float] = [1.0] # Distance 0 -> weight 1.0
        
        for _ in range(self.n_perturbations):
            # Add Gaussian perturbation
            perturbed = [x[j] + rng.gauss(0.0, 0.25) for j in range(d)]
            # Euclidean distance
            dist = math.sqrt(sum((perturbed[j] - x[j])**2 for j in range(d)))
            # Exponential kernel
            w = math.exp(-(dist**2) / (self.kernel_width**2))
            perturbed_X.append(perturbed)
            weights.append(w)

        # Query original model
        probs = [p[1] for p in self.model.predict_proba(perturbed_X)]
        base_prob = probs[0]

        # Fit weighted linear surrogate: p ~ sum(coef_j * (pert_j - x_j)) + base_prob
        coefs = [0.0] * d
        lr = 0.05
        for _ in range(100):
            grad = [0.0] * d
            for i, p_row in enumerate(perturbed_X):
                w = weights[i]
                diff = [p_row[j] - x[j] for j in range(d)]
                pred_surrogate = base_prob + sum(coefs[j] * diff[j] for j in range(d))
                err = pred_surrogate - probs[i]
                for j in range(d):
                    grad[j] += w * err * diff[j]
            for j in range(d):
                coefs[j] -= lr * (grad[j] / len(perturbed_X))

        return AttributionResult(
            attributions=coefs,
            base_value=base_prob,
            prediction_value=base_prob,
            feature_names=self.feature_names
        )
