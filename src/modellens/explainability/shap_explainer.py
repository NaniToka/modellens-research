"""KernelSHAP and LinearSHAP feature attribution algorithms."""
import math
import random
from typing import List, Optional
from .base import BaseExplainer, AttributionResult

class LinearSHAPExplainer(BaseExplainer):
    """Exact analytical Shapley values for linear models: phi_i = w_i * (x_i - E[x_i])."""
    def explain_instance(self, x: List[float]) -> AttributionResult:
        assert hasattr(self.model, "weights") and self.model.weights is not None
        weights = self.model.weights
        n_bg = len(self.background_data)
        
        # Mean background features
        bg_means = [sum(self.background_data[k][j] for k in range(n_bg)) / n_bg for j in range(self.n_features)]
        attributions = [weights[j] * (x[j] - bg_means[j]) for j in range(self.n_features)]
        
        prob = self.model.predict_proba([x])[0][1]
        return AttributionResult(
            attributions=attributions,
            base_value=self.expected_value,
            prediction_value=prob,
            feature_names=self.feature_names
        )

class KernelSHAPExplainer(BaseExplainer):
    """
    Model-agnostic KernelSHAP estimating Shapley values via weighted linear regression
    over sampled feature coalitions.
    """
    def __init__(self, model, background_data: List[List[float]], n_samples: int = 60,
                 feature_names: Optional[List[str]] = None, random_seed: int = 42):
        super().__init__(model, background_data, feature_names, random_seed)
        self.n_samples = n_samples

    def explain_instance(self, x: List[float]) -> AttributionResult:
        d = self.n_features
        rng = random.Random(self.random_seed)
        bg_mean = [sum(self.background_data[k][j] for k in range(len(self.background_data))) / len(self.background_data) for j in range(d)]
        
        # Coalition sampling
        coalitions: List[List[int]] = []
        weights: List[float] = []
        
        # Baseline (empty) and full coalitions
        coalitions.append([0] * d)
        weights.append(100.0) # High constraint weight
        coalitions.append([1] * d)
        weights.append(100.0)
        
        for _ in range(self.n_samples):
            # Sample random subset
            mask = [1 if rng.random() > 0.5 else 0 for _ in range(d)]
            z = sum(mask)
            if z == 0 or z == d:
                continue
            # Shapley kernel weight: (d - 1) / (binom(d, z) * z * (d - z))
            binom = math.comb(d, z)
            w = (d - 1.0) / (binom * z * (d - z))
            coalitions.append(mask)
            weights.append(min(50.0, w))

        # Evaluate model predictions for each coalition
        synth_instances = []
        for mask in coalitions:
            inst = [x[j] if mask[j] == 1 else bg_mean[j] for j in range(d)]
            synth_instances.append(inst)
            
        preds = [p[1] for p in self.model.predict_proba(synth_instances)]
        
        # Solve weighted regression via gradient descent: sum (w * (coalition * phi + base - pred)^2)
        phi = [0.0] * d
        lr = 0.05
        for _ in range(120):
            grad = [0.0] * d
            for c_idx, mask in enumerate(coalitions):
                w = weights[c_idx]
                est = sum(mask[j] * phi[j] for j in range(d)) + self.expected_value
                err = est - preds[c_idx]
                for j in range(d):
                    grad[j] += w * err * mask[j]
            for j in range(d):
                phi[j] -= lr * (grad[j] / len(coalitions))

        prob = self.model.predict_proba([x])[0][1]
        return AttributionResult(
            attributions=phi,
            base_value=self.expected_value,
            prediction_value=prob,
            feature_names=self.feature_names
        )
