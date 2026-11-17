"""Integrated Gradients attribution for differentiable neural models."""
from typing import List, Optional
from .base import BaseExplainer, AttributionResult

class IntegratedGradientsExplainer(BaseExplainer):
    """
    Approximates the path integral of gradients along the straight line
    from baseline x' to input x: IG_i(x) = (x_i - x'_i) * int_0^1 (dF/dx_i) dalpha.
    """
    def __init__(self, model, background_data: List[List[float]], n_steps: int = 20,
                 feature_names: Optional[List[str]] = None, random_seed: int = 42):
        super().__init__(model, background_data, feature_names, random_seed)
        self.n_steps = n_steps

    def _numerical_gradient(self, x: List[float], eps: float = 1e-4) -> List[float]:
        # Central difference approximation of model probability gradient
        d = len(x)
        grads = []
        for j in range(d):
            x_plus = list(x)
            x_minus = list(x)
            x_plus[j] += eps
            x_minus[j] -= eps
            p_plus = self.model.predict_proba([x_plus])[0][1]
            p_minus = self.model.predict_proba([x_minus])[0][1]
            grads.append((p_plus - p_minus) / (2.0 * eps))
        return grads

    def explain_instance(self, x: List[float]) -> AttributionResult:
        d = self.n_features
        # Baseline: average background instance
        baseline = [sum(self.background_data[k][j] for k in range(len(self.background_data))) / len(self.background_data) for j in range(d)]
        
        # Riemann sum path integral
        accum_grads = [0.0] * d
        for step in range(1, self.n_steps + 1):
            alpha = step / self.n_steps
            interpolated = [baseline[j] + alpha * (x[j] - baseline[j]) for j in range(d)]
            step_grads = self._numerical_gradient(interpolated)
            for j in range(d):
                accum_grads[j] += step_grads[j]

        # IG = (x - baseline) * (1 / n_steps) * sum(grads)
        diff = [x[j] - baseline[j] for j in range(d)]
        attributions = [diff[j] * (accum_grads[j] / self.n_steps) for j in range(d)]
        
        prob = self.model.predict_proba([x])[0][1]
        base_prob = self.model.predict_proba([baseline])[0][1]

        return AttributionResult(
            attributions=attributions,
            base_value=base_prob,
            prediction_value=prob,
            feature_names=self.feature_names
        )
