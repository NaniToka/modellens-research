"""Local Lipschitz Continuity estimator for post-hoc explanations (Alvarez-Melis & Jaakkola, 2018)."""
import math
import random
from typing import List


class LocalLipschitzEstimator:
    """
    Estimates local Lipschitz constant around x:
    L_hat(x) = max_{x' in B_eps(x)} ||phi(x) - phi(x')||_2 / ||x - x'||_2.
    Lower values indicate tighter local explanation smoothness.
    """

    def __init__(self, explainer, n_neighbors: int = 12, radius: float = 0.05, random_seed: int = 42):
        self.explainer = explainer
        self.n_neighbors = n_neighbors
        self.radius = radius
        self.random_seed = random_seed

    def estimate(self, x: List[float]) -> float:
        base_attr = self.explainer.explain_instance(x).attributions
        d = len(x)
        rng = random.Random(self.random_seed)
        max_ratio = 0.0

        for _ in range(self.n_neighbors):
            delta = [rng.gauss(0.0, self.radius) for _ in range(d)]
            x_norm = math.sqrt(sum(v * v for v in delta))
            if x_norm < 1e-12:
                continue
            x_pert = [x[j] + delta[j] for j in range(d)]
            pert_attr = self.explainer.explain_instance(x_pert).attributions
            phi_norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(base_attr, pert_attr)))
            ratio = phi_norm / x_norm
            if ratio > max_ratio:
                max_ratio = ratio

        return max_ratio
