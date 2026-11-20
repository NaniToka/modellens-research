"""Numerical noise perturbation engines."""
import random
from typing import List

class GaussianNoisePerturbation:
    """Adds zero-mean Gaussian noise: x_pert = x + N(0, sigma^2)."""
    def __init__(self, sigma: float = 0.1, random_seed: int = 42):
        self.sigma = sigma
        self.random_seed = random_seed

    def perturb(self, X: List[List[float]]) -> List[List[float]]:
        rng = random.Random(self.random_seed)
        return [[val + rng.gauss(0.0, self.sigma) for val in row] for row in X]

class LaplaceNoisePerturbation:
    """Adds heavy-tailed Laplace noise for adversarial stress-testing."""
    def __init__(self, scale: float = 0.1, random_seed: int = 42):
        self.scale = scale
        self.random_seed = random_seed

    def perturb(self, X: List[List[float]]) -> List[List[float]]:
        rng = random.Random(self.random_seed)
        # Generate Laplace via difference of exponentials
        out = []
        for row in X:
            pert_row = []
            for val in row:
                u = rng.random() - 0.5
                sign = 1.0 if u >= 0 else -1.0
                noise = -self.scale * sign * math_log(1.0 - 2.0 * abs(u))
                pert_row.append(val + noise)
            out.append(pert_row)
        return out

class UniformNoisePerturbation:
    """Adds bounded uniform noise: x_pert = x + U(-eps, eps)."""
    def __init__(self, eps: float = 0.1, random_seed: int = 42):
        self.eps = eps
        self.random_seed = random_seed

    def perturb(self, X: List[List[float]]) -> List[List[float]]:
        rng = random.Random(self.random_seed)
        return [[val + rng.uniform(-self.eps, self.eps) for val in row] for row in X]

def math_log(x: float) -> float:
    import math
    return math.log(max(1e-12, min(1.0, x)))
