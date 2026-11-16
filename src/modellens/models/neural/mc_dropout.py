"""Monte Carlo Dropout wrapper for Bayesian predictive distributions."""
import random
from typing import List, Tuple
from ..base import BaseModel
from .mlp import MLPClassifier
from ..registry import register_model

@register_model("mc_dropout")
class MCDropoutClassifier(BaseModel):
    """
    Simulates Bayesian predictive distributions by applying stochastic dropout
    during inference across multiple forward passes.
    """
    def __init__(self, n_passes: int = 10, dropout_rate: float = 0.2,
                 hidden_dim: int = 32, lr: float = 0.01, n_epochs: int = 80, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_passes = n_passes
        self.dropout_rate = dropout_rate
        self.base_mlp = MLPClassifier(hidden_dim=hidden_dim, lr=lr, n_epochs=n_epochs, random_seed=random_seed)

    def fit(self, X: List[List[float]], y: List[int]):
        self.base_mlp.fit(X, y)
        self.is_fitted = True
        return self

    def _stochastic_pass(self, X: List[List[float]], seed: int) -> List[List[float]]:
        # Forward pass with random hidden unit dropout
        rng = random.Random(seed)
        W1 = self.base_mlp.W1
        b1 = self.base_mlp.b1
        W2 = self.base_mlp.W2
        b2 = self.base_mlp.b2
        n_in = len(W1)
        hidden_dim = len(b1)
        scale = 1.0 / (1.0 - self.dropout_rate)

        probs = []
        for row in X:
            # Apply dropout mask to hidden units
            mask = [1.0 if rng.random() >= self.dropout_rate else 0.0 for _ in range(hidden_dim)]
            h = [max(0.0, sum(row[j] * W1[j][k] for j in range(n_in)) + b1[k]) * mask[k] * scale for k in range(hidden_dim)]
            z = sum(h[k] * W2[k] for k in range(hidden_dim)) + b2
            # Sigmoid
            p1 = 1.0 / (1.0 + math_exp(-z))
            probs.append([1.0 - p1, p1])
        return probs

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        probs, _ = self.predict_with_uncertainty(X)
        return probs

    def predict_with_uncertainty(self, X: List[List[float]]) -> Tuple[List[List[float]], List[float]]:
        assert self.is_fitted
        n_samples = len(X)
        sample_probs = [self._stochastic_pass(X, self.random_seed + s * 43) for s in range(self.n_passes)]

        avg_probs = []
        variances = []
        for i in range(n_samples):
            p1_vals = [sample_probs[s][i][1] for s in range(self.n_passes)]
            mean_p1 = sum(p1_vals) / self.n_passes
            var = sum((p - mean_p1)**2 for p in p1_vals) / max(1, self.n_passes - 1)
            avg_probs.append([1.0 - mean_p1, mean_p1])
            variances.append(var)
        return avg_probs, variances

def math_exp(z: float) -> float:
    import math
    if z < -35.0: return 0.0
    if z > 35.0: return 1e15
    return math.exp(z)
