"""Temperature scaling for neural network logits."""
import math
from typing import List

def _sigmoid(z: float) -> float:
    if z < -35.0: return 0.0
    if z > 35.0: return 1.0
    return 1.0 / (1.0 + math.exp(-z))

class TemperatureScaler:
    """
    Optimizes a single scalar temperature T > 0 on validation logits:
    p_hat = sigmoid(logit / T).
    """
    def __init__(self, lr: float = 0.02, n_iter: int = 100):
        self.lr = lr
        self.n_iter = n_iter
        self.temperature: float = 1.0
        self.is_fitted = False

    def fit(self, logits: List[float], y: List[int]):
        n = len(logits)
        T = 1.0
        
        for _ in range(self.n_iter):
            grad = 0.0
            for z, label in zip(logits, y):
                p = _sigmoid(z / T)
                err = p - float(label)
                # dNLL/dT = - (err * z) / T^2
                grad += -(err * z) / (T**2)
            T -= self.lr * (grad / n)
            T = max(0.05, min(10.0, T)) # Clamp to valid positive range
            
        self.temperature = T
        self.is_fitted = True
        return self

    def predict_proba(self, logits: List[float]) -> List[float]:
        assert self.is_fitted
        return [_sigmoid(z / self.temperature) for z in logits]
