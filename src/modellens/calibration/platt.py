"""Platt scaling (Logistic Calibration)."""
import math
from typing import List

def _sigmoid(z: float) -> float:
    if z < -35.0: return 0.0
    if z > 35.0: return 1.0
    return 1.0 / (1.0 + math.exp(-z))

class PlattScaler:
    """
    Fits logistic calibration parameters A and B such that:
    P(Y=1 | score) = 1 / (1 + exp(A * score + B)).
    """
    def __init__(self, lr: float = 0.05, n_iter: int = 150):
        self.lr = lr
        self.n_iter = n_iter
        self.A: float = -1.0
        self.B: float = 0.0
        self.is_fitted = False

    def fit(self, scores: List[float], y: List[int]):
        n = len(scores)
        self.A = -1.0
        self.B = 0.0
        
        for _ in range(self.n_iter):
            dA = 0.0
            dB = 0.0
            for s, label in zip(scores, y):
                p = _sigmoid(-(self.A * s + self.B))
                err = p - float(label)
                dA += -err * s
                dB += -err
            self.A -= self.lr * (dA / n)
            self.B -= self.lr * (dB / n)
            
        self.is_fitted = True
        return self

    def predict_proba(self, scores: List[float]) -> List[float]:
        assert self.is_fitted
        return [_sigmoid(-(self.A * s + self.B)) for s in scores]
