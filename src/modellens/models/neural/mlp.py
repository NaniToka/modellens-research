"""Multi-Layer Perceptron neural network with backpropagation."""
import math
import random
from typing import List, Optional
from ..base import BaseModel
from ..registry import register_model

def _relu(x: float) -> float:
    return max(0.0, x)

def _relu_grad(x: float) -> float:
    return 1.0 if x > 0.0 else 0.0

def _sigmoid(x: float) -> float:
    if x < -35.0: return 0.0
    if x > 35.0: return 1.0
    return 1.0 / (1.0 + math.exp(-x))

@register_model("mlp")
class MLPClassifier(BaseModel):
    """Feedforward Multi-Layer Perceptron (Input -> Hidden -> Hidden -> Output)."""
    def __init__(self, hidden_dim: int = 32, lr: float = 0.01,
                 n_epochs: int = 100, l2_reg: float = 1e-4, random_seed: int = 42):
        super().__init__(random_seed)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.n_epochs = n_epochs
        self.l2_reg = l2_reg
        self.W1: Optional[List[List[float]]] = None
        self.b1: Optional[List[float]] = None
        self.W2: Optional[List[float]] = None
        self.b2: float = 0.0

    def fit(self, X: List[List[float]], y: List[int]):
        n_samples = len(X)
        n_in = len(X[0])
        rng = random.Random(self.random_seed)

        # Xavier initialization
        std1 = math.sqrt(2.0 / (n_in + self.hidden_dim))
        self.W1 = [[rng.gauss(0.0, std1) for _ in range(self.hidden_dim)] for _ in range(n_in)]
        self.b1 = [0.0] * self.hidden_dim

        std2 = math.sqrt(2.0 / (self.hidden_dim + 1))
        self.W2 = [rng.gauss(0.0, std2) for _ in range(self.hidden_dim)]
        self.b2 = 0.0

        for _ in range(self.n_epochs):
            for i in range(n_samples):
                xi = X[i]
                target = float(y[i])

                # Forward pass
                # h = ReLU(x * W1 + b1)
                h_pre = [sum(xi[j] * self.W1[j][k] for j in range(n_in)) + self.b1[k] for k in range(self.hidden_dim)]
                h = [_relu(v) for v in h_pre]
                # out = sigmoid(h * W2 + b2)
                out_pre = sum(h[k] * self.W2[k] for k in range(self.hidden_dim)) + self.b2
                pred = _sigmoid(out_pre)

                # Backprop
                err = pred - target # dLoss/d(out_pre)
                dW2 = [err * h[k] + self.l2_reg * self.W2[k] for k in range(self.hidden_dim)]
                db2 = err

                dh = [err * self.W2[k] * _relu_grad(h_pre[k]) for k in range(self.hidden_dim)]
                dW1 = [[xi[j] * dh[k] + self.l2_reg * self.W1[j][k] for k in range(self.hidden_dim)] for j in range(n_in)]
                db1 = [dh[k] for k in range(self.hidden_dim)]

                # SGD updates
                for k in range(self.hidden_dim):
                    self.W2[k] -= self.lr * dW2[k]
                    self.b1[k] -= self.lr * db1[k]
                    for j in range(n_in):
                        self.W1[j][k] -= self.lr * dW1[j][k]
                self.b2 -= self.lr * db2

        self.is_fitted = True
        return self

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted and self.W1 is not None and self.W2 is not None
        n_in = len(self.W1)
        probs = []
        for row in X:
            h = [_relu(sum(row[j] * self.W1[j][k] for j in range(n_in)) + self.b1[k]) for k in range(self.hidden_dim)]
            z = sum(h[k] * self.W2[k] for k in range(self.hidden_dim)) + self.b2
            p1 = _sigmoid(z)
            probs.append([1.0 - p1, p1])
        return probs
