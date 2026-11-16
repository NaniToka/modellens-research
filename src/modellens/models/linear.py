"""Linear models: Logistic Regression and Linear Support Vector Classifier."""
import math
import random
from typing import List, Optional
from .base import BaseModel
from .registry import register_model

def _sigmoid(z: float) -> float:
    if z < -35.0:
        return 0.0
    if z > 35.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))

@register_model("logistic_regression")
class LogisticRegression(BaseModel):
    """L2-regularized binary logistic regression optimized via gradient descent."""
    def __init__(self, lr: float = 0.05, n_iter: int = 300, l2_reg: float = 1e-3, random_seed: int = 42):
        super().__init__(random_seed)
        self.lr = lr
        self.n_iter = n_iter
        self.l2_reg = l2_reg
        self.weights: Optional[List[float]] = None
        self.bias: float = 0.0

    def fit(self, X: List[List[float]], y: List[int]):
        n_samples = len(X)
        n_features = len(X[0])
        rng = random.Random(self.random_seed)
        self.weights = [(rng.random() - 0.5) * 0.01 for _ in range(n_features)]
        self.bias = 0.0

        for _ in range(self.n_iter):
            # Compute gradients
            dw = [0.0] * n_features
            db = 0.0
            for i in range(n_samples):
                z = sum(w * x for w, x in zip(self.weights, X[i])) + self.bias
                p = _sigmoid(z)
                err = p - float(y[i])
                for j in range(n_features):
                    dw[j] += err * X[i][j]
                db += err

            # Update with L2 regularization
            for j in range(n_features):
                grad = (dw[j] / n_samples) + self.l2_reg * self.weights[j]
                self.weights[j] -= self.lr * grad
            self.bias -= self.lr * (db / n_samples)

        self.is_fitted = True
        return self

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted and self.weights is not None
        probs = []
        for row in X:
            z = sum(w * x for w, x in zip(self.weights, row)) + self.bias
            p1 = _sigmoid(z)
            probs.append([1.0 - p1, p1])
        return probs

@register_model("linear_svc")
class LinearSVC(BaseModel):
    """Linear Support Vector Classifier optimizing soft-margin hinge loss."""
    def __init__(self, lr: float = 0.01, n_iter: int = 250, C: float = 1.0, random_seed: int = 42):
        super().__init__(random_seed)
        self.lr = lr
        self.n_iter = n_iter
        self.C = C
        self.weights: Optional[List[float]] = None
        self.bias: float = 0.0

    def fit(self, X: List[List[float]], y: List[int]):
        n_samples = len(X)
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0

        # Subgradient descent on Hinge Loss
        for _ in range(self.n_iter):
            for i in range(n_samples):
                # Target in {-1, 1}
                yi = 1.0 if y[i] == 1 else -1.0
                margin = yi * (sum(w * x for w, x in zip(self.weights, X[i])) + self.bias)
                if margin < 1.0:
                    for j in range(n_features):
                        self.weights[j] = (1.0 - self.lr) * self.weights[j] + self.lr * self.C * yi * X[i][j]
                    self.bias += self.lr * self.C * yi
                else:
                    for j in range(n_features):
                        self.weights[j] = (1.0 - self.lr) * self.weights[j]

        self.is_fitted = True
        return self

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted and self.weights is not None
        probs = []
        for row in X:
            z = sum(w * x for w, x in zip(self.weights, row)) + self.bias
            # Sigmoid link for probability approximation
            p1 = _sigmoid(z)
            probs.append([1.0 - p1, p1])
        return probs
