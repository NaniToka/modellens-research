"""Gradient Boosted Decision Trees using continuous regression tree pseudo-residuals."""
import math
from typing import List
from .base import BaseModel
from .trees import DecisionTreeRegressor
from .registry import register_model


def _sigmoid(x: float) -> float:
    if x < -35.0:
        return 0.0
    if x > 35.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


@register_model("gradient_boosting")
class GradientBoostingClassifier(BaseModel):
    """Additive ensemble of shallow regression trees minimizing binary logistic loss."""

    def __init__(self, n_estimators: int = 20, learning_rate: float = 0.15,
                 max_depth: int = 3, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_logit: float = 0.0
        self.trees: List[DecisionTreeRegressor] = []

    def fit(self, X: List[List[float]], y: List[int]):
        n_samples = len(X)
        p1 = sum(y) / max(1, n_samples)
        p1 = max(1e-4, min(1.0 - 1e-4, p1))
        self.init_logit = math.log(p1 / (1.0 - p1))

        raw_preds = [self.init_logit] * n_samples
        self.trees = []

        for _ in range(self.n_estimators):
            residuals = [float(y[k]) - _sigmoid(raw_preds[k]) for k in range(n_samples)]
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=2)
            tree.fit(X, residuals)
            self.trees.append(tree)

            preds = tree.predict(X)
            for k in range(n_samples):
                raw_preds[k] += self.learning_rate * preds[k] * 4.0

        self.is_fitted = True
        return self

    def predict_logits(self, X: List[List[float]]) -> List[float]:
        assert self.is_fitted
        n_samples = len(X)
        raw_preds = [self.init_logit] * n_samples
        for tree in self.trees:
            preds = tree.predict(X)
            for k in range(n_samples):
                raw_preds[k] += self.learning_rate * preds[k] * 4.0
        return raw_preds

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        logits = self.predict_logits(X)
        return [[1.0 - _sigmoid(z), _sigmoid(z)] for z in logits]
