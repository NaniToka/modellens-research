"""Gradient Boosted Decision Trees."""
import math
from typing import List, Optional
from .base import BaseModel
from .trees import DecisionTreeClassifier
from .registry import register_model

def _sigmoid(x: float) -> float:
    if x < -35.0:
        return 0.0
    if x > 35.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))

@register_model("gradient_boosting")
class GradientBoostingClassifier(BaseModel):
    """Additive ensemble of shallow regression trees minimizing logistic loss."""
    def __init__(self, n_estimators: int = 20, learning_rate: float = 0.1,
                 max_depth: int = 3, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.init_logit: float = 0.0
        self.trees: List[DecisionTreeClassifier] = []

    def fit(self, X: List[List[float]], y: List[int]):
        n_samples = len(X)
        p1 = sum(y) / n_samples
        p1 = max(1e-4, min(1.0 - 1e-4, p1))
        self.init_logit = math.log(p1 / (1.0 - p1))
        
        # Working raw predictions
        raw_preds = [self.init_logit] * n_samples
        self.trees = []

        for i in range(self.n_estimators):
            # Calculate negative gradients (pseudo-residuals)
            # grad = y - p
            residuals = [y[k] - _sigmoid(raw_preds[k]) for k in range(n_samples)]
            # Train tree to pseudo-binary pseudo-residuals
            pseudo_targets = [1 if r > 0.0 else 0 for r in residuals]
            tree = DecisionTreeClassifier(max_depth=self.max_depth, random_seed=self.random_seed + i * 29)
            tree.fit(X, pseudo_targets)
            self.trees.append(tree)

            # Update logits
            t_probs = tree.predict_proba(X)
            for k in range(n_samples):
                # Map [0, 1] probability to directional step
                step = (t_probs[k][1] - 0.5) * 2.0
                raw_preds[k] += self.learning_rate * step

        self.is_fitted = True
        return self

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted
        n_samples = len(X)
        raw_preds = [self.init_logit] * n_samples

        for tree in self.trees:
            t_probs = tree.predict_proba(X)
            for k in range(n_samples):
                step = (t_probs[k][1] - 0.5) * 2.0
                raw_preds[k] += self.learning_rate * step

        probs = []
        for raw in raw_preds:
            p1 = _sigmoid(raw)
            probs.append([1.0 - p1, p1])
        return probs
