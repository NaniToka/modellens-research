"""Split Conformal Prediction engine with finite-sample coverage guarantees."""
import math
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class ConformalPredictionResult:
    prediction_sets: List[List[int]]
    empirical_coverage: float
    average_set_size: float
    singleton_rate: float
    empty_set_rate: float
    quantile_threshold: float


def _finite_sample_quantile(scores: List[float], alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    sorted_s = sorted(scores)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    idx = min(n - 1, max(0, int(math.ceil(level * n)) - 1))
    return sorted_s[idx]


class SplitConformalClassifier:
    """
    Distribution-free Split Conformal Prediction for binary classification.
    Guarantees P(Y in C_alpha(X)) >= 1 - alpha under exchangeability.
    Uses non-conformity score s(x, y) = 1 - P_hat(Y = y | x).
    """

    def __init__(self, model, alpha: float = 0.10):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1.")
        self.model = model
        self.alpha = alpha
        self.q_hat: float = 1.0
        self.is_calibrated = False

    def calibrate(self, X_calib: List[List[float]], y_calib: List[int]):
        probs = self.model.predict_proba(X_calib)
        scores = [1.0 - probs[i][y_calib[i]] for i in range(len(y_calib))]
        self.q_hat = _finite_sample_quantile(scores, self.alpha)
        self.is_calibrated = True
        return self

    def predict_sets(self, X: List[List[float]]) -> List[List[int]]:
        assert self.is_calibrated, "SplitConformalClassifier must be calibrated first."
        probs = self.model.predict_proba(X)
        sets: List[List[int]] = []
        for p in probs:
            pset = [cls_idx for cls_idx in range(len(p)) if (1.0 - p[cls_idx]) <= self.q_hat + 1e-12]
            sets.append(pset)
        return sets

    def evaluate(self, X: List[List[float]], y: List[int]) -> ConformalPredictionResult:
        sets = self.predict_sets(X)
        n = max(1, len(y))
        covered = sum(1 for s, label in zip(sets, y) if label in s)
        singletons = sum(1 for s in sets if len(s) == 1)
        empties = sum(1 for s in sets if len(s) == 0)
        avg_size = sum(len(s) for s in sets) / float(n)
        return ConformalPredictionResult(
            prediction_sets=sets,
            empirical_coverage=covered / float(n),
            average_set_size=avg_size,
            singleton_rate=singletons / float(n),
            empty_set_rate=empties / float(n),
            quantile_threshold=self.q_hat,
        )
