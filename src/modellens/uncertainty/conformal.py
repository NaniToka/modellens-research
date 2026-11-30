"""Split Conformal Prediction, Adaptive Prediction Sets (APS), and Mondrian Class-Conditional Conformal Predictors."""
import math
import random
from dataclasses import dataclass
from typing import List, Dict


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
    Distribution-free Split Conformal Prediction for classification.
    Guarantees P(Y in C_alpha(X)) >= 1 - alpha under exchangeability.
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
        return [
            [cls_idx for cls_idx in range(len(p)) if (1.0 - p[cls_idx]) <= self.q_hat + 1e-12]
            for p in probs
        ]

    def evaluate(self, X: List[List[float]], y: List[int]) -> ConformalPredictionResult:
        sets = self.predict_sets(X)
        n = max(1, len(y))
        covered = sum(1 for s, label in zip(sets, y) if label in s)
        singletons = sum(1 for s in sets if len(s) == 1)
        empties = sum(1 for s in sets if len(s) == 0)
        return ConformalPredictionResult(
            prediction_sets=sets,
            empirical_coverage=covered / float(n),
            average_set_size=sum(len(s) for s in sets) / float(n),
            singleton_rate=singletons / float(n),
            empty_set_rate=empties / float(n),
            quantile_threshold=self.q_hat,
        )


class AdaptivePredictionSetsClassifier(SplitConformalClassifier):
    """
    Adaptive Prediction Sets (APS) conformal classifier (Romano et al., 2020).
    Uses cumulative sorted class probability mass as the adaptive non-conformity score.
    """

    def __init__(self, model, alpha: float = 0.10, randomized: bool = True, random_seed: int = 42):
        super().__init__(model, alpha=alpha)
        self.randomized = randomized
        self.random_seed = random_seed

    def _aps_score(self, prob_vec: List[float], true_cls: int, u: float) -> float:
        order = sorted(range(len(prob_vec)), key=lambda c: prob_vec[c], reverse=True)
        cum = 0.0
        for c in order:
            p_c = prob_vec[c]
            if c == true_cls:
                return cum + (u * p_c if self.randomized else p_c)
            cum += p_c
        return 1.0

    def calibrate(self, X_calib: List[List[float]], y_calib: List[int]):
        rng = random.Random(self.random_seed)
        probs = self.model.predict_proba(X_calib)
        scores = [self._aps_score(probs[i], y_calib[i], rng.random()) for i in range(len(y_calib))]
        self.q_hat = _finite_sample_quantile(scores, self.alpha)
        self.is_calibrated = True
        return self

    def predict_sets(self, X: List[List[float]]) -> List[List[int]]:
        assert self.is_calibrated
        rng = random.Random(self.random_seed + 99)
        probs = self.model.predict_proba(X)
        sets: List[List[int]] = []
        for p in probs:
            order = sorted(range(len(p)), key=lambda c: p[c], reverse=True)
            cum = 0.0
            pset = []
            u = rng.random() if self.randomized else 1.0
            for c in order:
                pset.append(c)
                if cum + u * p[c] >= self.q_hat:
                    break
                cum += p[c]
            sets.append(sorted(pset))
        return sets


class MondrianConformalClassifier(SplitConformalClassifier):
    """
    Class-conditional Mondrian Conformal Predictor providing equalized coverage
    guarantees per class (critical under severe class imbalance such as fraud detection).
    """

    def __init__(self, model, alpha: float = 0.10):
        super().__init__(model, alpha=alpha)
        self.class_quantiles: Dict[int, float] = {}

    def calibrate(self, X_calib: List[List[float]], y_calib: List[int]):
        probs = self.model.predict_proba(X_calib)
        by_class: Dict[int, List[float]] = {}
        for i, label in enumerate(y_calib):
            by_class.setdefault(label, []).append(1.0 - probs[i][label])
        self.class_quantiles = {
            cls_idx: _finite_sample_quantile(cls_scores, self.alpha)
            for cls_idx, cls_scores in by_class.items()
        }
        self.q_hat = max(self.class_quantiles.values()) if self.class_quantiles else 1.0
        self.is_calibrated = True
        return self

    def predict_sets(self, X: List[List[float]]) -> List[List[int]]:
        assert self.is_calibrated
        probs = self.model.predict_proba(X)
        sets = []
        for p in probs:
            pset = [
                c for c in range(len(p))
                if (1.0 - p[c]) <= self.class_quantiles.get(c, self.q_hat) + 1e-12
            ]
            sets.append(pset)
        return sets
