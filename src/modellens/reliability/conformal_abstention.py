"""Conformal Risk Control coupling conformal prediction sets with explanation stability."""
from dataclasses import dataclass
from typing import List
from ..uncertainty.conformal import SplitConformalClassifier


@dataclass
class AbstentionDecision:
    accepted_indices: List[int]
    abstained_indices: List[int]
    coverage: float
    selective_risk: float
    abstention_reasons: List[str]


class ConformalAbstentionGate:
    """
    Couples distribution-free Split Conformal Prediction set cardinality (|C(x)| != 1)
    with local explanation stability thresholds to decide when to accept or escalate predictions.
    """

    def __init__(self, conformal_predictor: SplitConformalClassifier, min_stability: float = 0.70):
        self.conformal = conformal_predictor
        self.min_stability = min_stability

    def evaluate_gate(
        self,
        X: List[List[float]],
        y_true: List[int],
        y_pred: List[int],
        stability_scores: List[float],
    ) -> AbstentionDecision:
        sets = self.conformal.predict_sets(X)
        accepted = []
        abstained = []
        reasons = []

        for i in range(len(X)):
            pset = sets[i]
            stab = stability_scores[i]
            if len(pset) == 0:
                abstained.append(i)
                reasons.append("empty_conformal_set_ood")
            elif len(pset) > 1:
                abstained.append(i)
                reasons.append("ambiguous_prediction_set")
            elif stab < self.min_stability:
                abstained.append(i)
                reasons.append("unstable_explanation")
            else:
                accepted.append(i)
                reasons.append("accepted")

        n = max(1, len(X))
        coverage = len(accepted) / float(n)
        if accepted:
            errs = sum(1 for i in accepted if y_pred[i] != y_true[i])
            risk = errs / float(len(accepted))
        else:
            risk = 0.0

        return AbstentionDecision(
            accepted_indices=accepted,
            abstained_indices=abstained,
            coverage=coverage,
            selective_risk=risk,
            abstention_reasons=reasons,
        )
