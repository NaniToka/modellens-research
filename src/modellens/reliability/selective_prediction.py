"""Selective Prediction and Risk-Coverage evaluation."""
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class SelectiveCurve:
    coverages: List[float]
    selective_risks: List[float]
    aurc: float # Area under risk-coverage curve

class SelectivePredictor:
    """
    Evaluates selective prediction where model accepts predictions with risk score <= tau
    and abstains on higher risk instances.
    """
    def __init__(self, risk_scores: List[float], y_true: List[int], y_pred: List[int]):
        self.risk_scores = risk_scores
        self.y_true = y_true
        self.y_pred = y_pred

    def compute_curve(self, n_thresholds: int = 20) -> SelectiveCurve:
        n = len(self.y_true)
        # Sort instances by risk ascending
        paired = sorted(zip(self.risk_scores, self.y_true, self.y_pred), key=lambda x: x[0])
        
        coverages = []
        selective_risks = []

        step = max(1, n // n_thresholds)
        for k in range(step, n + 1, step):
            accepted = paired[:k]
            cov = len(accepted) / float(n)
            errs = sum(1 for _, yt, yp in accepted if yt != yp)
            risk = errs / float(len(accepted))
            coverages.append(cov)
            selective_risks.append(risk)

        # Trapezoidal area under curve (AURC)
        aurc = 0.0
        for i in range(len(coverages) - 1):
            dc = coverages[i + 1] - coverages[i]
            mr = 0.5 * (selective_risks[i] + selective_risks[i + 1])
            aurc += dc * mr

        return SelectiveCurve(coverages=coverages, selective_risks=selective_risks, aurc=aurc)
