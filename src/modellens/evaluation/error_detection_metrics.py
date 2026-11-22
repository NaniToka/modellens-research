"""AUROC, AUPRC, and Brier Score metrics for prediction error detectors."""
from dataclasses import dataclass
from typing import List

@dataclass
class ErrorDetectionMetrics:
    auroc: float
    auprc: float
    brier: float

def evaluate_error_detector(y_error_true: List[int], risk_scores: List[float]) -> ErrorDetectionMetrics:
    """
    Evaluates detector ranking of erroneous predictions (label 1: error, label 0: correct).
    Computes Wilcoxon-Mann-Whitney AUROC and trapezoidal AUPRC.
    """
    n = len(y_error_true)
    n_pos = sum(y_error_true)
    n_neg = n - n_pos

    if n_pos == 0 or n_neg == 0:
        return ErrorDetectionMetrics(auroc=0.5, auprc=0.0, brier=0.0)

    # Wilcoxon-Mann-Whitney AUROC
    paired = sorted(zip(risk_scores, y_error_true), key=lambda x: x[0])
    rank_sum = sum(rank + 1 for rank, (_, label) in enumerate(paired) if label == 1)
    u_stat = rank_sum - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / (n_pos * n_neg)
    auroc = max(0.0, min(1.0, auroc))

    # Precision-Recall Curve approximation
    paired_desc = sorted(zip(risk_scores, y_error_true), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    recalls = [0.0]
    precisions = [1.0]

    for _, label in paired_desc:
        if label == 1:
            tp += 1
        else:
            fp += 1
        r = tp / float(n_pos)
        p = tp / float(tp + fp)
        recalls.append(r)
        precisions.append(p)

    auprc = 0.0
    for i in range(len(recalls) - 1):
        dr = recalls[i + 1] - recalls[i]
        mp = 0.5 * (precisions[i] + precisions[i + 1])
        auprc += dr * mp

    # Brier score
    brier = sum((s - float(y))**2 for s, y in zip(risk_scores, y_error_true)) / float(n)

    return ErrorDetectionMetrics(auroc=auroc, auprc=auprc, brier=brier)
