"""Tie-aware AUROC, AUPRC, and Brier Score metrics for prediction error detectors."""
from dataclasses import dataclass
from typing import List


@dataclass
class ErrorDetectionMetrics:
    auroc: float
    auprc: float
    brier: float


def _average_ranks_ascending(values: List[float]) -> List[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def evaluate_error_detector(y_error_true: List[int], risk_scores: List[float]) -> ErrorDetectionMetrics:
    """
    Evaluates detector ranking of erroneous predictions (label 1: error, label 0: correct).
    Computes tie-aware Wilcoxon-Mann-Whitney AUROC, trapezoidal AUPRC, and Brier Score.
    """
    n = len(y_error_true)
    n_pos = sum(y_error_true)
    n_neg = n - n_pos

    if n == 0 or n_pos == 0 or n_neg == 0:
        brier = sum((s - float(y)) ** 2 for s, y in zip(risk_scores, y_error_true)) / float(max(1, n))
        return ErrorDetectionMetrics(auroc=0.5, auprc=0.0 if n_pos == 0 else 1.0, brier=brier)

    ranks = _average_ranks_ascending(risk_scores)
    rank_sum = sum(ranks[i] for i in range(n) if y_error_true[i] == 1)
    u_stat = rank_sum - (n_pos * (n_pos + 1)) / 2.0
    auroc = max(0.0, min(1.0, u_stat / float(n_pos * n_neg)))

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

    brier = sum((s - float(y)) ** 2 for s, y in zip(risk_scores, y_error_true)) / float(n)
    return ErrorDetectionMetrics(auroc=auroc, auprc=auprc, brier=brier)
