"""Comprehensive binary classification performance metrics."""
import math
from dataclasses import dataclass
from typing import List
from .error_detection_metrics import evaluate_error_detector


@dataclass
class ClassificationMetrics:
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1_score: float
    mcc: float
    roc_auc: float
    pr_auc: float


def compute_classification_metrics(y_true: List[int], y_pred: List[int], y_probs: List[float]) -> ClassificationMetrics:
    """Computes full suite of thresholded and ranking classification metrics."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    n = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / float(n)
    tpr = tp / float(max(1, tp + fn))
    tnr = tn / float(max(1, tn + fp))
    bal_acc = 0.5 * (tpr + tnr)
    prec = tp / float(max(1, tp + fp))
    rec = tpr
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    mcc_denom = math.sqrt(float(max(1, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom

    rank_m = evaluate_error_detector(y_true, y_probs)
    return ClassificationMetrics(
        accuracy=acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        mcc=mcc,
        roc_auc=rank_m.auroc,
        pr_auc=rank_m.auprc,
    )
