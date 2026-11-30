"""Evaluation metrics, fairness auditing, and statistical testing module."""
from .error_detection_metrics import evaluate_error_detector, ErrorDetectionMetrics
from .metrics import compute_classification_metrics, ClassificationMetrics
from .fairness import FairnessAuditor, FairnessAuditReport, SubgroupMetrics

__all__ = [
    "evaluate_error_detector", "ErrorDetectionMetrics",
    "compute_classification_metrics", "ClassificationMetrics",
    "FairnessAuditor", "FairnessAuditReport", "SubgroupMetrics",
]
