"""Identification and quantification of silent overconfident prediction failures."""
from dataclasses import dataclass
from typing import List

@dataclass
class SilentFailureReport:
    silent_failure_rate: float
    total_errors: int
    silent_errors: int
    silent_indices: List[int]

def identify_silent_failures(y_true: List[int], y_pred: List[int], y_probs: List[float],
                             confidence_threshold: float = 0.85) -> SilentFailureReport:
    """
    Identifies predictions that are incorrect despite high confidence (prob >= threshold).
    Silent Failure Rate (SFR) = (silent_errors / total_samples).
    """
    n = len(y_true)
    silent_indices = []
    total_errors = 0

    for i in range(n):
        conf = max(y_probs[i], 1.0 - y_probs[i])
        is_error = (y_pred[i] != y_true[i])
        if is_error:
            total_errors += 1
            if conf >= confidence_threshold:
                silent_indices.append(i)

    sfr = len(silent_indices) / float(n) if n > 0 else 0.0
    return SilentFailureReport(
        silent_failure_rate=sfr,
        total_errors=total_errors,
        silent_errors=len(silent_indices),
        silent_indices=silent_indices
    )
