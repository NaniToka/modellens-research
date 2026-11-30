"""Reliability analysis, error detection, conformal abstention, and selective prediction."""
from .silent_failures import identify_silent_failures, SilentFailureReport
from .feature_reliance import track_feature_reliance
from .counterexamples import analyze_stable_wrong_predictions
from .conformal_abstention import ConformalAbstentionGate, AbstentionDecision

__all__ = [
    "identify_silent_failures", "SilentFailureReport",
    "track_feature_reliance", "analyze_stable_wrong_predictions",
    "ConformalAbstentionGate", "AbstentionDecision",
]
