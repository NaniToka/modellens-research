"""Baseline reliability detectors D1 through D7."""
from typing import List
from ..uncertainty.entropy import predictive_entropy

def score_detector_d1(probabilities: List[List[float]]) -> List[float]:
    """D1: Confidence alone (Confidence Gap: 1 - max p). Higher means more likely error."""
    return [1.0 - max(p) for p in probabilities]

def score_detector_d2(probabilities: List[List[float]]) -> List[float]:
    """D2: Predictive entropy alone."""
    return [predictive_entropy(p) for p in probabilities]

def score_detector_d3(anomaly_scores: List[float]) -> List[float]:
    """D3: Input anomaly score alone (Mahalanobis distance)."""
    return list(anomaly_scores)

def score_detector_d4(instability_scores: List[float]) -> List[float]:
    """D4: Explanation instability alone (1 - Spearman rho)."""
    return list(instability_scores)

def score_detector_d5(probabilities: List[List[float]]) -> List[float]:
    """D5: Confidence + Uncertainty combination."""
    return [0.5 * (1.0 - max(p)) + 0.5 * predictive_entropy(p) for p in probabilities]

def score_detector_d6(probabilities: List[List[float]], instability_scores: List[float]) -> List[float]:
    """D6: Confidence + Explanation Instability combination."""
    return [0.5 * (1.0 - max(p)) + 0.5 * s for p, s in zip(probabilities, instability_scores)]

def score_detector_d7(meta_detector, Z: List[List[float]]) -> List[float]:
    """D7: Full combined reliability feature vector via Secondary Classifier."""
    return meta_detector.predict_error_probability(Z)
