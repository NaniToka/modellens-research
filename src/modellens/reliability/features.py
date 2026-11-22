"""Extraction of multi-signal Reliability Feature Vectors."""
from dataclasses import dataclass
from typing import List
from ..uncertainty.entropy import predictive_entropy
from ..explainability.stability.evaluator import ExplanationStabilityEvaluator
from ..robustness.anomaly import MahalanobisAnomalyScorer

@dataclass
class ReliabilityVector:
    uncertainty: float    # u_i: predictive entropy
    confidence_gap: float # c_i: 1.0 - max(p)
    volatility: float     # v_i: prediction shift under jitter
    instability: float    # s_i: 1.0 - mean Spearman rank correlation
    anomaly_score: float  # d_i: Mahalanobis distance

    def to_list(self) -> List[float]:
        return [self.uncertainty, self.confidence_gap, self.volatility, self.instability, self.anomaly_score]

class ReliabilityFeatureExtractor:
    """
    Extracts 5-dimensional reliability feature vectors z_i = [u_i, c_i, v_i, s_i, d_i]
    evaluating predictive uncertainty, confidence, volatility, explanation instability,
    and distribution anomaly.
    """
    def __init__(self, model, explainer, anomaly_scorer: MahalanobisAnomalyScorer):
        self.model = model
        self.explainer = explainer
        self.anomaly_scorer = anomaly_scorer
        self.stability_evaluator = ExplanationStabilityEvaluator(explainer, n_perturbations=4, noise_std=0.05)

    def extract_instance(self, x: List[float]) -> ReliabilityVector:
        # 1. Uncertainty & Confidence
        probs = self.model.predict_proba([x])[0]
        u = predictive_entropy(probs)
        c = 1.0 - max(probs)

        # 2. Volatility under neighborhood jitter
        d = len(x)
        x_jitter = [v + 0.05 for v in x]
        p_jitter = self.model.predict_proba([x_jitter])[0]
        v = abs(probs[1] - p_jitter[1])

        # 3. Explanation Instability
        stab_metrics = self.stability_evaluator.evaluate_instance(x)
        s = 1.0 - max(-1.0, min(1.0, stab_metrics.spearman_rank_corr))

        # 4. Anomaly score
        d_score = self.anomaly_scorer.score([x])[0]

        return ReliabilityVector(
            uncertainty=u,
            confidence_gap=c,
            volatility=v,
            instability=s,
            anomaly_score=d_score
        )

    def extract_dataset(self, X: List[List[float]]) -> List[List[float]]:
        return [self.extract_instance(row).to_list() for row in X]
