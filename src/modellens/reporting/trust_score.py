"""Executive Trustworthiness Scorecard aggregating reliability pillars into a 0-100 Trust Index."""
from dataclasses import dataclass
from typing import Dict


@dataclass
class TrustScorecard:
    overall_score: float
    grade: str
    sla_status: str  # "PASS", "WARN", "FAIL"
    pillar_scores: Dict[str, float]
    sla_violations: list


class TrustworthinessScorer:
    """
    Computes weighted Enterprise AI Trustworthiness Index (0 to 100) across 6 core pillars:
    1. Predictive Accuracy (20%)
    2. Probability Calibration 1 - ECE (20%)
    3. Explanation Stability Spearman (20%)
    4. Shift Retention Ratio (15%)
    5. Error Detection AUROC (15%)
    6. Fairness Parity (10%)
    """

    WEIGHTS = {
        "accuracy": 0.20,
        "calibration": 0.20,
        "explanation_stability": 0.20,
        "shift_robustness": 0.15,
        "error_detection": 0.15,
        "fairness": 0.10,
    }

    def score(
        self,
        accuracy: float,
        ece: float,
        spearman_stability: float,
        shifted_accuracy_ratio: float,
        detector_auroc: float,
        fairness_dp_diff: float = 0.05,
    ) -> TrustScorecard:
        pillars = {
            "accuracy": max(0.0, min(1.0, accuracy)) * 100.0,
            "calibration": max(0.0, min(1.0, 1.0 - ece)) * 100.0,
            "explanation_stability": max(0.0, min(1.0, (spearman_stability + 1.0) * 0.5 if spearman_stability < 0 else spearman_stability)) * 100.0,
            "shift_robustness": max(0.0, min(1.0, shifted_accuracy_ratio)) * 100.0,
            "error_detection": max(0.0, min(1.0, (detector_auroc - 0.5) * 2.0)) * 100.0,
            "fairness": max(0.0, min(1.0, 1.0 - fairness_dp_diff)) * 100.0,
        }

        overall = sum(pillars[k] * self.WEIGHTS[k] for k in self.WEIGHTS)

        if overall >= 90: grade = "A+"
        elif overall >= 85: grade = "A"
        elif overall >= 80: grade = "B+"
        elif overall >= 72: grade = "B"
        elif overall >= 60: grade = "C"
        else: grade = "F"

        violations = []
        if ece > 0.10:
            violations.append(f"Calibration ECE ({ece:.3f}) exceeds SLA ceiling (0.100)")
        if shifted_accuracy_ratio < 0.70:
            violations.append(f"Distribution shift retention ({shifted_accuracy_ratio:.2%}) below SLA floor (70%)")
        if spearman_stability < 0.75:
            violations.append(f"Explanation stability ({spearman_stability:.3f}) below threshold (0.750)")
        if fairness_dp_diff > 0.15:
            violations.append(f"Demographic parity gap ({fairness_dp_diff:.3f}) exceeds 0.150 policy limit")

        sla_status = "PASS" if not violations else ("WARN" if len(violations) == 1 and overall >= 72 else "FAIL")
        return TrustScorecard(
            overall_score=round(overall, 2),
            grade=grade,
            sla_status=sla_status,
            pillar_scores={k: round(v, 2) for k, v in pillars.items()},
            sla_violations=violations,
        )
