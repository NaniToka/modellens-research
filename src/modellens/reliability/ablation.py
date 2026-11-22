"""Ablation engine systematically removing reliability feature signals."""
from typing import List, Dict, Any
from .detector import SecondaryReliabilityClassifier
from ..evaluation.error_detection_metrics import evaluate_error_detector

# Signal index mapping:
# 0: Uncertainty (u)
# 1: Confidence gap (c)
# 2: Volatility (v)
# 3: Explanation instability (s)
# 4: Anomaly distance (d)

ABLATION_CONFIGS = {
    "A_confidence_only": [1],
    "B_instability_only": [3],
    "C_conf_and_instability": [1, 3],
    "D_conf_and_anomaly": [1, 4],
    "E_full_all_signals": [0, 1, 2, 3, 4]
}

def run_reliability_ablation(Z_train: List[List[float]], y_err_train: List[int],
                            Z_test: List[List[float]], y_err_test: List[int]) -> Dict[str, Dict[str, float]]:
    """
    Evaluates Configurations A through E to isolate marginal contribution of explanation signals.
    """
    results = {}
    for name, indices in ABLATION_CONFIGS.items():
        Z_tr_sub = [[row[idx] for idx in indices] for row in Z_train]
        Z_te_sub = [[row[idx] for idx in indices] for row in Z_test]

        clf = SecondaryReliabilityClassifier(n_iter=100)
        clf.fit(Z_tr_sub, y_err_train)
        pred_err_probs = clf.predict_error_probability(Z_te_sub)

        metrics = evaluate_error_detector(y_err_test, pred_err_probs)
        results[name] = {
            "auroc": metrics.auroc,
            "auprc": metrics.auprc,
            "brier": metrics.brier
        }
    return results
