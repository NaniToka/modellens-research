"""Unified robustness evaluation pipeline."""
from dataclasses import dataclass
from typing import List, Dict, Any
from .noise import GaussianNoisePerturbation
from ..calibration.metrics import expected_calibration_error

@dataclass
class RobustnessProfile:
    noise_levels: List[float]
    accuracies: List[float]
    eces: List[float]
    accuracy_drops: List[float]

class RobustnessEvaluator:
    """Evaluates model performance degradation across systematic noise levels."""
    def __init__(self, model, noise_levels: List[float] = None):
        self.model = model
        self.noise_levels = noise_levels or [0.0, 0.05, 0.1, 0.2, 0.5]

    def evaluate(self, X_test: List[List[float]], y_test: List[int]) -> RobustnessProfile:
        accuracies = []
        eces = []
        
        base_preds = self.model.predict(X_test)
        base_acc = sum(p == y for p, y in zip(base_preds, y_test)) / len(y_test)

        for nl in self.noise_levels:
            if nl == 0.0:
                X_pert = X_test
            else:
                X_pert = GaussianNoisePerturbation(sigma=nl).perturb(X_test)

            preds = self.model.predict(X_pert)
            probs = [p[1] for p in self.model.predict_proba(X_pert)]
            
            acc = sum(p == y for p, y in zip(preds, y_test)) / len(y_test)
            ece = expected_calibration_error(y_test, probs)
            accuracies.append(acc)
            eces.append(ece)

        acc_drops = [base_acc - a for a in accuracies]
        return RobustnessProfile(
            noise_levels=self.noise_levels,
            accuracies=accuracies,
            eces=eces,
            accuracy_drops=acc_drops
        )
