"""Adversarial Stress-Testing: Tabular FGSM, Boundary Probing, and Attribution Manipulation."""
import math
from dataclasses import dataclass
from typing import List


@dataclass
class AdversarialAuditReport:
    clean_accuracy: float
    adversarial_accuracy: float
    attack_success_rate: float
    mean_attribution_shift_cosine: float
    epsilon: float


class TabularAdversarialAuditor:
    """
    Executes gradient-sign perturbations (Tabular FGSM) to measure decision-boundary
    fragility and explanation manipulability under L_inf budget epsilon.
    """

    def __init__(self, model, epsilon: float = 0.20):
        self.model = model
        self.epsilon = epsilon

    def _estimate_loss_grad(self, x: List[float], y_true: int, delta: float = 1e-3) -> List[float]:
        d = len(x)
        grads = []
        for j in range(d):
            xp = list(x)
            xm = list(x)
            xp[j] += delta
            xm[j] -= delta
            pp = max(1e-12, self.model.predict_proba([xp])[0][y_true])
            pm = max(1e-12, self.model.predict_proba([xm])[0][y_true])
            # Gradient of NLL = -log P(y_true | x)
            grads.append((-math.log(pp) - (-math.log(pm))) / (2.0 * delta))
        return grads

    def generate_adversarial_examples(self, X: List[List[float]], y: List[int]) -> List[List[float]]:
        adv_X = []
        for row, label in zip(X, y):
            grad = self._estimate_loss_grad(row, label)
            x_adv = [
                row[j] + self.epsilon * (1.0 if g > 0 else (-1.0 if g < 0 else 0.0))
                for j, g in enumerate(grad)
            ]
            adv_X.append(x_adv)
        return adv_X

    def audit(self, X: List[List[float]], y: List[int], explainer=None) -> AdversarialAuditReport:
        clean_preds = self.model.predict(X)
        clean_acc = sum(p == yt for p, yt in zip(clean_preds, y)) / float(max(1, len(y)))

        adv_X = self.generate_adversarial_examples(X, y)
        adv_preds = self.model.predict(adv_X)
        adv_acc = sum(p == yt for p, yt in zip(adv_preds, y)) / float(max(1, len(y)))

        flipped = sum(1 for cp, ap, yt in zip(clean_preds, adv_preds, y) if cp == yt and ap != yt)
        correct_clean = max(1, sum(1 for cp, yt in zip(clean_preds, y) if cp == yt))
        asr = flipped / float(correct_clean)

        mean_cos = 1.0
        if explainer is not None and X:
            from ..explainability.stability.distance import cosine_similarity
            sims = []
            for x_c, x_a in zip(X[:15], adv_X[:15]):
                a_c = explainer.explain_instance(x_c).attributions
                a_a = explainer.explain_instance(x_a).attributions
                sims.append(cosine_similarity(a_c, a_a))
            mean_cos = sum(sims) / float(len(sims))

        return AdversarialAuditReport(
            clean_accuracy=clean_acc,
            adversarial_accuracy=adv_acc,
            attack_success_rate=asr,
            mean_attribution_shift_cosine=mean_cos,
            epsilon=self.epsilon,
        )
