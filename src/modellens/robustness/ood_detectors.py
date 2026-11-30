"""Out-of-Distribution (OOD) Detection Suite: Shrunk Mahalanobis, Energy Score, and k-NN Density."""
import math
from typing import List, Optional
from ..evaluation.error_detection_metrics import evaluate_error_detector


def _invert_matrix(mat: List[List[float]]) -> List[List[float]]:
    """Gauss-Jordan elimination matrix inversion with pivot regularization."""
    n = len(mat)
    aug = [list(row) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-8:
            diag = 1e-8
        aug[col] = [v / diag for v in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


class FullCovarianceMahalanobisOOD:
    """Computes full regularized covariance Mahalanobis distance with shrinkage for OOD scoring."""

    def __init__(self, shrinkage: float = 0.1):
        self.shrinkage = shrinkage
        self.mean: Optional[List[float]] = None
        self.inv_cov: Optional[List[List[float]]] = None

    def fit(self, X_in: List[List[float]]):
        n = len(X_in)
        d = len(X_in[0])
        self.mean = [sum(X_in[i][j] for i in range(n)) / n for j in range(d)]

        cov = [[0.0] * d for _ in range(d)]
        for row in X_in:
            diff = [row[j] - self.mean[j] for j in range(d)]
            for i in range(d):
                for j in range(d):
                    cov[i][j] += diff[i] * diff[j]
        denom = max(1, n - 1)
        for i in range(d):
            for j in range(d):
                cov[i][j] /= denom
            # Ledoit-Wolf style diagonal shrinkage
            cov[i][i] = (1.0 - self.shrinkage) * cov[i][i] + self.shrinkage * 1.0 + 1e-5
            for j in range(d):
                if i != j:
                    cov[i][j] *= (1.0 - self.shrinkage)

        self.inv_cov = _invert_matrix(cov)
        return self

    def score(self, X: List[List[float]]) -> List[float]:
        assert self.mean is not None and self.inv_cov is not None
        d = len(self.mean)
        scores = []
        for row in X:
            diff = [row[j] - self.mean[j] for j in range(d)]
            dist_sq = 0.0
            for i in range(d):
                tmp = sum(self.inv_cov[i][j] * diff[j] for j in range(d))
                dist_sq += diff[i] * tmp
            scores.append(math.sqrt(max(0.0, dist_sq)))
        return scores


class EnergyOODDetector:
    """Free energy OOD scoring: E(x) = -T * log sum_c exp(f_c(x) / T)."""

    def __init__(self, model, temperature: float = 1.0):
        self.model = model
        self.temperature = temperature

    def _extract_binary_logits(self, X: List[List[float]]) -> List[List[float]]:
        if hasattr(self.model, "predict_logits"):
            raw = self.model.predict_logits(X)
            return [[-0.5 * z, 0.5 * z] for z in raw]
        if getattr(self.model, "weights", None) is not None:
            w = self.model.weights
            b = getattr(self.model, "bias", 0.0)
            return [
                [-0.5 * (sum(wj * xj for wj, xj in zip(w, row)) + b),
                  0.5 * (sum(wj * xj for wj, xj in zip(w, row)) + b)]
                for row in X
            ]
        probs = self.model.predict_proba(X)
        out = []
        for p in probs:
            p1 = max(1e-6, min(1.0 - 1e-6, p[1]))
            z = math.log(p1 / (1.0 - p1))
            out.append([-0.5 * z, 0.5 * z])
        return out

    def score(self, X: List[List[float]]) -> List[float]:
        logit_pairs = self._extract_binary_logits(X)
        scores = []
        for logits in logit_pairs:
            max_l = max(logits)
            energy = -self.temperature * (
                max_l + math.log(sum(math.exp((l - max_l) / self.temperature) for l in logits))
            )
            scores.append(energy)
        return scores


class KNNOODDetector:
    """Non-parametric k-Nearest Neighbor Euclidean distance OOD detector."""

    def __init__(self, k: int = 5):
        self.k = k
        self.train_X: List[List[float]] = []

    def fit(self, X_in: List[List[float]]):
        self.train_X = [list(r) for r in X_in[:400]]
        return self

    def score(self, X: List[List[float]]) -> List[float]:
        scores = []
        for row in X:
            dists = sorted(
                math.sqrt(sum((a - b) ** 2 for a, b in zip(row, ref)))
                for ref in self.train_X
            )
            k_eff = min(self.k, len(dists))
            scores.append(dists[k_eff - 1] if k_eff > 0 else 0.0)
        return scores


def evaluate_ood_performance(scores_in: List[float], scores_out: List[float]):
    """Computes OOD AUROC, AUPRC, and FPR@95TPR (False Positive Rate at 95% In-Distribution TPR)."""
    labels = [0] * len(scores_in) + [1] * len(scores_out)
    all_scores = list(scores_in) + list(scores_out)
    det = evaluate_error_detector(labels, all_scores)

    # FPR@95TPR: threshold where 95% of OOD samples are detected (score >= thresh)
    sorted_out = sorted(scores_out)
    idx_5pct = max(0, int(0.05 * len(sorted_out)))
    thresh = sorted_out[idx_5pct] if sorted_out else 0.0
    fpr95 = sum(1 for s in scores_in if s >= thresh) / float(max(1, len(scores_in)))

    return {"ood_auroc": det.auroc, "ood_auprc": det.auprc, "fpr_at_95_tpr": fpr95}
