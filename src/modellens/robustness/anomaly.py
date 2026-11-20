"""Anomaly and Out-of-Distribution scoring."""
import math
from typing import List, Optional

class MahalanobisAnomalyScorer:
    """
    Computes Mahalanobis distance from training distribution centroid:
    D_M(x) = sqrt((x - mu)^T Sigma^-1 (x - mu)).
    Diagonal covariance approximation used for numerical stability.
    """
    def __init__(self):
        self.mean: Optional[List[float]] = None
        self.inv_var: Optional[List[float]] = None
        self.is_fitted = False

    def fit(self, X: List[List[float]]):
        n = len(X)
        d = len(X[0])
        self.mean = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
        
        # Diagonal variance with epsilon floor
        variances = []
        for j in range(d):
            var = sum((X[i][j] - self.mean[j])**2 for i in range(n)) / max(1, n - 1)
            variances.append(max(1e-4, var))
            
        self.inv_var = [1.0 / v for v in variances]
        self.is_fitted = True
        return self

    def score(self, X: List[List[float]]) -> List[float]:
        assert self.is_fitted and self.mean is not None and self.inv_var is not None
        scores = []
        d = len(self.mean)
        for row in X:
            dist_sq = sum(((row[j] - self.mean[j])**2) * self.inv_var[j] for j in range(d))
            scores.append(math.sqrt(dist_sq))
        return scores
