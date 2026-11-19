"""Isotonic Regression Calibrator implementing Pool Adjacent Violators Algorithm (PAVA)."""
from typing import List, Tuple

class IsotonicCalibrator:
    """
    Fits a non-parametric, monotonic step-function mapping raw probabilities
    to calibrated empirical frequencies using the PAVA algorithm.
    """
    def __init__(self):
        self.thresholds: List[float] = []
        self.values: List[float] = []
        self.is_fitted = False

    def fit(self, scores: List[float], y: List[int]):
        n = len(scores)
        # Sort by score
        paired = sorted(zip(scores, y), key=lambda x: x[0])
        s_sorted = [p[0] for p in paired]
        y_sorted = [float(p[1]) for p in paired]

        # PAVA block representation: (sum_y, weight, s_max)
        blocks = [[y_sorted[i], 1.0, s_sorted[i]] for i in range(n)]
        
        i = 0
        while i < len(blocks) - 1:
            mean_curr = blocks[i][0] / blocks[i][1]
            mean_next = blocks[i + 1][0] / blocks[i + 1][1]
            if mean_curr > mean_next:
                # Pool adjacent violators
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks[i][2] = blocks[i + 1][2] # Max score in pooled block
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1 # Re-check previous block
            else:
                i += 1

        self.thresholds = [b[2] for b in blocks]
        self.values = [max(0.0, min(1.0, b[0] / b[1])) for b in blocks]
        self.is_fitted = True
        return self

    def predict_proba(self, scores: List[float]) -> List[float]:
        assert self.is_fitted
        out = []
        for s in scores:
            if s <= self.thresholds[0]:
                out.append(self.values[0])
            elif s >= self.thresholds[-1]:
                out.append(self.values[-1])
            else:
                # Binary search / linear lookup
                val = self.values[-1]
                for t, v in zip(self.thresholds, self.values):
                    if s <= t:
                        val = v
                        break
                out.append(val)
        return out
