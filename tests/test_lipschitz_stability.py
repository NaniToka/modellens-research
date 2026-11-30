"""Unit tests for local Lipschitz estimation and tie-aware rank stability."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.explainability.shap_explainer import LinearSHAPExplainer
from modellens.explainability.stability.lipschitz import LocalLipschitzEstimator


class TestLipschitzStability(unittest.TestCase):

    def test_local_lipschitz_linear_model(self):
        X = [[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0], [-2.0, 0.0]]
        y = [1, 1, 0, 0]
        model = LogisticRegression(n_iter=80).fit(X, y)
        exp = LinearSHAPExplainer(model, X)
        est = LocalLipschitzEstimator(exp, n_neighbors=6, radius=0.05)
        lip = est.estimate([1.5, 0.0])
        # For linear model, attribution change = |w| * |dx| -> Lipschitz <= ||w||_2
        self.assertGreaterEqual(lip, 0.0)
        self.assertLess(lip, 10.0)


if __name__ == "__main__":
    unittest.main()
