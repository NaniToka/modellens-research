"""Unit tests for explanation quality, fidelity, and sparsity."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.explainability.quality.fidelity import local_fidelity_score
from modellens.explainability.quality.sparsity import explanation_sparsity, gini_index

class TestExplanationQuality(unittest.TestCase):

    def test_fidelity_linear_model(self):
        X = [[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0], [-2.0, 0.0]]
        y = [1, 1, 0, 0]
        model = LogisticRegression(n_iter=50).fit(X, y)
        
        # Perfect attribution aligned with model weights
        attributions = [model.weights[0], model.weights[1]]
        fidelity = local_fidelity_score(model, [1.5, 0.0], attributions, n_samples=15)
        # Should be positively correlated with model output delta
        self.assertGreater(fidelity, 0.0)

    def test_sparsity_and_gini(self):
        # 1 strong feature, 3 near-zero features
        dense = [1.0, 1.0, 1.0, 1.0]
        sparse = [10.0, 0.01, 0.01, 0.0]
        
        self.assertGreater(explanation_sparsity(sparse), explanation_sparsity(dense))
        self.assertGreater(gini_index(sparse), gini_index(dense))

if __name__ == "__main__":
    unittest.main()
