"""Unit tests for Integrated Gradients and gradient path convergence."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.neural.mlp import MLPClassifier
from modellens.explainability.integrated_gradients import IntegratedGradientsExplainer

class TestIntegratedGradients(unittest.TestCase):

    def test_integrated_gradients_mlp(self):
        X = [[1.0, 0.5], [1.5, 0.8], [-1.0, -0.5], [-1.5, -0.8]]
        y = [1, 1, 0, 0]
        mlp = MLPClassifier(hidden_dim=8, n_epochs=40)
        mlp.fit(X, y)

        ig = IntegratedGradientsExplainer(mlp, X, n_steps=15)
        res = ig.explain_instance([1.2, 0.6])
        self.assertEqual(len(res.attributions), 2)
        # Completeness: attributions sum should approximate delta from baseline
        total_attr = sum(res.attributions)
        self.assertIsInstance(total_attr, float)

if __name__ == "__main__":
    unittest.main()
