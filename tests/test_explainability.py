"""Unit tests for SHAP, LIME, and Permutation explainers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.explainability.shap_explainer import LinearSHAPExplainer, KernelSHAPExplainer
from modellens.explainability.lime_explainer import LIMEExplainer
from modellens.explainability.permutation import PermutationImportance
from modellens.explainability.global_importance import aggregate_global_importance

class TestExplainability(unittest.TestCase):

    def setUp(self):
        self.X_train = [[1.0, 0.1], [2.0, 0.2], [-1.0, -0.1], [-2.0, -0.2]]
        self.y_train = [1, 1, 0, 0]
        self.model = LogisticRegression(n_iter=100)
        self.model.fit(self.X_train, self.y_train)

    def test_linear_shap(self):
        explainer = LinearSHAPExplainer(self.model, self.X_train)
        res = explainer.explain_instance([1.5, 0.15])
        self.assertEqual(len(res.attributions), 2)
        # Feature 0 should have dominant attribution
        self.assertGreater(abs(res.attributions[0]), abs(res.attributions[1]))

    def test_kernel_shap(self):
        explainer = KernelSHAPExplainer(self.model, self.X_train, n_samples=30)
        res = explainer.explain_instance([1.5, 0.15])
        self.assertEqual(len(res.attributions), 2)

    def test_lime_explainer(self):
        explainer = LIMEExplainer(self.model, self.X_train, n_perturbations=40)
        res = explainer.explain_instance([1.5, 0.15])
        self.assertEqual(len(res.attributions), 2)

    def test_permutation_importance(self):
        perm = PermutationImportance(self.model, n_repeats=3)
        scores = perm.compute(self.X_train, self.y_train)
        self.assertEqual(len(scores), 2)

    def test_global_aggregation(self):
        explainer = LinearSHAPExplainer(self.model, self.X_train)
        results = explainer.explain_dataset(self.X_train)
        global_rank = aggregate_global_importance(results)
        self.assertEqual(len(global_rank), 2)

if __name__ == "__main__":
    unittest.main()
