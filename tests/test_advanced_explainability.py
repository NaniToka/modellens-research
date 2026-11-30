"""Unit tests for TreeSHAP, Counterfactual Recourse, and Multi-Explainer Consensus."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.models.trees import DecisionTreeClassifier, RandomForestClassifier
from modellens.explainability.tree_shap import TreeSHAPExplainer
from modellens.explainability.shap_explainer import LinearSHAPExplainer, KernelSHAPExplainer
from modellens.explainability.lime_explainer import LIMEExplainer
from modellens.explainability.counterfactuals import CounterfactualGenerator
from modellens.explainability.consensus import MultiExplainerConsensus


class TestAdvancedExplainability(unittest.TestCase):

    def setUp(self):
        self.X = [[1.5, 0.2], [2.0, -0.1], [-1.5, 0.1], [-2.0, -0.2]]
        self.y = [1, 1, 0, 0]

    def test_tree_shap_decision_tree_and_forest(self):
        dt = DecisionTreeClassifier(max_depth=3).fit(self.X, self.y)
        exp_dt = TreeSHAPExplainer(dt, self.X)
        res = exp_dt.explain_instance([1.8, 0.0])
        self.assertEqual(len(res.attributions), 2)
        self.assertGreater(abs(res.attributions[0]), abs(res.attributions[1]))

        rf = RandomForestClassifier(n_estimators=5, max_depth=3).fit(self.X, self.y)
        exp_rf = TreeSHAPExplainer(rf, self.X)
        res_rf = exp_rf.explain_instance([-1.8, 0.0])
        self.assertEqual(len(res_rf.attributions), 2)

    def test_counterfactual_recourse(self):
        clf = LogisticRegression(n_iter=120).fit(self.X, self.y)
        cf_gen = CounterfactualGenerator(clf, max_iter=80, step_size=0.25, immutable_indices=[1])
        res = cf_gen.generate([-1.5, 0.1], target_class=1)
        self.assertTrue(res.validity)
        # Immutable index 1 must stay unchanged
        self.assertAlmostEqual(res.counterfactual_input[1], 0.1)
        self.assertGreater(res.counterfactual_prob, 0.5)

    def test_multi_explainer_consensus(self):
        clf = LogisticRegression(n_iter=120).fit(self.X, self.y)
        consensus = MultiExplainerConsensus({
            "linear_shap": LinearSHAPExplainer(clf, self.X),
            "kernel_shap": KernelSHAPExplainer(clf, self.X, n_samples=25),
            "lime": LIMEExplainer(clf, self.X, n_perturbations=30),
        }, top_k=1)
        report = consensus.evaluate_instance([1.8, 0.1])
        self.assertEqual(len(report.explainer_names), 3)
        self.assertEqual(len(report.spearman_matrix), 3)
        self.assertTrue(-1.0 <= report.mean_consensus_spearman <= 1.0)


if __name__ == "__main__":
    unittest.main()
