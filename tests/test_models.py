"""Unit tests for ML models, neural networks, and ensembles."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression, LinearSVC
from modellens.models.trees import DecisionTreeClassifier, RandomForestClassifier
from modellens.models.boosting import GradientBoostingClassifier
from modellens.models.neural.mlp import MLPClassifier
from modellens.models.neural.ensembles import DeepEnsembleClassifier
from modellens.models.neural.mc_dropout import MCDropoutClassifier
from modellens.models.registry import list_models, get_model

class TestModels(unittest.TestCase):

    def setUp(self):
        # Linearly separable synthetic toy dataset
        self.X = [[1.0, 2.0], [1.5, 1.8], [-1.0, -2.0], [-1.5, -1.8]]
        self.y = [1, 1, 0, 0]
        self.X_test = [[1.2, 1.9], [-1.1, -1.9]]

    def test_logistic_regression(self):
        model = LogisticRegression(n_iter=100)
        model.fit(self.X, self.y)
        probs = model.predict_proba(self.X_test)
        self.assertEqual(len(probs), 2)
        self.assertGreater(probs[0][1], probs[0][0])
        self.assertGreater(probs[1][0], probs[1][1])

    def test_linear_svc(self):
        model = LinearSVC(n_iter=80)
        model.fit(self.X, self.y)
        preds = model.predict(self.X_test)
        self.assertEqual(preds, [1, 0])

    def test_decision_tree_and_forest(self):
        dt = DecisionTreeClassifier(max_depth=3)
        dt.fit(self.X, self.y)
        self.assertEqual(dt.predict(self.X_test), [1, 0])

        rf = RandomForestClassifier(n_estimators=5, max_depth=3)
        rf.fit(self.X, self.y)
        self.assertEqual(rf.predict(self.X_test), [1, 0])

    def test_gradient_boosting(self):
        gb = GradientBoostingClassifier(n_estimators=10, max_depth=2)
        gb.fit(self.X, self.y)
        self.assertEqual(gb.predict(self.X_test), [1, 0])

    def test_mlp_and_deep_ensemble(self):
        mlp = MLPClassifier(hidden_dim=16, n_epochs=50)
        mlp.fit(self.X, self.y)
        self.assertEqual(mlp.predict(self.X_test), [1, 0])

        ens = DeepEnsembleClassifier(n_models=3, hidden_dim=16, n_epochs=40)
        ens.fit(self.X, self.y)
        probs, var = ens.predict_with_variance(self.X_test)
        self.assertEqual(len(probs), 2)
        self.assertEqual(len(var), 2)

    def test_mc_dropout(self):
        mc = MCDropoutClassifier(n_passes=5, hidden_dim=16, n_epochs=40)
        mc.fit(self.X, self.y)
        probs, var = mc.predict_with_uncertainty(self.X_test)
        self.assertEqual(len(probs), 2)
        self.assertEqual(len(var), 2)

    def test_model_registry(self):
        models = list_models()
        self.assertIn("logistic_regression", models)
        self.assertIn("random_forest", models)
        self.assertIn("mlp", models)
        self.assertIn("deep_ensemble", models)

if __name__ == "__main__":
    unittest.main()
