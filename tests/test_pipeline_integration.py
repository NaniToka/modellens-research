"""End-to-end integration test validating full experiment workflow."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.preprocessing.pipeline import PreprocessingPipeline
from modellens.models.linear import LogisticRegression
from modellens.explainability.shap_explainer import LinearSHAPExplainer
from modellens.calibration.metrics import expected_calibration_error
from modellens.robustness.evaluator import RobustnessEvaluator

class TestPipelineIntegration(unittest.TestCase):

    def test_full_workflow(self):
        # 1. Dataset
        ds = SyntheticShortcutDataset(n_samples=100, random_seed=42).load()
        self.assertEqual(len(ds.X_train) + len(ds.X_val) + len(ds.X_calib) + len(ds.X_test), 100)

        # 2. Preprocessing
        pipeline = PreprocessingPipeline().fit(ds.X_train)
        X_tr = pipeline.transform(ds.X_train)
        X_te = pipeline.transform(ds.X_test)

        # 3. Model
        model = LogisticRegression(n_iter=50).fit(X_tr, ds.y_train)
        preds = model.predict(X_te)
        self.assertEqual(len(preds), len(ds.y_test))

        # 4. Calibration
        probs = [p[1] for p in model.predict_proba(X_te)]
        ece = expected_calibration_error(ds.y_test, probs)
        self.assertIsInstance(ece, float)

        # 5. Explainability
        explainer = LinearSHAPExplainer(model, X_tr)
        res = explainer.explain_instance(X_te[0])
        self.assertEqual(len(res.attributions), len(ds.feature_names))

        # 6. Robustness
        evaluator = RobustnessEvaluator(model, noise_levels=[0.0, 0.1])
        profile = evaluator.evaluate(X_te, ds.y_test)
        self.assertEqual(len(profile.accuracies), 2)

if __name__ == "__main__":
    unittest.main()
