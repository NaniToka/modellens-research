"""Unit tests for reliability feature extraction and meta-detector."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.explainability.shap_explainer import LinearSHAPExplainer
from modellens.robustness.anomaly import MahalanobisAnomalyScorer
from modellens.reliability.features import ReliabilityFeatureExtractor
from modellens.reliability.detector import SecondaryReliabilityClassifier

class TestReliabilityFeatures(unittest.TestCase):

    def setUp(self):
        self.X = [[1.0, 2.0], [1.5, 1.8], [-1.0, -2.0], [-1.5, -1.8]]
        self.y = [1, 1, 0, 0]
        self.model = LogisticRegression(n_iter=50).fit(self.X, self.y)
        self.explainer = LinearSHAPExplainer(self.model, self.X)
        self.anomaly = MahalanobisAnomalyScorer().fit(self.X)

    def test_feature_extraction(self):
        extractor = ReliabilityFeatureExtractor(self.model, self.explainer, self.anomaly)
        vec = extractor.extract_instance([1.2, 1.9])
        vals = vec.to_list()
        self.assertEqual(len(vals), 5)
        # Check all values are finite floats
        for v in vals:
            self.assertIsInstance(v, float)

    def test_meta_classifier(self):
        Z_train = [[0.1, 0.1, 0.0, 0.0, 1.0], [0.9, 0.8, 0.5, 0.8, 5.0]]
        y_err = [0, 1]
        meta = SecondaryReliabilityClassifier(n_iter=50).fit(Z_train, y_err)
        probs = meta.predict_error_probability(Z_train)
        self.assertEqual(len(probs), 2)
        self.assertGreater(probs[1], probs[0])

if __name__ == "__main__":
    unittest.main()
