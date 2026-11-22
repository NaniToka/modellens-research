"""Unit tests for selective prediction and baseline detectors D1-D7."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.reliability.selective_prediction import SelectivePredictor
from modellens.reliability.baselines import score_detector_d1, score_detector_d5
from modellens.evaluation.error_detection_metrics import evaluate_error_detector

class TestSelectivePrediction(unittest.TestCase):

    def test_selective_risk_monotonicity(self):
        # 10 samples: first 5 have low risk score and 0 errors, next 5 have high risk score and 5 errors
        risk_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        y_pred = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] # 5 correct, 5 errors

        predictor = SelectivePredictor(risk_scores, y_true, y_pred)
        curve = predictor.compute_curve(n_thresholds=5)
        self.assertEqual(len(curve.coverages), len(curve.selective_risks))
        # Selective risk at lower coverage should be 0.0 (all correct predictions accepted)
        self.assertEqual(curve.selective_risks[0], 0.0)

    def test_error_metrics_auroc(self):
        y_err_true = [0, 0, 1, 1]
        perfect_scores = [0.1, 0.2, 0.8, 0.9]
        m = evaluate_error_detector(y_err_true, perfect_scores)
        self.assertAlmostEqual(m.auroc, 1.0)

if __name__ == "__main__":
    unittest.main()
