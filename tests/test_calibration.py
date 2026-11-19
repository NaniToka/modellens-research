"""Unit tests for calibration metrics and calibrators."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.calibration.metrics import expected_calibration_error, maximum_calibration_error, brier_score, negative_log_likelihood
from modellens.calibration.platt import PlattScaler
from modellens.calibration.isotonic import IsotonicCalibrator

class TestCalibration(unittest.TestCase):

    def test_ece_perfect_and_worst(self):
        # Perfect calibration: confidence 0.8 on 80% 1s, confidence 0.2 on 20% 1s
        y_true = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8
        y_probs = [0.8] * 10 + [0.2] * 10
        ece = expected_calibration_error(y_true, y_probs, n_bins=5)
        self.assertAlmostEqual(ece, 0.0, places=5)

        # Miscalibrated: 1.0 confidence on all zeros
        y_true_bad = [0] * 10
        y_probs_bad = [1.0] * 10
        ece_bad = expected_calibration_error(y_true_bad, y_probs_bad, n_bins=5)
        self.assertAlmostEqual(ece_bad, 1.0, places=5)

    def test_brier_and_nll(self):
        y_true = [1, 0]
        y_probs = [1.0, 0.0]
        self.assertAlmostEqual(brier_score(y_true, y_probs), 0.0)
        self.assertAlmostEqual(negative_log_likelihood(y_true, y_probs), 0.0, places=5)

    def test_platt_scaler(self):
        scores = [-2.0, -1.0, 1.0, 2.0]
        y = [0, 0, 1, 1]
        platt = PlattScaler(n_iter=80).fit(scores, y)
        probs = platt.predict_proba(scores)
        self.assertGreater(probs[3], probs[0])

    def test_isotonic_monotonicity(self):
        scores = [0.1, 0.3, 0.4, 0.7, 0.9]
        y = [0, 1, 0, 1, 1]
        iso = IsotonicCalibrator().fit(scores, y)
        probs = iso.predict_proba(scores)
        # Verify non-decreasing
        for i in range(len(probs) - 1):
            self.assertGreaterEqual(probs[i + 1], probs[i])

if __name__ == "__main__":
    unittest.main()
