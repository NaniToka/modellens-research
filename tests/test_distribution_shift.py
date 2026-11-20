"""Unit tests for distribution shift simulators and anomaly scoring."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.robustness.distribution_shift import CovariateShiftSimulator, LabelShiftSimulator
from modellens.robustness.anomaly import MahalanobisAnomalyScorer

class TestDistributionShift(unittest.TestCase):

    def test_covariate_shift(self):
        X = [[1.0, 2.0], [1.1, 2.1]]
        shifted = CovariateShiftSimulator(shift_magnitude=2.0).transform(X)
        self.assertEqual(len(shifted), 2)
        # Verify feature values have moved
        self.assertNotEqual(X[0][0], shifted[0][0])

    def test_label_shift(self):
        X = [[float(i)] for i in range(100)]
        y = [0] * 50 + [1] * 50
        X_res, y_res = LabelShiftSimulator(target_pos_ratio=0.8).resample(X, y)
        self.assertEqual(len(y_res), 100)
        self.assertEqual(sum(y_res), 80)

    def test_mahalanobis_anomaly(self):
        # Training distribution centered at (0, 0) with unit variance
        X_train = [[0.0, 0.0], [0.5, 0.5], [-0.5, -0.5]]
        scorer = MahalanobisAnomalyScorer().fit(X_train)
        
        inlier = [[0.1, 0.1]]
        outlier = [[10.0, 10.0]]
        
        s_in = scorer.score(inlier)[0]
        s_out = scorer.score(outlier)[0]
        self.assertGreater(s_out, s_in)

if __name__ == "__main__":
    unittest.main()
