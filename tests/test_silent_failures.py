"""Unit tests for silent failure detection and reliance tracking."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.reliability.silent_failures import identify_silent_failures
from modellens.reliability.feature_reliance import track_feature_reliance
from modellens.reliability.counterexamples import analyze_stable_wrong_predictions

class TestSilentFailures(unittest.TestCase):

    def test_silent_failures(self):
        y_true = [1, 0, 1]
        y_pred = [0, 0, 1] # Index 0 is error
        y_probs = [0.95, 0.1, 0.9] # Index 0 is high confidence error
        rep = identify_silent_failures(y_true, y_pred, y_probs, confidence_threshold=0.85)
        self.assertEqual(rep.silent_errors, 1)
        self.assertIn(0, rep.silent_indices)

    def test_reliance_tracking(self):
        # 3 features: stable=0, spurious=1, nuisance=2
        attrs = [[1.0, 3.0, 0.0]]
        reliance = track_feature_reliance(attrs, spurious_indices=[1], stable_indices=[0])
        self.assertAlmostEqual(reliance["spurious_reliance_ratio"], 0.75)
        self.assertAlmostEqual(reliance["stable_reliance_ratio"], 0.25)

    def test_counterexamples(self):
        y_true = [1, 1]
        y_pred = [0, 1] # Index 0 wrong
        stabilities = [0.95, 0.95] # Both stable
        res = analyze_stable_wrong_predictions(y_true, y_pred, stabilities, stability_threshold=0.90)
        self.assertEqual(res["n_counterexamples"], 1)
        self.assertIn(0, res["indices"])

if __name__ == "__main__":
    unittest.main()
