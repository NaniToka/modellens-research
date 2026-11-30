"""Unit tests for Split, APS, and Mondrian Conformal Prediction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.models.linear import LogisticRegression
from modellens.uncertainty.conformal import (
    SplitConformalClassifier,
    AdaptivePredictionSetsClassifier,
    MondrianConformalClassifier,
)
from modellens.reliability.conformal_abstention import ConformalAbstentionGate


class TestConformalPrediction(unittest.TestCase):

    def setUp(self):
        # Test on IID split (rho_test = 0.90) to validate exchangeability coverage
        ds = SyntheticShortcutDataset(
            n_samples=300, train_spurious_corr=0.90, test_spurious_corr=0.90, random_seed=42
        ).load()
        self.ds = ds
        self.model = LogisticRegression(n_iter=120).fit(ds.X_train, ds.y_train)

    def test_split_conformal_coverage(self):
        cp = SplitConformalClassifier(self.model, alpha=0.10).calibrate(self.ds.X_calib, self.ds.y_calib)
        res = cp.evaluate(self.ds.X_test, self.ds.y_test)
        self.assertGreaterEqual(res.empirical_coverage, 0.80)
        self.assertTrue(0.0 <= res.average_set_size <= 2.0)

    def test_aps_and_mondrian(self):
        aps = AdaptivePredictionSetsClassifier(self.model, alpha=0.10).calibrate(self.ds.X_calib, self.ds.y_calib)
        res_aps = aps.evaluate(self.ds.X_test, self.ds.y_test)
        self.assertGreaterEqual(res_aps.empirical_coverage, 0.80)

        mondrian = MondrianConformalClassifier(self.model, alpha=0.10).calibrate(self.ds.X_calib, self.ds.y_calib)
        res_mon = mondrian.evaluate(self.ds.X_test, self.ds.y_test)
        self.assertGreaterEqual(res_mon.empirical_coverage, 0.80)

    def test_conformal_abstention_gate(self):
        cp = SplitConformalClassifier(self.model, alpha=0.10).calibrate(self.ds.X_calib, self.ds.y_calib)
        gate = ConformalAbstentionGate(cp, min_stability=0.70)
        preds = self.model.predict(self.ds.X_test)
        stabilities = [0.95 if i % 2 == 0 else 0.30 for i in range(len(self.ds.X_test))]
        decision = gate.evaluate_gate(self.ds.X_test, self.ds.y_test, preds, stabilities)
        self.assertGreater(len(decision.abstained_indices), 0)
        self.assertEqual(len(decision.abstention_reasons), len(self.ds.X_test))


if __name__ == "__main__":
    unittest.main()
