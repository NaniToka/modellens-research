"""Unit tests for PSI, KS drift, Wasserstein distance, OOD detectors, and adversarial attacks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.robustness.drift_monitor import DriftMonitor, population_stability_index, ks_two_sample_statistic, wasserstein_1d
from modellens.robustness.ood_detectors import FullCovarianceMahalanobisOOD, EnergyOODDetector, KNNOODDetector, evaluate_ood_performance
from modellens.robustness.adversarial import TabularAdversarialAuditor


class TestDriftAndOOD(unittest.TestCase):

    def test_drift_metrics(self):
        ref = [0.0, 0.2, -0.2, 0.1, -0.1, 0.3, -0.3, 0.05]
        same = [0.01, 0.19, -0.21, 0.09, -0.11, 0.31, -0.29, 0.04]
        shifted = [5.0, 5.2, 4.8, 5.1, 4.9, 5.3, 4.7, 5.05]

        self.assertLess(population_stability_index(ref, same), 0.15)
        self.assertGreater(population_stability_index(ref, shifted), 0.50)
        self.assertEqual(ks_two_sample_statistic(ref, shifted), 1.0)
        self.assertGreater(wasserstein_1d(ref, shifted), 4.0)

        mon = DriftMonitor(["f1", "f2"])
        res = mon.evaluate([[v, v] for v in ref], [[v, v] for v in shifted])
        self.assertEqual(res["overall_status"], "CRITICAL")

    def test_ood_detectors(self):
        X_in = [[0.0, 0.0], [0.2, -0.1], [-0.2, 0.1], [0.1, 0.2], [-0.1, -0.2]]
        X_out = [[8.0, 8.0], [-7.5, 9.0], [9.0, -6.0]]

        maha = FullCovarianceMahalanobisOOD().fit(X_in)
        s_in = maha.score(X_in)
        s_out = maha.score(X_out)
        self.assertGreater(min(s_out), max(s_in))
        perf = evaluate_ood_performance(s_in, s_out)
        self.assertEqual(perf["ood_auroc"], 1.0)

        knn = KNNOODDetector(k=2).fit(X_in)
        self.assertGreater(min(knn.score(X_out)), max(knn.score(X_in)))

        clf = LogisticRegression(n_iter=60).fit([[1.0, 1.0], [-1.0, -1.0]], [1, 0])
        eng = EnergyOODDetector(clf)
        self.assertEqual(len(eng.score(X_in)), len(X_in))

    def test_adversarial_audit(self):
        X = [[1.0, 0.0], [1.2, 0.1], [-1.0, 0.0], [-1.2, -0.1]]
        y = [1, 1, 0, 0]
        clf = LogisticRegression(n_iter=80).fit(X, y)
        auditor = TabularAdversarialAuditor(clf, epsilon=0.5)
        rep = auditor.audit(X, y)
        self.assertEqual(rep.clean_accuracy, 1.0)
        self.assertGreaterEqual(rep.attack_success_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
