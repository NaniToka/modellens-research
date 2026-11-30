"""Unit tests for subgroup calibration, demographic parity, and classification metrics."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.evaluation.fairness import FairnessAuditor
from modellens.evaluation.metrics import compute_classification_metrics


class TestFairnessAndMetrics(unittest.TestCase):

    def test_fairness_auditor(self):
        y_true = [1, 0, 1, 0, 1, 0, 1, 0]
        # Group A gets all positives predicted accurately; Group B gets denied systematically
        y_pred = [1, 0, 1, 0, 0, 0, 0, 0]
        y_probs = [0.9, 0.1, 0.85, 0.15, 0.3, 0.1, 0.25, 0.1]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]

        report = FairnessAuditor().audit(y_true, y_pred, y_probs, groups)
        self.assertGreater(report.demographic_parity_diff, 0.4)
        self.assertEqual(report.equal_opportunity_diff, 1.0)
        self.assertLess(report.disparate_impact_ratio, 0.8)  # Violates 4/5ths rule

    def test_classification_metrics(self):
        y_true = [1, 1, 0, 0]
        y_pred = [1, 1, 0, 0]
        y_probs = [0.95, 0.85, 0.10, 0.05]
        m = compute_classification_metrics(y_true, y_pred, y_probs)
        self.assertEqual(m.accuracy, 1.0)
        self.assertEqual(m.mcc, 1.0)
        self.assertEqual(m.roc_auc, 1.0)


if __name__ == "__main__":
    unittest.main()
