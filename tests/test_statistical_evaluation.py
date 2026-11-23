"""Unit tests for statistical tests, bootstrap intervals and effect sizes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.evaluation.statistical_tests import paired_t_test, wilcoxon_signed_rank_test
from modellens.evaluation.bootstrap import bootstrap_confidence_interval
from modellens.evaluation.effect_sizes import cohens_d, cliffs_delta
from modellens.evaluation.corrections import bonferroni_correction, benjamini_hochberg_fdr

class TestStatisticalEvaluation(unittest.TestCase):

    def test_paired_tests(self):
        a = [1.0, 1.2, 1.1, 1.3, 1.4, 1.2]
        b = [0.5, 0.6, 0.4, 0.7, 0.5, 0.6]
        t_stat, p_t = paired_t_test(a, b)
        self.assertGreater(t_stat, 0.0)
        self.assertLess(p_t, 0.01)

        w_stat, p_w = wilcoxon_signed_rank_test(a, b)
        self.assertLess(p_w, 0.05)

    def test_bootstrap_ci(self):
        data = [10.0, 10.5, 9.8, 10.2, 10.1, 9.9, 10.3]
        mean, low, high = bootstrap_confidence_interval(data, n_bootstraps=100)
        self.assertTrue(low <= mean <= high)

    def test_effect_sizes(self):
        a = [5.0, 6.0, 7.0]
        b = [1.0, 2.0, 3.0]
        d = cohens_d(a, b)
        delta = cliffs_delta(a, b)
        self.assertGreater(d, 1.5)
        self.assertEqual(delta, 1.0) # Complete dominance

    def test_corrections(self):
        p_vals = [0.01, 0.04, 0.10]
        bonf = bonferroni_correction(p_vals)
        self.assertEqual(bonf[0], 0.03)

        adj_p, sig = benjamini_hochberg_fdr(p_vals, q=0.05)
        self.assertTrue(sig[0])

if __name__ == "__main__":
    unittest.main()
