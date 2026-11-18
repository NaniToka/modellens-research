"""Unit tests for explanation stability metrics and evaluator."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.explainability.stability.rank_correlation import spearman_rank_correlation, kendall_tau_correlation
from modellens.explainability.stability.distance import cosine_similarity, normalized_attribution_distance
from modellens.explainability.stability.top_k import top_k_overlap, top_k_jaccard

class TestExplanationStability(unittest.TestCase):

    def test_spearman_rank(self):
        a = [1.0, 2.0, 3.0, 4.0]
        b = [1.0, 2.0, 3.0, 4.0]
        # Identical vectors -> 1.0
        self.assertAlmostEqual(spearman_rank_correlation(a, b), 1.0)

        # Reversed vectors -> -1.0
        c = [4.0, 3.0, 2.0, 1.0]
        self.assertAlmostEqual(spearman_rank_correlation(a, c), -1.0)

    def test_kendall_tau(self):
        a = [1.0, 2.0, 3.0]
        b = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(kendall_tau_correlation(a, b), 1.0)

    def test_cosine_and_distance(self):
        a = [1.0, 0.0]
        b = [1.0, 0.0]
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0)
        self.assertAlmostEqual(normalized_attribution_distance(a, b), 0.0)

        orthogonal = [0.0, 1.0]
        self.assertAlmostEqual(cosine_similarity(a, orthogonal), 0.0)

    def test_top_k(self):
        a = [10.0, 5.0, 1.0, 0.1]
        b = [9.0, 4.0, 0.05, 0.8]
        # Top 2 features in both are indices 0 and 1
        self.assertEqual(top_k_overlap(a, b, k=2), 1.0)
        self.assertEqual(top_k_jaccard(a, b, k=2), 1.0)

if __name__ == "__main__":
    unittest.main()
