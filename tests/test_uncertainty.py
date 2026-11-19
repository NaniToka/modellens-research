"""Unit tests for uncertainty quantification and entropy decomposition."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.uncertainty.entropy import predictive_entropy, normalized_entropy, variation_ratio
from modellens.uncertainty.ensemble_uncertainty import decompose_ensemble_uncertainty

class TestUncertainty(unittest.TestCase):

    def test_entropy_extremes(self):
        # Maximum uncertainty: uniform [0.5, 0.5] -> 1.0 bit
        self.assertAlmostEqual(predictive_entropy([0.5, 0.5]), 1.0, places=5)
        self.assertAlmostEqual(normalized_entropy([0.5, 0.5]), 1.0, places=5)

        # Minimum uncertainty: deterministic [1.0, 0.0] -> ~0.0 bit
        self.assertAlmostEqual(predictive_entropy([1.0, 0.0]), 0.0, places=4)
        self.assertAlmostEqual(variation_ratio([1.0, 0.0]), 0.0, places=4)

    def test_ensemble_decomposition(self):
        # 2 models, 1 sample
        # Model 1 predicts [0.9, 0.1], Model 2 predicts [0.1, 0.9]
        # Strong disagreement -> high epistemic uncertainty
        all_probs = [
            [[0.9, 0.1]],
            [[0.1, 0.9]]
        ]
        decomp = decompose_ensemble_uncertainty(all_probs)
        self.assertGreater(decomp["epistemic_uncertainty"][0], 0.3)
        self.assertAlmostEqual(decomp["total_uncertainty"][0], 1.0, places=4)

if __name__ == "__main__":
    unittest.main()
