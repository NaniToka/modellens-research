"""Unit tests for noise perturbations and masking corruptions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.robustness.noise import GaussianNoisePerturbation, UniformNoisePerturbation
from modellens.robustness.masking import FeatureMaskingCorruption

class TestRobustnessNoise(unittest.TestCase):

    def test_gaussian_noise(self):
        X = [[0.0, 0.0] for _ in range(100)]
        pert = GaussianNoisePerturbation(sigma=0.5, random_seed=42).perturb(X)
        self.assertEqual(len(pert), 100)
        # Check standard deviation is roughly 0.5
        vals = [r[0] for r in pert]
        var = sum(v**2 for v in vals) / 100.0
        self.assertAlmostEqual(var, 0.25, delta=0.1)

    def test_uniform_noise(self):
        X = [[1.0, 1.0]]
        pert = UniformNoisePerturbation(eps=0.2).perturb(X)
        self.assertTrue(0.8 <= pert[0][0] <= 1.2)

    def test_feature_masking(self):
        X = [[5.0] * 10 for _ in range(50)]
        corrupt = FeatureMaskingCorruption(mask_rate=0.5, replacement_val=0.0).corrupt(X)
        flat = [v for row in corrupt for v in row]
        zero_ratio = sum(1 for v in flat if v == 0.0) / len(flat)
        self.assertAlmostEqual(zero_ratio, 0.5, delta=0.1)

if __name__ == "__main__":
    unittest.main()
