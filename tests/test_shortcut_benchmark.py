"""Unit tests for shortcut benchmark dataset generator and reversal logic."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.data.shortcut_benchmark import generate_shortcut_benchmark
from modellens.robustness.shortcut_reversal import ShortcutReversalEngine

class TestShortcutBenchmark(unittest.TestCase):

    def test_generator(self):
        ds = generate_shortcut_benchmark(n_samples=200, n_stable=3, n_spurious=2, n_nuisance=2, random_seed=42)
        self.assertEqual(len(ds.feature_names), 7)
        self.assertEqual(len(ds.X_train) + len(ds.X_val) + len(ds.X_calib) + len(ds.X_test), 200)

    def test_reversal_engine(self):
        engine = ShortcutReversalEngine(spurious_indices=[1])
        X = [[1.0, 2.0, 3.0]]
        rev = engine.reverse(X)
        self.assertEqual(rev[0][1], -2.0)
        self.assertEqual(rev[0][0], 1.0)

if __name__ == "__main__":
    unittest.main()
