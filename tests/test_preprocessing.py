"""Unit tests for preprocessing transformers, encoders, and splitters."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.preprocessing.splits import stratified_split
from modellens.preprocessing.transformers import StandardScaler, MinMaxScaler, SimpleImputer
from modellens.preprocessing.pipeline import PreprocessingPipeline

class TestPreprocessing(unittest.TestCase):

    def test_standard_scaler(self):
        X = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
        scaler = StandardScaler()
        transformed = scaler.fit_transform(X)
        
        # Check means are approximately 0.0
        m1 = sum(r[0] for r in transformed) / 3.0
        m2 = sum(r[1] for r in transformed) / 3.0
        self.assertAlmostEqual(m1, 0.0, places=5)
        self.assertAlmostEqual(m2, 0.0, places=5)

    def test_min_max_scaler(self):
        X = [[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]]
        scaler = MinMaxScaler()
        transformed = scaler.fit_transform(X)
        self.assertAlmostEqual(transformed[0][0], 0.0)
        self.assertAlmostEqual(transformed[2][0], 1.0)

    def test_stratified_split(self):
        X = [[float(i)] for i in range(100)]
        y = [0] * 80 + [1] * 20
        X_tr, y_tr, X_va, y_va, X_ca, y_ca, X_te, y_te = stratified_split(
            X, y, train_ratio=0.5, val_ratio=0.15, calib_ratio=0.15, test_ratio=0.20, random_seed=42
        )
        self.assertEqual(len(X_tr), 50)
        self.assertEqual(len(X_va), 15)
        self.assertEqual(len(X_ca), 15)
        self.assertEqual(len(X_te), 20)
        # Check ratio of 1s in train is close to 0.20 (10 / 50 = 0.20)
        self.assertEqual(sum(y_tr), 10)

    def test_pipeline(self):
        pipe = PreprocessingPipeline()
        X_train = [[1.0, 2.0], [3.0, 4.0]]
        X_test = [[2.0, 3.0]]
        pipe.fit(X_train)
        trans = pipe.transform(X_test)
        self.assertEqual(len(trans), 1)
        self.assertEqual(len(trans[0]), 2)

if __name__ == "__main__":
    unittest.main()
