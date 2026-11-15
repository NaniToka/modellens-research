"""Unit tests for dataset loading, synthetic generation, and validation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.data.synthetic import SyntheticShortcutDataset
from modellens.data.tabular import CreditFraudDataset, CreditRiskDataset
from modellens.data.registry import get_dataset, list_datasets
from modellens.data.validation import validate_splits, DataValidationError

class TestDatasets(unittest.TestCase):

    def test_synthetic_shortcut_dataset(self):
        dataset = SyntheticShortcutDataset(n_samples=200, n_stable=4, n_spurious=2, n_nuisance=2, random_seed=42)
        splits = dataset.load()
        
        self.assertEqual(len(splits.feature_names), 8)
        self.assertEqual(len(splits.X_train) + len(splits.X_val) + len(splits.X_calib) + len(splits.X_test), 200)
        self.assertEqual(splits.metadata.n_classes, 2)
        
        # Test validation report
        report = validate_splits(splits)
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["n_features"], 8)

    def test_tabular_datasets(self):
        fraud = CreditFraudDataset(n_samples=100, random_seed=42).load()
        self.assertEqual(fraud.metadata.name, "credit_fraud")
        self.assertEqual(len(fraud.feature_names), 30)

        risk = CreditRiskDataset(n_samples=100, random_seed=42).load()
        self.assertEqual(risk.metadata.name, "credit_risk")
        self.assertEqual(len(risk.feature_names), 7)

    def test_registry(self):
        all_ds = list_datasets()
        self.assertIn("synthetic_shortcut", all_ds)
        self.assertIn("credit_fraud", all_ds)
        self.assertIn("credit_risk", all_ds)
        
        ds = get_dataset("synthetic_shortcut", n_samples=50)
        self.assertIsInstance(ds, SyntheticShortcutDataset)

if __name__ == "__main__":
    unittest.main()
