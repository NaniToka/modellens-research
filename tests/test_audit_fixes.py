"""Regression tests validating end-to-end audit fixes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.config import load_config, load_raw_config
from modellens.models import list_models, create_model
from modellens.data import list_datasets, get_dataset
from modellens.models.neural.mlp import MLPClassifier
from modellens.models.neural.trainer import NeuralTrainer
from modellens.preprocessing.encoders import OneHotEncoder, OrdinalEncoder, TargetEncoder
from modellens.evaluation.corrections import benjamini_hochberg_fdr
from modellens.evaluation.error_detection_metrics import evaluate_error_detector
from modellens.explainability.stability.rank_correlation import spearman_rank_correlation


class TestAuditFixes(unittest.TestCase):

    def test_auto_registration_on_import(self):
        self.assertIn("random_forest", list_models())
        self.assertIn("mlp", list_models())
        self.assertIn("synthetic_shortcut", list_datasets())
        self.assertIn("student_performance", list_datasets())
        self.assertIn("medical_triage", list_datasets())
        clf = create_model("logistic_regression")
        self.assertIsNotNone(clf)
        ds = get_dataset("student_performance", n_samples=100)
        self.assertEqual(len(ds.load().feature_names), 7)

    def test_yaml_config_loading(self):
        raw = load_raw_config("configs/experiments/master_benchmark.yaml")
        self.assertEqual(raw.get("name"), "master_benchmark_suite")
        self.assertIsInstance(raw.get("models"), list)
        cfg = load_config("configs/datasets/synthetic.yaml")
        self.assertEqual(cfg.random_seed, 42)

    def test_neural_trainer_and_mlp_upgrades(self):
        X = [[1.0, 1.0], [1.2, 0.8], [-1.0, -1.0], [-1.2, -0.8]]
        y = [1, 1, 0, 0]
        mlp = MLPClassifier(hidden_dim=8, n_epochs=20, activation="gelu", optimizer="adam")
        trainer = NeuralTrainer(mlp, patience=5)
        res = trainer.train(X, y, X, y, epochs=12)
        self.assertIn("val_loss", res)
        self.assertEqual(len(mlp.predict_logits(X)), 4)

    def test_encoders_with_unseen_categories(self):
        X_tr = [["red", "A"], ["blue", "B"]]
        X_te = [["red", "Z"], ["green", "A"]]
        ohe = OneHotEncoder().fit(X_tr)
        encoded = ohe.transform(X_te)
        self.assertEqual(len(encoded), 2)
        self.assertEqual(len(encoded[0]), 4)

        ord_enc = OrdinalEncoder().fit(X_tr)
        self.assertEqual(ord_enc.transform([["green", "A"]])[0][0], -1.0)

        tgt_enc = TargetEncoder(smoothing=1.0).fit(X_tr, [1, 0])
        self.assertAlmostEqual(tgt_enc.transform([["green", "Z"]])[0][0], 0.5)

    def test_fdr_monotonicity_and_tie_aware_auroc(self):
        adj, _ = benjamini_hochberg_fdr([0.001, 0.04, 0.03, 0.20], q=0.05)
        # Rank 2 (0.03) and Rank 3 (0.04) -> adjusted values must preserve order monotonicity
        self.assertLessEqual(adj[2], adj[1])

        # Constant risk score must produce exact 0.500 AUROC
        m = evaluate_error_detector([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(m.auroc, 0.5, places=6)

        # Constant attribution vectors must yield 1.0 Spearman correlation
        self.assertAlmostEqual(spearman_rank_correlation([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), 1.0)


if __name__ == "__main__":
    unittest.main()
