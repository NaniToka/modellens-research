"""Unit tests for model checkpoint serialization and SHA-256 checksum verification."""
import sys
import json
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.models.neural.mlp import MLPClassifier
from modellens.models.serialization import save_model_bundle, load_model_bundle


class TestSerialization(unittest.TestCase):

    def test_roundtrip_and_tamper_detection(self):
        X = [[1.0, 2.0], [-1.0, -2.0]]
        y = [1, 0]
        mlp = MLPClassifier(hidden_dim=6, n_epochs=25).fit(X, y)
        orig_probs = mlp.predict_proba(X)

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "mlp.json"
            digest = save_model_bundle(mlp, str(bundle_path), metadata={"experiment": "unit_test"})
            self.assertEqual(len(digest), 64)

            loaded, meta = load_model_bundle(str(bundle_path))
            self.assertEqual(meta["experiment"], "unit_test")
            self.assertAlmostEqual(loaded.predict_proba(X)[0][1], orig_probs[0][1], places=6)

            # Tamper payload and expect ValueError
            raw = json.loads(bundle_path.read_text())
            raw["payload"]["b2"] = 99.0
            bundle_path.write_text(json.dumps(raw))
            with self.assertRaises(ValueError):
                load_model_bundle(str(bundle_path))

        lr = LogisticRegression(n_iter=30).fit(X, y)
        with tempfile.TemporaryDirectory() as tmpdir:
            lr_path = Path(tmpdir) / "lr.json"
            save_model_bundle(lr, str(lr_path))
            loaded_lr, _ = load_model_bundle(str(lr_path))
            self.assertEqual(loaded_lr.predict(X), lr.predict(X))


if __name__ == "__main__":
    unittest.main()
