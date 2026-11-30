"""Tests for CLI entrypoints, multi-domain StudioEngine conformal solver, and executive report exports."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from modellens import __version__
from modellens.experiments.cli import main as cli_main
from modellens.studio.engine import StudioEngine


class TestCLIAndReporting(unittest.TestCase):

    def test_cli_version_audit_and_report(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["version"])
        self.assertIn(f"ModelLens v{__version__}", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmpdir:
            card_path = Path(tmpdir) / "card.json"
            rep_path = Path(tmpdir) / "report.html"
            cli_main(["audit", "--dataset", "medical_triage", "--format", "json", "--output", str(card_path)])
            cli_main(["report", "--dataset", "student_performance", "--format", "html", "--output", str(rep_path)])

            card_payload = json.loads(card_path.read_text(encoding="utf-8"))
            self.assertEqual(card_payload["schema"], "modellens-eu-ai-act-card-v2")
            self.assertEqual(card_payload["model_details"]["dataset"], "medical_triage")

            rep_html = rep_path.read_text(encoding="utf-8")
            self.assertIn("ModelLens Executive Audit Report (student_performance)", rep_html)
            self.assertIn("Trustworthiness Index:", rep_html)

    def test_engine_conformal_and_domain_switching(self):
        eng = StudioEngine(random_seed=42)
        cp_90 = eng.evaluate_conformal(alpha=0.10, model_type="random_forest", dataset="synthetic_shortcut")
        cp_95 = eng.evaluate_conformal(alpha=0.05, model_type="random_forest", dataset="synthetic_shortcut")
        self.assertGreaterEqual(cp_95["split_set_size"], cp_90["split_set_size"])
        self.assertGreater(cp_90["mondrian_minority_coverage"], 0.70)

        snap_med = eng.get_snapshot("medical_triage")
        self.assertEqual(snap_med["dataset"], "medical_triage")
        self.assertEqual(len(snap_med["feature_names"]), 8)


if __name__ == "__main__":
    unittest.main()
