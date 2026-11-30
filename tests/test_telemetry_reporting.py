"""Unit tests for latency profiler, ledger, trust scorecard, and model card generator."""
import sys
import json
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from modellens.models.linear import LogisticRegression
from modellens.telemetry.profiler import LatencyProfiler
from modellens.telemetry.ledger import ExperimentLedger
from modellens.reporting.trust_score import TrustworthinessScorer
from modellens.reporting.model_card import ModelCardGenerator
from modellens.reporting.report_exporter import export_html_executive_report, export_markdown_summary


class TestTelemetryAndReporting(unittest.TestCase):

    def test_profiler_and_ledger(self):
        X = [[1.0, 2.0], [-1.0, -2.0]] * 10
        y = [1, 0] * 10
        clf = LogisticRegression(n_iter=20).fit(X, y)
        lat = LatencyProfiler().profile_inference(clf.predict_proba, X, n_runs=5)
        self.assertGreater(lat.throughput_samples_per_sec, 0.0)
        self.assertLessEqual(lat.p50_ms, lat.p99_ms)

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = ExperimentLedger(str(Path(tmpdir) / "ledger.jsonl"))
            ledger.log_run("test_exp", "logreg", {"accuracy": 0.95})
            runs = ledger.read_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["model"], "logreg")

    def test_trust_scorecard_and_model_card(self):
        scorer = TrustworthinessScorer()
        card_pass = scorer.score(0.96, 0.04, 0.92, 0.90, 0.85, 0.03)
        self.assertEqual(card_pass.sla_status, "PASS")
        self.assertGreater(card_pass.overall_score, 85.0)

        card_fail = scorer.score(0.96, 0.45, 0.60, 0.30, 0.65, 0.25)
        self.assertEqual(card_fail.sla_status, "FAIL")
        self.assertGreaterEqual(len(card_fail.sla_violations), 3)

        mc = ModelCardGenerator().generate("MLP", "synthetic", card_pass, {"acc": 0.96})
        self.assertIn("Executive Trustworthiness Summary", mc["markdown"])
        self.assertEqual(json.loads(mc["json"])["trust_scorecard"]["grade"], card_pass.grade)

        rows = [{"model": "LogReg", "acc_iid": 0.96, "acc_shift": 0.88, "ece": 0.04, "stability": 0.94, "det_auroc": 0.81}]
        html_rep = export_html_executive_report("Audit", card_pass, rows)
        md_rep = export_markdown_summary("Audit", card_pass, rows)
        self.assertIn("<table>", html_rep)
        self.assertIn("LogReg", md_rep)


if __name__ == "__main__":
    unittest.main()
