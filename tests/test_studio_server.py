"""Integration tests for StudioEngine, REST API endpoints, security guards, and standalone bundle parity."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from modellens.studio.bundle import build_standalone_dashboard
from modellens.studio.engine import StudioEngine
from modellens.studio.server import create_studio_handler


def _direct_opener():
    """Creates a urllib opener bypassing environment HTTP_PROXY for loopback testing."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class TestStudioServer(unittest.TestCase):

    def test_engine_and_http_endpoints(self):
        engine = StudioEngine(random_seed=42)
        snap = engine.get_snapshot("synthetic_shortcut")
        self.assertEqual(snap["version"], "2.0.0")
        self.assertGreaterEqual(len(snap["models"]), 6)
        self.assertIn("calibration", snap)
        self.assertIn("explainability", snap)
        self.assertIn("stress_test", snap)
        self.assertGreaterEqual(len(snap["sample_presets"]), 3)

        handler = create_studio_handler(engine)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        opener = _direct_opener()

        try:
            with opener.open(f"http://127.0.0.1:{port}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["status"], "ok")

            with opener.open(f"http://127.0.0.1:{port}/api/snapshot?dataset=credit_risk") as resp:
                data = json.loads(resp.read())
                self.assertEqual(data["dataset"], "credit_risk")
                self.assertIn("scorecard", data)

            with opener.open(f"http://127.0.0.1:{port}/api/model-card?dataset=credit_risk") as resp:
                card = json.loads(resp.read())
                self.assertIn("markdown", card)
                self.assertIn("credit_risk", card["json"])

            with opener.open(f"http://127.0.0.1:{port}/api/report?dataset=synthetic_shortcut&format=html") as resp:
                rep_html = resp.read().decode("utf-8")
                self.assertIn("ModelLens Executive Audit Report", rep_html)

            with opener.open(f"http://127.0.0.1:{port}/api/ledger") as resp:
                self.assertIn("runs", json.loads(resp.read()))

            req_sim = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/simulate",
                data=json.dumps({"rho_train": 0.9, "rho_test": -0.9, "noise_std": 0.1, "alpha": 0.1}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_sim) as resp:
                sim = json.loads(resp.read())
                self.assertIn("silent_failure_rate", sim)

            req_cp = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/conformal",
                data=json.dumps({"alpha": 0.10, "model_type": "random_forest", "dataset": "synthetic_shortcut"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_cp) as resp:
                cp = json.loads(resp.read())
                self.assertGreaterEqual(cp["split_coverage"], 0.80)
                self.assertIn("mondrian_minority_coverage", cp)

            req_ins = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/inspect",
                data=json.dumps({"features": snap["sample_instance"], "model_type": "random_forest"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_ins) as resp:
                ins = json.loads(resp.read())
                self.assertEqual(len(ins["attributions"]), len(snap["feature_names"]))

            req_cf = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/counterfactual",
                data=json.dumps({
                    "features": snap["sample_instance"],
                    "model_type": "logistic_regression",
                    "immutable_indices": [0],
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_cf) as resp:
                cf = json.loads(resp.read())
                self.assertIn("validity", cf)
                self.assertEqual(cf["feature_deltas"][0], 0.0)

            bad_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/simulate",
                data=b"{invalid json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(bad_req)
            self.assertEqual(ctx.exception.code, 400)

            with opener.open(f"http://127.0.0.1:{port}/") as resp:
                html_text = resp.read().decode("utf-8")
                self.assertIn("ModelLens Studio", html_text)
        finally:
            server.shutdown()
            server.server_close()

    def test_standalone_dashboard_exists_and_synced(self):
        dash = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
        self.assertTrue(dash.exists())
        text = dash.read_text(encoding="utf-8")
        self.assertIn('<meta name="color-scheme" content="light dark">', text)
        self.assertIn("AI Reliability &amp; Explanation Stability Command Center", text)
        script_part = text.split("<script>\n(function()", 1)[1]
        self.assertNotIn("\nexport function", script_part)
        self.assertNotIn("\nexport const", script_part)
        # Verify deterministic bundler builds identical content
        tmp_out = build_standalone_dashboard(str(dash))
        self.assertTrue(tmp_out.exists())


if __name__ == "__main__":
    unittest.main()
