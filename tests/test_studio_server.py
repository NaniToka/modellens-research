"""Integration tests for StudioEngine, REST API endpoints, and UI bundle integrity."""
import sys
import json
import threading
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import unittest
from http.server import ThreadingHTTPServer
from modellens.studio.engine import StudioEngine
from modellens.studio.server import create_studio_handler


class TestStudioServer(unittest.TestCase):

    def test_engine_and_http_endpoints(self):
        engine = StudioEngine(random_seed=42)
        snap = engine.get_snapshot()
        self.assertEqual(snap["version"], "2.0.0")
        self.assertGreaterEqual(len(snap["models"]), 6)

        handler = create_studio_handler(engine)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read())["status"], "ok")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/snapshot") as resp:
                data = json.loads(resp.read())
                self.assertIn("scorecard", data)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/simulate",
                data=json.dumps({"rho_train": 0.9, "rho_test": -0.9, "noise_std": 0.1, "alpha": 0.1}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                sim = json.loads(resp.read())
                self.assertIn("silent_failure_rate", sim)

            req_cf = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/counterfactual",
                data=json.dumps({"features": snap["sample_instance"], "model_type": "logistic_regression"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_cf) as resp:
                cf = json.loads(resp.read())
                self.assertIn("validity", cf)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                html_text = resp.read().decode("utf-8")
                self.assertIn("ModelLens Studio", html_text)
        finally:
            server.shutdown()
            server.server_close()

    def test_standalone_dashboard_exists(self):
        dash = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
        self.assertTrue(dash.exists())
        text = dash.read_text(encoding="utf-8")
        self.assertIn('<meta name="color-scheme" content="light dark">', text)
        self.assertIn("AI Reliability &amp; Explanation Stability Command Center", text)


if __name__ == "__main__":
    unittest.main()
