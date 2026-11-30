"""Zero-dependency threaded HTTP REST API & static web server for ModelLens Enterprise Studio."""
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from .engine import StudioEngine

WEB_DIR = Path(__file__).resolve().parent / "web"


def create_studio_handler(engine: Optional[StudioEngine] = None):
    studio_engine = engine or StudioEngine()

    class StudioRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path):
            if not path.exists() or not path.is_file():
                self.send_error(404, "Asset not found")
                return
            mime, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            # Suppress noisy default stderr request logs in clean tests
            pass

        def do_GET(self):
            path_only = self.path.split("?", 1)[0]
            if path_only == "/api/health":
                return self._send_json(200, {"status": "ok", "service": "ModelLens Studio v2.0.0"})
            if path_only == "/api/snapshot":
                return self._send_json(200, studio_engine.get_snapshot())
            if path_only == "/api/model-card":
                return self._send_json(200, studio_engine.get_model_card())
            if path_only == "/api/ledger":
                return self._send_json(200, {"runs": studio_engine.ledger.read_runs()})

            rel = "index.html" if path_only in ("/", "") else path_only.lstrip("/")
            target = (WEB_DIR / rel).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())):
                self.send_error(403, "Forbidden")
                return
            return self._send_file(target)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json(400, {"error": "Invalid JSON body"})

            path_only = self.path.split("?", 1)[0]
            if path_only == "/api/simulate":
                res = studio_engine.run_simulation(
                    rho_train=float(data.get("rho_train", 0.85)),
                    rho_test=float(data.get("rho_test", -0.85)),
                    noise_std=float(data.get("noise_std", 0.10)),
                    alpha=float(data.get("alpha", 0.10)),
                )
                return self._send_json(200, res)
            if path_only == "/api/inspect":
                features = [float(v) for v in data.get("features", [0.0] * 10)]
                model_type = str(data.get("model_type", "logistic_regression"))
                return self._send_json(200, studio_engine.inspect_instance(features, model_type))
            if path_only == "/api/counterfactual":
                features = [float(v) for v in data.get("features", [0.0] * 10)]
                model_type = str(data.get("model_type", "logistic_regression"))
                imm = [int(i) for i in data.get("immutable_indices", [])]
                return self._send_json(200, studio_engine.generate_counterfactual(features, model_type, imm))
            return self._send_json(404, {"error": "Unknown API endpoint"})

    return StudioRequestHandler


def run_studio_server(host: str = "127.0.0.1", port: int = 8765):
    handler = create_studio_handler()
    server = ThreadingHTTPServer((host, port), handler)
    print(f"ModelLens Enterprise Studio running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ModelLens Studio.")
    finally:
        server.server_close()
