"""Zero-dependency threaded HTTP REST API & static web server for ModelLens Enterprise Studio."""
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlsplit

from .engine import StudioEngine

WEB_DIR = Path(__file__).resolve().parent / "web"

_TEXT_MIME_PREFIXES = ("text/", "application/javascript", "application/json", "image/svg+xml")


def create_studio_handler(engine: Optional[StudioEngine] = None):
    studio_engine = engine or StudioEngine()
    web_root = WEB_DIR.resolve()

    class StudioRequestHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, status: int, content_type: str, body: bytes, extra_headers: Optional[dict] = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload):
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _send_file(self, path: Path):
            if not path.exists() or not path.is_file():
                self.send_error(404, "Asset not found")
                return
            mime, _ = mimetypes.guess_type(str(path))
            mime_str = mime or "application/octet-stream"
            if mime_str.startswith(_TEXT_MIME_PREFIXES):
                mime_str = f"{mime_str}; charset=utf-8"
            self._send_bytes(200, mime_str, path.read_bytes())

        def log_message(self, format, *args):
            # Suppress noisy default stderr logs during test execution
            pass

        def do_GET(self):
            parsed = urlsplit(self.path)
            path_only = parsed.path
            qs = parse_qs(parsed.query)
            dataset = qs.get("dataset", ["synthetic_shortcut"])[0]
            refresh = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")

            if path_only == "/api/health":
                return self._send_json(200, {"status": "ok", "service": "ModelLens Studio v2.0.0"})
            if path_only == "/api/snapshot":
                return self._send_json(200, studio_engine.get_snapshot(dataset=dataset, force_refresh=refresh))
            if path_only == "/api/model-card":
                return self._send_json(200, studio_engine.get_model_card(dataset=dataset))
            if path_only == "/api/report":
                rep = studio_engine.get_executive_report(dataset=dataset)
                fmt = qs.get("format", ["json"])[0]
                if fmt == "html":
                    return self._send_bytes(
                        200,
                        "text/html; charset=utf-8",
                        rep["html"].encode("utf-8"),
                        {"Content-Disposition": f'attachment; filename="modellens_report_{dataset}.html"'},
                    )
                if fmt == "md":
                    return self._send_bytes(
                        200,
                        "text/markdown; charset=utf-8",
                        rep["markdown"].encode("utf-8"),
                        {"Content-Disposition": f'attachment; filename="modellens_report_{dataset}.md"'},
                    )
                return self._send_json(200, rep)
            if path_only == "/api/ledger":
                limit = max(1, min(200, int(qs.get("limit", ["50"])[0])))
                return self._send_json(200, {"runs": studio_engine.ledger.read_runs(limit=limit)})

            rel = "index.html" if path_only in ("/", "") else path_only.lstrip("/")
            target = (web_root / rel).resolve()
            try:
                target.relative_to(web_root)
            except ValueError:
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

            path_only = urlsplit(self.path).path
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
                dataset = str(data.get("dataset", "synthetic_shortcut"))
                return self._send_json(200, studio_engine.inspect_instance(features, model_type, dataset))
            if path_only == "/api/counterfactual":
                features = [float(v) for v in data.get("features", [0.0] * 10)]
                model_type = str(data.get("model_type", "logistic_regression"))
                imm = [int(i) for i in data.get("immutable_indices", [])]
                dataset = str(data.get("dataset", "synthetic_shortcut"))
                return self._send_json(
                    200, studio_engine.generate_counterfactual(features, model_type, imm, dataset)
                )
            if path_only == "/api/conformal":
                alpha = float(data.get("alpha", 0.10))
                model_type = str(data.get("model_type", "random_forest"))
                dataset = str(data.get("dataset", "synthetic_shortcut"))
                return self._send_json(200, studio_engine.evaluate_conformal(alpha, model_type, dataset))
            if path_only == "/api/ledger":
                entry = studio_engine.ledger.log_run(
                    experiment_name=str(data.get("experiment", "studio_audit")),
                    model_name=str(data.get("model", "ensemble_suite")),
                    metrics=data.get("metrics", {}),
                    tags=data.get("tags", {}),
                )
                return self._send_json(200, {"logged": True, "entry": entry})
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
