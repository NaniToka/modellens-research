"""Command-line interface for ModelLens Enterprise & Research Platform."""
import sys
import json
import argparse
from pathlib import Path
from .runner import MasterExperimentRunner


def _ensure_repo_on_path():
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="modellens",
        description="ModelLens Enterprise AI Observability, Explainability & Reliability CLI",
    )
    parser.add_argument(
        "command",
        choices=[
            "run-all",
            "shortcut-benchmark",
            "reliability-benchmark",
            "audit",
            "studio",
            "version",
        ],
        help="Command to execute",
    )
    parser.add_argument("--port", type=int, default=8765, help="Port for ModelLens Studio server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for ModelLens Studio server")
    parser.add_argument("--output", default=None, help="Optional output file path for audit report")
    args = parser.parse_args(argv)

    if args.command == "run-all":
        runner = MasterExperimentRunner()
        runner.run_all(log_telemetry=True)
    elif args.command == "version":
        import modellens
        print(f"ModelLens v{modellens.__version__}")
    elif args.command == "shortcut-benchmark":
        _ensure_repo_on_path()
        from experiments.shortcut_reversal.runner import run_shortcut_reversal_experiment
        run_shortcut_reversal_experiment()
    elif args.command == "reliability-benchmark":
        _ensure_repo_on_path()
        from experiments.reliability_detection.runner import run_reliability_benchmark
        run_reliability_benchmark()
    elif args.command == "audit":
        from ..studio.engine import StudioEngine
        card = StudioEngine().get_model_card()
        if args.output:
            Path(args.output).write_text(card["markdown"], encoding="utf-8")
            print(f"Audit Model Card exported to {args.output}")
        else:
            print(card["markdown"])
    elif args.command == "studio":
        from ..studio.server import run_studio_server
        run_studio_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
