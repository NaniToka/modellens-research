"""Command-line interface for ModelLens Enterprise & Research Platform."""
import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple

from .runner import MasterExperimentRunner


def _ensure_repo_on_path():
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


_BENCHMARK_MODULES: Dict[str, Tuple[str, str]] = {
    "model-comparison": ("experiments.model_comparison.runner", "run_model_comparison"),
    "calibration-benchmark": ("experiments.calibration.runner", "run_calibration_benchmark"),
    "stability-benchmark": ("experiments.explanation_stability.runner", "run_stability_benchmark"),
    "drift-benchmark": ("experiments.distribution_shift.runner", "run_distribution_shift_benchmark"),
    "ablation-benchmark": ("experiments.ablation.runner", "run_ablation_benchmark"),
    "shortcut-benchmark": ("experiments.shortcut_reversal.runner", "run_shortcut_reversal_experiment"),
    "reliability-benchmark": ("experiments.reliability_detection.runner", "run_reliability_benchmark"),
    "sweep": ("experiments.sweep", "run_multi_seed_sweep"),
}


def _run_benchmark_module(command: str):
    _ensure_repo_on_path()
    mod_path, fn_name = _BENCHMARK_MODULES[command]
    mod = importlib.import_module(mod_path)
    fn: Callable = getattr(mod, fn_name)
    result = fn()
    if result is not None:
        print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="modellens",
        description="ModelLens v2.0 Enterprise AI Observability, Explainability & Reliability CLI",
    )
    parser.add_argument(
        "command",
        choices=[
            "run-all",
            *_BENCHMARK_MODULES.keys(),
            "audit",
            "report",
            "studio",
            "bundle",
            "version",
        ],
        help="Command to execute",
    )
    parser.add_argument("--port", type=int, default=8765, help="Port for ModelLens Studio server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for ModelLens Studio server")
    parser.add_argument(
        "--dataset",
        default="synthetic_shortcut",
        choices=["synthetic_shortcut", "credit_risk", "medical_triage", "student_performance"],
        help="Target dataset domain for audit, report, or telemetry",
    )
    parser.add_argument("--format", dest="fmt", default="md", choices=["md", "html", "json"], help="Output format")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--output", default=None, help="Optional output file path")
    args = parser.parse_args(argv)

    if args.command == "version":
        import modellens
        print(f"ModelLens v{modellens.__version__}")
    elif args.command == "run-all":
        MasterExperimentRunner().run_all(log_telemetry=True)
    elif args.command in _BENCHMARK_MODULES:
        _run_benchmark_module(args.command)
    elif args.command == "audit":
        from ..studio.engine import StudioEngine
        card = StudioEngine(random_seed=args.seed).get_model_card(dataset=args.dataset)
        content = card["json"] if args.fmt == "json" else card["markdown"]
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")
            print(f"Audit Model Card exported to {out_path}")
        else:
            print(content)
    elif args.command == "report":
        from ..studio.engine import StudioEngine
        rep = StudioEngine(random_seed=args.seed).get_executive_report(dataset=args.dataset)
        content = rep["html"] if args.fmt == "html" else (json.dumps(rep, indent=2) if args.fmt == "json" else rep["markdown"])
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")
            print(f"Executive Audit Report ({args.fmt}) exported to {out_path}")
        else:
            print(content)
    elif args.command == "bundle":
        from ..studio.bundle import build_standalone_dashboard
        dest = build_standalone_dashboard(output_path=args.output)
        print(f"Standalone ModelLens Studio written to {dest}")
    elif args.command == "studio":
        from ..studio.server import run_studio_server
        run_studio_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
