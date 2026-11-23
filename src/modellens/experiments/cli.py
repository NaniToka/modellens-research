"""Command-line interface for ModelLens."""
import sys
import argparse
from .runner import MasterExperimentRunner

def main():
    parser = argparse.ArgumentParser(description="ModelLens Research CLI Orchestrator")
    parser.add_argument("command", choices=["run-all", "shortcut-benchmark", "reliability-benchmark", "version"],
                        help="Action to execute")
    args = parser.parse_args()

    if args.command == "run-all":
        runner = MasterExperimentRunner()
        runner.run_all()
    elif args.command == "version":
        import modellens
        print(f"ModelLens v{modellens.__version__}")
    elif args.command == "shortcut-benchmark":
        from ...experiments.shortcut_reversal.runner import run_shortcut_reversal_experiment
        run_shortcut_reversal_experiment()
    elif args.command == "reliability-benchmark":
        from ...experiments.reliability_detection.runner import run_reliability_benchmark
        run_reliability_benchmark()

if __name__ == "__main__":
    main()
