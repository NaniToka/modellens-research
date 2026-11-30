"""Experiment orchestration and CLI interfaces."""
from .runner import MasterExperimentRunner


def main(argv=None):
    """Lazily dispatches to CLI entrypoint to avoid runpy import warnings."""
    from .cli import main as _cli_main
    return _cli_main(argv)


__all__ = ["MasterExperimentRunner", "main"]
