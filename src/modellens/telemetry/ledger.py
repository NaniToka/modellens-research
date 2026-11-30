"""Append-only JSONL experiment telemetry and audit ledger."""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List


class ExperimentLedger:
    """Persists timestamped experiment runs and SLA telemetry into a queryable JSONL ledger."""

    def __init__(self, ledger_path: str = "results/metrics/experiment_ledger.jsonl"):
        self.ledger_path = Path(ledger_path)

    def log_run(self, experiment_name: str, model_name: str, metrics: Dict[str, Any], tags: Dict[str, str] = None) -> Dict[str, Any]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "run_id": uuid.uuid4().hex[:12],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": experiment_name,
            "model": model_name,
            "metrics": metrics,
            "tags": tags or {},
        }
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def read_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        lines = [line for line in self.ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        entries = [json.loads(line) for line in lines]
        return entries[-limit:]
