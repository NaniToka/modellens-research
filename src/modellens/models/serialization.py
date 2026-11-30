"""Model bundle serialization with SHA-256 integrity verification."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict
from .linear import LogisticRegression, LinearSVC
from .neural.mlp import MLPClassifier


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def save_model_bundle(model, path: str, metadata: Dict[str, Any] = None) -> str:
    """Serialize supported model parameters into a tamper-evident JSON bundle with SHA-256 digest."""
    if isinstance(model, (LogisticRegression, LinearSVC)):
        payload = {
            "model_type": "logistic_regression" if isinstance(model, LogisticRegression) else "linear_svc",
            "weights": list(model.weights or []),
            "bias": float(model.bias),
            "random_seed": model.random_seed,
        }
    elif isinstance(model, MLPClassifier):
        payload = {
            "model_type": "mlp",
            "hidden_dim": model.hidden_dim,
            "activation": model.activation,
            "W1": model.W1,
            "b1": model.b1,
            "W2": model.W2,
            "b2": float(model.b2),
            "random_seed": model.random_seed,
        }
    else:
        raise TypeError(f"Serialization not supported for {type(model).__name__}")

    meta = dict(metadata or {})
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    bundle = {"schema": "modellens-bundle-v2", "sha256": digest, "metadata": meta, "payload": payload}

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return digest


def load_model_bundle(path: str):
    """Load serialized model bundle after verifying SHA-256 integrity checksum."""
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = bundle["payload"]
    expected = bundle["sha256"]
    actual = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    if actual != expected:
        raise ValueError(f"Model bundle checksum mismatch: expected {expected}, got {actual}")

    mtype = payload["model_type"]
    if mtype in ("logistic_regression", "linear_svc"):
        cls = LogisticRegression if mtype == "logistic_regression" else LinearSVC
        m = cls(random_seed=payload.get("random_seed", 42))
        m.weights = list(payload["weights"])
        m.bias = float(payload["bias"])
        m.is_fitted = True
        return m, bundle.get("metadata", {})
    if mtype == "mlp":
        m = MLPClassifier(
            hidden_dim=payload["hidden_dim"],
            activation=payload.get("activation", "relu"),
            random_seed=payload.get("random_seed", 42),
        )
        m.W1 = payload["W1"]
        m.b1 = payload["b1"]
        m.W2 = payload["W2"]
        m.b2 = float(payload["b2"])
        m.is_fitted = True
        return m, bundle.get("metadata", {})
    raise ValueError(f"Unsupported serialized model_type '{mtype}'")
