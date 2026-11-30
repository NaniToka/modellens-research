"""Configuration management, dataclasses, and zero-dependency YAML/JSON loaders for ModelLens."""
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import json
from pathlib import Path


def _parse_scalar(val: str) -> Any:
    v = val.strip()
    if not v or v in ("null", "None", "~"):
        return None
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        if "." in v or "e" in v.lower():
            return float(v)
        return int(v)
    except ValueError:
        return v


def parse_yaml_subset(text: str) -> Dict[str, Any]:
    """Zero-dependency YAML subset parser supporting nested mappings, lists, scalars, and comments."""
    try:
        import yaml  # type: ignore
        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        pass

    lines = []
    for raw in text.splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if stripped.strip():
            indent = len(raw) - len(raw.lstrip(" "))
            lines.append((indent, stripped.strip()))

    def parse_block(idx: int, min_indent: int):
        result_dict: Dict[str, Any] = {}
        result_list: List[Any] = []
        mode: Optional[str] = None

        while idx < len(lines):
            indent, content = lines[idx]
            if indent < min_indent:
                break

            if content.startswith("- "):
                if mode is None:
                    mode = "list"
                item_str = content[2:].strip()
                if ":" in item_str and not item_str.startswith(('"', "'")):
                    sub_k, sub_v = item_str.split(":", 1)
                    d = {sub_k.strip(): _parse_scalar(sub_v)}
                    result_list.append(d)
                else:
                    result_list.append(_parse_scalar(item_str))
                idx += 1
            elif ":" in content:
                if mode is None:
                    mode = "dict"
                key, rest = content.split(":", 1)
                key = key.strip()
                rest = rest.strip()
                if rest == "":
                    idx += 1
                    if idx < len(lines) and lines[idx][0] > indent:
                        nested, idx = parse_block(idx, lines[idx][0])
                        result_dict[key] = nested
                    else:
                        result_dict[key] = {}
                else:
                    result_dict[key] = _parse_scalar(rest)
                    idx += 1
            else:
                idx += 1

        return (result_list if mode == "list" else result_dict), idx

    parsed, _ = parse_block(0, 0)
    return parsed if isinstance(parsed, dict) else {}


@dataclass
class DatasetConfig:
    name: str = "synthetic_shortcut"
    n_samples: int = 1000
    n_stable: int = 4
    n_spurious: int = 2
    n_nuisance: int = 4
    train_spurious_corr: float = 0.90
    test_spurious_corr: float = -0.90
    noise_std: float = 0.1
    random_state: int = 42


@dataclass
class ModelConfig:
    model_type: str = "random_forest"
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    random_state: int = 42


@dataclass
class ExplainerConfig:
    method: str = "kernel_shap"
    n_samples: int = 100
    random_state: int = 42


@dataclass
class ReliabilityConfig:
    confidence_threshold: float = 0.85
    stability_threshold: float = 0.85
    conformal_alpha: float = 0.10


@dataclass
class ModelLensConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    explainer: ExplainerConfig = field(default_factory=ExplainerConfig)
    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    random_seed: int = 42
    output_dir: str = "results"
    raw: Dict[str, Any] = field(default_factory=dict)


def load_raw_config(path: str) -> Dict[str, Any]:
    """Load arbitrary YAML or JSON configuration file into dictionary."""
    config_path = Path(path)
    if not config_path.exists():
        return {}
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in (".yaml", ".yml"):
        return parse_yaml_subset(text)
    return json.loads(text)


def load_config(path: str) -> ModelLensConfig:
    """Load structured ModelLensConfig from YAML or JSON file."""
    data = load_raw_config(path)
    if not data:
        return ModelLensConfig()

    ds_dict = {k: v for k, v in data.get("dataset", {}).items()} if isinstance(data.get("dataset"), dict) else {}
    m_dict = {k: v for k, v in data.get("model", {}).items()} if isinstance(data.get("model"), dict) else {}
    e_dict = {k: v for k, v in data.get("explainer", {}).items()} if isinstance(data.get("explainer"), dict) else {}
    r_dict = {k: v for k, v in data.get("reliability", {}).items()} if isinstance(data.get("reliability"), dict) else {}

    return ModelLensConfig(
        dataset=DatasetConfig(**ds_dict),
        model=ModelConfig(**m_dict),
        explainer=ExplainerConfig(**e_dict),
        reliability=ReliabilityConfig(**r_dict),
        random_seed=data.get("random_seed", 42),
        output_dir=data.get("output_dir", "results"),
        raw=data,
    )
