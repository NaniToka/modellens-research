"""
Configuration management dataclasses and loaders for ModelLens.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import json
import os
from pathlib import Path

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
class ModelLensConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    explainer: ExplainerConfig = field(default_factory=ExplainerConfig)
    random_seed: int = 42
    output_dir: str = "results"

def load_config(path: str) -> ModelLensConfig:
    """Load configuration from JSON or key-value file."""
    config_path = Path(path)
    if not config_path.exists():
        return ModelLensConfig()
    
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    dataset_cfg = DatasetConfig(**data.get("dataset", {}))
    model_cfg = ModelConfig(**data.get("model", {}))
    explainer_cfg = ExplainerConfig(**data.get("explainer", {}))
    
    return ModelLensConfig(
        dataset=dataset_cfg,
        model=model_cfg,
        explainer=explainer_cfg,
        random_seed=data.get("random_seed", 42),
        output_dir=data.get("output_dir", "results")
    )
