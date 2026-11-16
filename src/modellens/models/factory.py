"""Unified factory for creating models from configuration dictionaries."""
from typing import Dict, Any
from .base import BaseModel
from .registry import get_model

def create_model(model_type: str, hyperparameters: Dict[str, Any] = None, random_seed: int = 42) -> BaseModel:
    """Create a configured model instance."""
    params = dict(hyperparameters or {})
    if "random_seed" not in params:
        params["random_seed"] = random_seed
    return get_model(model_type, **params)
