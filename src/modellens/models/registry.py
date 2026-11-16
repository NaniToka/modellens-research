"""Model registry and discovery mechanism."""
from typing import Dict, Type
from .base import BaseModel

_MODEL_REGISTRY: Dict[str, Type[BaseModel]] = {}

def register_model(name: str):
    """Decorator to register a model class."""
    def decorator(cls: Type[BaseModel]):
        _MODEL_REGISTRY[name.lower()] = cls
        return cls
    return decorator

def get_model(name: str, **kwargs) -> BaseModel:
    """Retrieve an instantiated model by identifier."""
    clean_name = name.lower()
    if clean_name not in _MODEL_REGISTRY:
        raise KeyError(f"Model '{name}' not found. Available: {list_models()}")
    return _MODEL_REGISTRY[clean_name](**kwargs)

def list_models():
    """List all registered model architectures."""
    return list(_MODEL_REGISTRY.keys())
