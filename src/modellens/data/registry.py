"""Dataset registry for discovery and dynamic loading."""
from typing import Dict, Type
from .base import BaseDataset

_REGISTRY: Dict[str, Type[BaseDataset]] = {}

def register_dataset(name: str):
    """Decorator to register a dataset class."""
    def decorator(cls: Type[BaseDataset]):
        _REGISTRY[name.lower()] = cls
        return cls
    return decorator

def get_dataset(name: str, **kwargs) -> BaseDataset:
    """Retrieve an instantiated dataset by name."""
    name_clean = name.lower()
    if name_clean not in _REGISTRY:
        raise KeyError(f"Dataset '{name}' is not registered. Available: {list_datasets()}")
    return _REGISTRY[name_clean](**kwargs)

def list_datasets():
    """List all registered dataset identifiers."""
    return list(_REGISTRY.keys())
