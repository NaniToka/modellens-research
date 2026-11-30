"""Data module for ModelLens."""
from .base import BaseDataset, DatasetSplits, DatasetMetadata
from .registry import register_dataset, get_dataset, list_datasets

# Ensure all built-in datasets register on package import
from . import synthetic as _synthetic  # noqa: F401
from . import tabular as _tabular  # noqa: F401

__all__ = ["BaseDataset", "DatasetSplits", "DatasetMetadata", "register_dataset", "get_dataset", "list_datasets"]
