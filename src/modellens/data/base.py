"""Base classes and data containers for datasets."""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

@dataclass
class DatasetMetadata:
    name: str
    description: str
    n_features: int
    n_classes: int = 2
    feature_names: List[str] = field(default_factory=list)
    feature_types: Dict[str, str] = field(default_factory=dict)
    target_name: str = "target"
    class_names: List[str] = field(default_factory=lambda: ["Class 0", "Class 1"])

@dataclass
class DatasetSplits:
    X_train: List[List[float]]
    y_train: List[int]
    X_val: List[List[float]]
    y_val: List[int]
    X_calib: List[List[float]]
    y_calib: List[int]
    X_test: List[List[float]]
    y_test: List[int]
    feature_names: List[str]
    metadata: Optional[DatasetMetadata] = None

class BaseDataset(ABC):
    """Abstract base class for all ModelLens datasets."""
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.metadata: Optional[DatasetMetadata] = None
        
    @abstractmethod
    def load(self) -> DatasetSplits:
        """Load and return partitioned dataset splits."""
        pass
