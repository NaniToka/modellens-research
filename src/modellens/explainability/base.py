"""Base interfaces and containers for local and global feature attribution."""
from dataclasses import dataclass, field
from typing import List, Optional
from abc import ABC, abstractmethod

@dataclass
class AttributionResult:
    attributions: List[float]
    base_value: float
    prediction_value: float
    feature_names: List[str] = field(default_factory=list)

class BaseExplainer(ABC):
    """Abstract base class for all feature attribution explainers."""
    
    def __init__(self, model, background_data: List[List[float]], feature_names: Optional[List[str]] = None, random_seed: int = 42):
        self.model = model
        self.background_data = background_data
        self.n_features = len(background_data[0]) if background_data else 0
        self.feature_names = feature_names or [f"feature_{i+1}" for i in range(self.n_features)]
        self.random_seed = random_seed
        
        # Calculate background expectation
        bg_probs = self.model.predict_proba(self.background_data)
        self.expected_value = sum(p[1] for p in bg_probs) / max(1, len(bg_probs))

    @abstractmethod
    def explain_instance(self, x: List[float]) -> AttributionResult:
        """Compute feature attributions for a single observation."""
        pass

    def explain_dataset(self, X: List[List[float]]) -> List[AttributionResult]:
        """Compute feature attributions for multiple observations."""
        return [self.explain_instance(x) for x in X]
