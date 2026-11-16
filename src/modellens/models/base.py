"""Base interfaces and prediction containers for predictive models."""
from dataclasses import dataclass, field
from typing import List, Optional
from abc import ABC, abstractmethod

@dataclass
class ModelPrediction:
    predictions: List[int]
    probabilities: List[List[float]]
    logits: Optional[List[List[float]]] = None

class BaseModel(ABC):
    """Abstract base estimator for all ModelLens predictive models."""
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.is_fitted = False
        self.n_classes_ = 2

    @abstractmethod
    def fit(self, X: List[List[float]], y: List[int]):
        """Fit model on training observations."""
        pass

    @abstractmethod
    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        """Predict class probability distribution for each sample."""
        pass

    def predict(self, X: List[List[float]]) -> List[int]:
        """Predict class with highest probability."""
        probs = self.predict_proba(X)
        return [0 if p[0] >= p[1] else 1 for p in probs]

    def predict_detailed(self, X: List[List[float]]) -> ModelPrediction:
        """Return structured prediction container."""
        probs = self.predict_proba(X)
        preds = [0 if p[0] >= p[1] else 1 for p in probs]
        return ModelPrediction(predictions=preds, probabilities=probs)
