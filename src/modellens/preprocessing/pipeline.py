"""Composite preprocessing pipeline ensuring zero leakage."""
from typing import List, Optional
from .transformers import StandardScaler, SimpleImputer

class PreprocessingPipeline:
    """
    Chains imputer and scaler into a single leakage-safe pipeline.
    Must be fitted on training data only.
    """
    def __init__(self, with_imputer: bool = True, with_scaler: bool = True):
        self.imputer = SimpleImputer() if with_imputer else None
        self.scaler = StandardScaler() if with_scaler else None

    def fit(self, X: List[List[float]]):
        cur = X
        if self.imputer:
            self.imputer.fit(cur)
            cur = self.imputer.transform(cur)
        if self.scaler:
            self.scaler.fit(cur)
        return self

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        cur = X
        if self.imputer:
            cur = self.imputer.transform(cur)
        if self.scaler:
            cur = self.scaler.transform(cur)
        return cur

    def fit_transform(self, X: List[List[float]]) -> List[List[float]]:
        return self.fit(X).transform(X)
