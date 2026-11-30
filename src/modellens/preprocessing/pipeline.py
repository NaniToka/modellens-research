"""Composite preprocessing pipeline ensuring zero leakage and state export."""
from typing import List, Dict, Any
from .transformers import StandardScaler, MinMaxScaler, RobustScaler, SimpleImputer


class PreprocessingPipeline:
    """
    Chains imputer and scaler into a single leakage-safe pipeline.
    Must be fitted on training data only.
    """

    def __init__(self, with_imputer: bool = True, scaler_type: str = "standard", with_scaler: bool = True):
        self.imputer = SimpleImputer() if with_imputer else None
        if not with_scaler:
            self.scaler = None
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
        self.scaler_type = scaler_type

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

    def get_state(self) -> Dict[str, Any]:
        """Export fitted transformation statistics for audit traceability."""
        return {
            "scaler_type": self.scaler_type,
            "imputer_fills": getattr(self.imputer, "fill_values", None),
            "scaler_means": getattr(self.scaler, "means", getattr(self.scaler, "medians", None)),
            "scaler_scales": getattr(self.scaler, "stds", getattr(self.scaler, "iqrs", None)),
        }
