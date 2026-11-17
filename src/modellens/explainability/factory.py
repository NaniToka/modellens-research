"""Factory for instantiating explainers from configurations."""
from typing import List, Optional
from .base import BaseExplainer
from .shap_explainer import KernelSHAPExplainer, LinearSHAPExplainer
from .lime_explainer import LIMEExplainer
from .integrated_gradients import IntegratedGradientsExplainer

def create_explainer(method: str, model, background_data: List[List[float]],
                     feature_names: Optional[List[str]] = None, **kwargs) -> BaseExplainer:
    """Instantiate explainer based on method string."""
    m = method.lower()
    if m in ["kernel_shap", "shap"]:
        return KernelSHAPExplainer(model, background_data, feature_names=feature_names, **kwargs)
    elif m == "linear_shap":
        return LinearSHAPExplainer(model, background_data, feature_names=feature_names, **kwargs)
    elif m == "lime":
        return LIMEExplainer(model, background_data, feature_names=feature_names, **kwargs)
    elif m in ["integrated_gradients", "ig"]:
        return IntegratedGradientsExplainer(model, background_data, feature_names=feature_names, **kwargs)
    else:
        raise ValueError(f"Unknown explainer method '{method}'. Available: kernel_shap, linear_shap, lime, integrated_gradients")
