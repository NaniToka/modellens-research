"""Explainability module for ModelLens."""
from .base import BaseExplainer, AttributionResult
from .shap_explainer import KernelSHAPExplainer, LinearSHAPExplainer
from .lime_explainer import LIMEExplainer
from .permutation import PermutationImportance
from .integrated_gradients import IntegratedGradientsExplainer
from .global_importance import aggregate_global_importance
from .factory import create_explainer

__all__ = [
    "BaseExplainer", "AttributionResult", "KernelSHAPExplainer", "LinearSHAPExplainer",
    "LIMEExplainer", "PermutationImportance", "IntegratedGradientsExplainer",
    "aggregate_global_importance", "create_explainer"
]
