"""Models package for ModelLens."""
from .base import BaseModel, ModelPrediction
from .registry import register_model, get_model, list_models
from .factory import create_model

# Ensure all built-in architectures register on package import
from . import linear as _linear  # noqa: F401
from . import trees as _trees  # noqa: F401
from . import boosting as _boosting  # noqa: F401
from .neural import mlp as _mlp  # noqa: F401
from .neural import ensembles as _ensembles  # noqa: F401
from .neural import mc_dropout as _mc_dropout  # noqa: F401

__all__ = ["BaseModel", "ModelPrediction", "register_model", "get_model", "list_models", "create_model"]
