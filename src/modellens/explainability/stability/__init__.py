"""Explanation stability evaluation metrics and profilers."""
from .rank_correlation import spearman_rank_correlation, kendall_tau_correlation
from .distance import cosine_similarity, normalized_attribution_distance
from .top_k import top_k_overlap, top_k_jaccard
from .evaluator import ExplanationStabilityEvaluator, StabilityMetrics
from .batch_profiler import profile_dataset_stability

__all__ = [
    "spearman_rank_correlation", "kendall_tau_correlation",
    "cosine_similarity", "normalized_attribution_distance",
    "top_k_overlap", "top_k_jaccard",
    "ExplanationStabilityEvaluator", "StabilityMetrics", "profile_dataset_stability"
]
