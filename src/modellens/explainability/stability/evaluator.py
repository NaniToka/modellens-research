"""Unified Explanation Stability Evaluator."""
from dataclasses import dataclass
import random
from typing import List, Dict, Any
from .rank_correlation import spearman_rank_correlation
from .distance import cosine_similarity, normalized_attribution_distance
from .top_k import top_k_overlap

@dataclass
class StabilityMetrics:
    spearman_rank_corr: float
    cosine_sim: float
    normalized_distance: float
    top_k_overlap: float

class ExplanationStabilityEvaluator:
    """
    Perturbs an input instance x with small Gaussian noise, generates perturbed
    explanations, and computes average stability metrics across perturbations.
    """
    def __init__(self, explainer, n_perturbations: int = 10, noise_std: float = 0.05,
                 top_k: int = 3, random_seed: int = 42):
        self.explainer = explainer
        self.n_perturbations = n_perturbations
        self.noise_std = noise_std
        self.top_k = top_k
        self.random_seed = random_seed

    def evaluate_instance(self, x: List[float]) -> StabilityMetrics:
        # Base explanation
        base_res = self.explainer.explain_instance(x)
        base_attr = base_res.attributions
        d = len(x)

        spearman_scores = []
        cosine_scores = []
        norm_distances = []
        top_k_scores = []

        rng = random.Random(self.random_seed)
        for _ in range(self.n_perturbations):
            x_pert = [x[j] + rng.gauss(0.0, self.noise_std) for j in range(d)]
            pert_res = self.explainer.explain_instance(x_pert)
            pert_attr = pert_res.attributions

            spearman_scores.append(spearman_rank_correlation(base_attr, pert_attr))
            cosine_scores.append(cosine_similarity(base_attr, pert_attr))
            norm_distances.append(normalized_attribution_distance(base_attr, pert_attr))
            top_k_scores.append(top_k_overlap(base_attr, pert_attr, k=self.top_k))

        m = len(spearman_scores)
        return StabilityMetrics(
            spearman_rank_corr=sum(spearman_scores) / m,
            cosine_sim=sum(cosine_scores) / m,
            normalized_distance=sum(norm_distances) / m,
            top_k_overlap=sum(top_k_scores) / m
        )
