"""Counterfactual Explanation and Algorithmic Recourse Optimizer."""
import math
import random
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class CounterfactualResult:
    original_input: List[float]
    counterfactual_input: List[float]
    original_prob: float
    counterfactual_prob: float
    target_class: int
    validity: bool
    l1_distance: float
    l2_distance: float
    sparsity_changes: int
    feature_deltas: List[float]


class CounterfactualGenerator:
    """
    Finds minimal perturbations x_cf = x + delta such that model predicts target_class
    while minimizing weighted L1 sparsity and L2 proximity cost:
    min_delta  loss(f(x + delta), y_target) + lambda_l1 * ||delta||_1 + lambda_l2 * ||delta||_2^2.
    """

    def __init__(
        self,
        model,
        max_iter: int = 120,
        step_size: float = 0.15,
        l1_penalty: float = 0.05,
        l2_penalty: float = 0.02,
        immutable_indices: Optional[List[int]] = None,
        random_seed: int = 42,
    ):
        self.model = model
        self.max_iter = max_iter
        self.step_size = step_size
        self.l1_penalty = l1_penalty
        self.l2_penalty = l2_penalty
        self.immutable_indices = set(immutable_indices or [])
        self.random_seed = random_seed

    def generate(self, x: List[float], target_class: Optional[int] = None) -> CounterfactualResult:
        d = len(x)
        orig_prob = self.model.predict_proba([x])[0][1]
        orig_pred = 1 if orig_prob >= 0.5 else 0
        tgt = (1 - orig_pred) if target_class is None else target_class

        cur = list(x)
        rng = random.Random(self.random_seed)
        best_cf = list(x)
        best_dist = float("inf")
        found_valid = False

        # Hybrid directional coordinate + stochastic evolutionary search (model-agnostic)
        for it in range(self.max_iter):
            cur_prob = self.model.predict_proba([cur])[0][1]
            cur_pred = 1 if cur_prob >= 0.5 else 0
            if cur_pred == tgt:
                dist = sum(abs(a - b) for a, b in zip(cur, x))
                if dist < best_dist:
                    best_dist = dist
                    best_cf = list(cur)
                    found_valid = True

            # Estimate directional gradient per mutable coordinate
            best_step = None
            best_obj = float("inf")
            for j in range(d):
                if j in self.immutable_indices:
                    continue
                for sign in (-1.0, 1.0):
                    cand = list(cur)
                    cand[j] += sign * self.step_size * (0.98 ** (it // 10))
                    p1 = self.model.predict_proba([cand])[0][1]
                    target_gap = (1.0 - p1) if tgt == 1 else p1
                    delta = [cand[k] - x[k] for k in range(d)]
                    l1 = sum(abs(v) for v in delta)
                    l2 = sum(v * v for v in delta)
                    obj = target_gap * 5.0 + self.l1_penalty * l1 + self.l2_penalty * l2
                    if obj < best_obj:
                        best_obj = obj
                        best_step = cand

            if best_step is not None:
                cur = best_step
            else:
                # Escape flat tree plateaus with bounded random perturbation
                cur = [
                    cur[j] if j in self.immutable_indices else cur[j] + rng.gauss(0.0, self.step_size)
                    for j in range(d)
                ]

        final_x = best_cf if found_valid else cur
        final_prob = self.model.predict_proba([final_x])[0][1]
        final_pred = 1 if final_prob >= 0.5 else 0
        deltas = [cf - orig for cf, orig in zip(final_x, x)]
        l1_dist = sum(abs(v) for v in deltas)
        l2_dist = math.sqrt(sum(v * v for v in deltas))
        changed = sum(1 for v in deltas if abs(v) > 1e-4)

        return CounterfactualResult(
            original_input=list(x),
            counterfactual_input=final_x,
            original_prob=orig_prob,
            counterfactual_prob=final_prob,
            target_class=tgt,
            validity=(final_pred == tgt),
            l1_distance=l1_dist,
            l2_distance=l2_dist,
            sparsity_changes=changed,
            feature_deltas=deltas,
        )
