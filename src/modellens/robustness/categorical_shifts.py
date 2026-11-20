"""Categorical frequency shifts and rare level perturbations."""
import random
from typing import List

class CategoryFrequencyShifter:
    """Inverts or skews the prevalence of discrete categorical codes."""
    def __init__(self, shift_prob: float = 0.3, random_seed: int = 42):
        self.shift_prob = shift_prob
        self.random_seed = random_seed

    def transform(self, X: List[List[float]], cat_indices: List[int]) -> List[List[float]]:
        rng = random.Random(self.random_seed)
        out = []
        for row in X:
            r = list(row)
            for idx in cat_indices:
                if rng.random() < self.shift_prob:
                    r[idx] = 1.0 - r[idx] # Flip binary category code
            out.append(r)
        return out
