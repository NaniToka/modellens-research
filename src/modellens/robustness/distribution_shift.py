"""Simulation of Covariate, Label, and Concept shifts."""
import random
from typing import List, Tuple

class CovariateShiftSimulator:
    """Shifts feature distribution P(X) by adding a directional shift vector."""
    def __init__(self, shift_magnitude: float = 1.0, random_seed: int = 42):
        self.shift_magnitude = shift_magnitude
        self.random_seed = random_seed

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        rng = random.Random(self.random_seed)
        d = len(X[0])
        shift_vector = [rng.gauss(0.0, 1.0) * self.shift_magnitude for _ in range(d)]
        return [[val + s for val, s in zip(row, shift_vector)] for row in X]

class LabelShiftSimulator:
    """Alters class prior distribution P(Y) via importance rejection sampling."""
    def __init__(self, target_pos_ratio: float = 0.8, random_seed: int = 42):
        self.target_pos_ratio = target_pos_ratio
        self.random_seed = random_seed

    def resample(self, X: List[List[float]], y: List[int]) -> Tuple[List[List[float]], List[int]]:
        pos_indices = [i for i, label in enumerate(y) if label == 1]
        neg_indices = [i for i, label in enumerate(y) if label == 0]
        rng = random.Random(self.random_seed)

        target_pos_count = int(len(X) * self.target_pos_ratio)
        target_neg_count = len(X) - target_pos_count

        resampled_idx = [rng.choice(pos_indices) for _ in range(target_pos_count)] +                         [rng.choice(neg_indices) for _ in range(target_neg_count)]
        rng.shuffle(resampled_idx)

        return [X[i] for i in resampled_idx], [y[i] for i in resampled_idx]

class ConceptShiftSimulator:
    """Alters conditional distribution P(Y|X) by flipping labels for a feature subspace."""
    def __init__(self, flip_feature_idx: int = 0, threshold: float = 0.0):
        self.flip_feature_idx = flip_feature_idx
        self.threshold = threshold

    def transform(self, X: List[List[float]], y: List[int]) -> Tuple[List[List[float]], List[int]]:
        new_y = []
        for i, row in enumerate(X):
            if row[self.flip_feature_idx] > self.threshold:
                new_y.append(1 - y[i]) # Invert label
            else:
                new_y.append(y[i])
        return X, new_y
