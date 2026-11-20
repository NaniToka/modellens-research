"""Feature corruption via missingness and dropout masks."""
import random
from typing import List

class FeatureMaskingCorruption:
    """Randomly replaces features with zero or baseline at rate p_mask."""
    def __init__(self, mask_rate: float = 0.2, replacement_val: float = 0.0, random_seed: int = 42):
        self.mask_rate = mask_rate
        self.replacement_val = replacement_val
        self.random_seed = random_seed

    def corrupt(self, X: List[List[float]]) -> List[List[float]]:
        rng = random.Random(self.random_seed)
        out = []
        for row in X:
            corrupted_row = [
                self.replacement_val if rng.random() < self.mask_rate else val
                for val in row
            ]
            out.append(corrupted_row)
        return out
