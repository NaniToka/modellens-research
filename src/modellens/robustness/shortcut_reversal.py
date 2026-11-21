"""Shortcut reversal perturbation engine."""
from typing import List

class ShortcutReversalEngine:
    """Inverts the sign of designated spurious features to simulate shortcut reversal."""
    def __init__(self, spurious_indices: List[int]):
        self.spurious_indices = spurious_indices

    def reverse(self, X: List[List[float]]) -> List[List[float]]:
        out = []
        for row in X:
            r = list(row)
            for idx in self.spurious_indices:
                r[idx] = -r[idx] # Invert sign
            out.append(r)
        return out
