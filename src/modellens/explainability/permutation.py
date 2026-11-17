"""Permutation Feature Importance explainer."""
import random
from typing import List, Dict, Optional

class PermutationImportance:
    """Evaluates the increase in prediction error after randomly shuffling feature values."""
    def __init__(self, model, n_repeats: int = 5, random_seed: int = 42):
        self.model = model
        self.n_repeats = n_repeats
        self.random_seed = random_seed

    def _calc_loss(self, X: List[List[float]], y: List[int]) -> float:
        preds = self.model.predict(X)
        errs = sum(1 for p, label in zip(preds, y) if p != label)
        return errs / max(1, len(y))

    def compute(self, X: List[List[float]], y: List[int], feature_names: Optional[List[str]] = None) -> Dict[str, float]:
        n_samples = len(X)
        n_features = len(X[0])
        names = feature_names or [f"feature_{i+1}" for i in range(n_features)]
        
        base_loss = self._calc_loss(X, y)
        importances: Dict[str, float] = {}
        rng = random.Random(self.random_seed)

        for j in range(n_features):
            repeat_scores = []
            for r in range(self.n_repeats):
                # Copy and shuffle column j
                shuffled_col = [X[i][j] for i in range(n_samples)]
                rng.shuffle(shuffled_col)
                
                X_permuted = []
                for i in range(n_samples):
                    row_copy = list(X[i])
                    row_copy[j] = shuffled_col[i]
                    X_permuted.append(row_copy)
                    
                perm_loss = self._calc_loss(X_permuted, y)
                repeat_scores.append(perm_loss - base_loss)
            importances[names[j]] = sum(repeat_scores) / self.n_repeats

        return importances
