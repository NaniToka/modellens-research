"""Categorical feature encoders."""
from typing import List, Dict

class OneHotEncoder:
    """Encodes categorical strings/ints into one-hot binary vectors."""
    def __init__(self):
        self.categories: Dict[int, List[Any]] = {}

    def fit(self, X: List[List[Any]]):
        n_features = len(X[0])
        for j in range(n_features):
            unique_cats = sorted(list(set(row[j] for row in X)))
            self.categories[j] = unique_cats
        return self

    def transform(self, X: List[List[Any]]) -> List[List[float]]:
        out = []
        for row in X:
            encoded_row: List[float] = []
            for j, val in enumerate(row):
                for cat in self.categories[j]:
                    encoded_row.append(1.0 if val == cat else 0.0)
            out.append(encoded_row)
        return out
