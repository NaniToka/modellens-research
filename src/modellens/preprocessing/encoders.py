"""Categorical feature encoders: One-Hot, Ordinal, and Smoothed Target Encoders."""
from typing import List, Dict, Any, Optional


class OneHotEncoder:
    """Encodes categorical strings/ints into one-hot binary vectors safely handling unseen categories."""

    def __init__(self, handle_unknown: str = "ignore"):
        self.handle_unknown = handle_unknown
        self.categories: Dict[int, List[Any]] = {}
        self.is_fitted = False

    def fit(self, X: List[List[Any]]):
        if not X:
            return self
        n_features = len(X[0])
        self.categories = {}
        for j in range(n_features):
            unique_cats = sorted(list(set(row[j] for row in X)), key=lambda v: str(v))
            self.categories[j] = unique_cats
        self.is_fitted = True
        return self

    def transform(self, X: List[List[Any]]) -> List[List[float]]:
        assert self.is_fitted, "OneHotEncoder must be fitted before transform()."
        out: List[List[float]] = []
        for row in X:
            encoded_row: List[float] = []
            for j, val in enumerate(row):
                cats = self.categories.get(j, [])
                if self.handle_unknown == "error" and val not in cats:
                    raise ValueError(f"Unseen category '{val}' in column {j}.")
                for cat in cats:
                    encoded_row.append(1.0 if val == cat else 0.0)
            out.append(encoded_row)
        return out

    def fit_transform(self, X: List[List[Any]]) -> List[List[float]]:
        return self.fit(X).transform(X)


class OrdinalEncoder:
    """Maps categorical values to integer indices with unknown fallback value."""

    def __init__(self, unknown_value: float = -1.0):
        self.unknown_value = unknown_value
        self.mapping: Dict[int, Dict[Any, float]] = {}
        self.is_fitted = False

    def fit(self, X: List[List[Any]]):
        if not X:
            return self
        n_features = len(X[0])
        self.mapping = {}
        for j in range(n_features):
            cats = sorted(list(set(row[j] for row in X)), key=lambda v: str(v))
            self.mapping[j] = {cat: float(idx) for idx, cat in enumerate(cats)}
        self.is_fitted = True
        return self

    def transform(self, X: List[List[Any]]) -> List[List[float]]:
        assert self.is_fitted, "OrdinalEncoder must be fitted before transform()."
        return [
            [self.mapping[j].get(val, self.unknown_value) for j, val in enumerate(row)]
            for row in X
        ]

    def fit_transform(self, X: List[List[Any]]) -> List[List[float]]:
        return self.fit(X).transform(X)


class TargetEncoder:
    """Smoothed target encoder regularizing rare category priors toward global base rate."""

    def __init__(self, smoothing: float = 10.0):
        self.smoothing = smoothing
        self.global_mean: float = 0.5
        self.encodings: Dict[int, Dict[Any, float]] = {}
        self.is_fitted = False

    def fit(self, X: List[List[Any]], y: List[int]):
        if not X:
            return self
        n = len(y)
        self.global_mean = sum(y) / float(n)
        n_features = len(X[0])
        self.encodings = {}

        for j in range(n_features):
            counts: Dict[Any, int] = {}
            pos_sums: Dict[Any, float] = {}
            for row, label in zip(X, y):
                cat = row[j]
                counts[cat] = counts.get(cat, 0) + 1
                pos_sums[cat] = pos_sums.get(cat, 0.0) + float(label)
            col_map: Dict[Any, float] = {}
            for cat, cnt in counts.items():
                cat_mean = pos_sums[cat] / float(cnt)
                weight = cnt / (cnt + self.smoothing)
                col_map[cat] = weight * cat_mean + (1.0 - weight) * self.global_mean
            self.encodings[j] = col_map
        self.is_fitted = True
        return self

    def transform(self, X: List[List[Any]]) -> List[List[float]]:
        assert self.is_fitted, "TargetEncoder must be fitted before transform()."
        return [
            [self.encodings[j].get(val, self.global_mean) for j, val in enumerate(row)]
            for row in X
        ]

    def fit_transform(self, X: List[List[Any]], y: List[int]) -> List[List[float]]:
        return self.fit(X, y).transform(X)
