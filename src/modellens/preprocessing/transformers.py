"""Leakage-safe feature scalers (Standard, MinMax, Robust) and imputers."""
import math
from typing import List, Optional


def _median(vals: List[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


class StandardScaler:
    """Standardizes features by removing the mean and scaling to unit variance."""

    def __init__(self):
        self.means: Optional[List[float]] = None
        self.stds: Optional[List[float]] = None

    def fit(self, X: List[List[float]]):
        n_samples = len(X)
        n_features = len(X[0])
        self.means = [0.0] * n_features
        self.stds = [1.0] * n_features

        for j in range(n_features):
            col = [X[i][j] for i in range(n_samples)]
            m = sum(col) / n_samples
            var = sum((x - m) ** 2 for x in col) / max(1, n_samples - 1)
            std = math.sqrt(var)
            self.means[j] = m
            self.stds[j] = std if std > 1e-8 else 1.0
        return self

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        assert self.means is not None and self.stds is not None, "StandardScaler must be fitted first."
        return [[(val - m) / s for val, m, s in zip(row, self.means, self.stds)] for row in X]

    def fit_transform(self, X: List[List[float]]) -> List[List[float]]:
        return self.fit(X).transform(X)


class MinMaxScaler:
    """Transforms features by scaling each feature to [0, 1]."""

    def __init__(self):
        self.mins: Optional[List[float]] = None
        self.maxs: Optional[List[float]] = None

    def fit(self, X: List[List[float]]):
        n_samples = len(X)
        n_features = len(X[0])
        self.mins = [min(X[i][j] for i in range(n_samples)) for j in range(n_features)]
        self.maxs = [max(X[i][j] for i in range(n_samples)) for j in range(n_features)]
        return self

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        assert self.mins is not None and self.maxs is not None, "MinMaxScaler must be fitted first."
        out = []
        for row in X:
            transformed_row = []
            for val, mn, mx in zip(row, self.mins, self.maxs):
                rng = mx - mn
                transformed_row.append((val - mn) / rng if rng > 1e-8 else 0.5)
            out.append(transformed_row)
        return out

    def fit_transform(self, X: List[List[float]]) -> List[List[float]]:
        return self.fit(X).transform(X)


class RobustScaler:
    """Scales features using median and interquartile range (IQR), robust to extreme outliers."""

    def __init__(self):
        self.medians: Optional[List[float]] = None
        self.iqrs: Optional[List[float]] = None

    def fit(self, X: List[List[float]]):
        n_samples = len(X)
        n_features = len(X[0])
        self.medians = []
        self.iqrs = []
        for j in range(n_features):
            col = sorted(X[i][j] for i in range(n_samples))
            med = _median(col)
            q25 = col[int(0.25 * (n_samples - 1))]
            q75 = col[int(0.75 * (n_samples - 1))]
            iqr = q75 - q25
            self.medians.append(med)
            self.iqrs.append(iqr if iqr > 1e-8 else 1.0)
        return self

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        assert self.medians is not None and self.iqrs is not None, "RobustScaler must be fitted first."
        return [[(val - m) / s for val, m, s in zip(row, self.medians, self.iqrs)] for row in X]

    def fit_transform(self, X: List[List[float]]) -> List[List[float]]:
        return self.fit(X).transform(X)


class SimpleImputer:
    """Imputes missing values (NaN or None) with feature mean or median."""

    def __init__(self, strategy: str = "mean"):
        self.strategy = strategy
        self.fill_values: Optional[List[float]] = None

    def fit(self, X: List[List[Optional[float]]]):
        n_samples = len(X)
        n_features = len(X[0])
        self.fill_values = []
        for j in range(n_features):
            vals = [X[i][j] for i in range(n_samples) if X[i][j] is not None and not math.isnan(X[i][j])]
            if not vals:
                self.fill_values.append(0.0)
            elif self.strategy == "median":
                self.fill_values.append(_median(vals))
            else:
                self.fill_values.append(sum(vals) / len(vals))
        return self

    def transform(self, X: List[List[Optional[float]]]) -> List[List[float]]:
        assert self.fill_values is not None, "SimpleImputer must be fitted first."
        out = []
        for row in X:
            out_row = []
            for val, fill in zip(row, self.fill_values):
                if val is None or math.isnan(val):
                    out_row.append(fill)
                else:
                    out_row.append(float(val))
            out.append(out_row)
        return out

    def fit_transform(self, X: List[List[Optional[float]]]) -> List[List[float]]:
        return self.fit(X).transform(X)
