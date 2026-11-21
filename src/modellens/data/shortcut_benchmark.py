"""Specialized Shortcut Benchmark Suite with ground-truth causal feature separation."""
import math
import random
from typing import List, Tuple, Dict, Any
from .base import DatasetSplits, DatasetMetadata

def _sigmoid(z: float) -> float:
    if z < -35.0: return 0.0
    if z > 35.0: return 1.0
    return 1.0 / (1.0 + math.exp(-z))

def generate_shortcut_benchmark(n_samples: int = 1000, n_stable: int = 4, n_spurious: int = 2,
                                n_nuisance: int = 4, rho_train: float = 0.90, rho_test: float = -0.90,
                                random_seed: int = 42) -> DatasetSplits:
    """
    Generates synthetic tabular benchmark with known feature partitions:
    - Stable features (Xs): Real causal relationship with target.
    - Spurious features (Xp): Strongly correlated with target in train (rho_train),
      inverted in test (rho_test).
    - Nuisance features (Xn): Gaussian noise.
    """
    rng = random.Random(random_seed)
    n_train = int(n_samples * 0.50)
    n_val = int(n_samples * 0.15)
    n_calib = int(n_samples * 0.15)
    n_test = n_samples - (n_train + n_val + n_calib)

    def _sample_partition(n: int, rho: float) -> Tuple[List[List[float]], List[int]]:
        X, y = [], []
        weights = [1.5, -1.2, 0.9, -1.0] + [0.5] * max(0, n_stable - 4)
        for _ in range(n):
            xs = [rng.gauss(0.0, 1.0) for _ in range(n_stable)]
            logit = sum(w * f for w, f in zip(weights, xs)) + (0.4 * xs[0] * xs[1] if n_stable >= 2 else 0.0)
            prob = _sigmoid(logit)
            label = 1 if rng.random() < prob else 0
            y.append(label)

            sign = 1.0 if label == 1 else -1.0
            xp = []
            for _ in range(n_spurious):
                noise = rng.gauss(0.0, 1.0)
                xp.append(rho * sign + math.sqrt(max(0.0, 1.0 - rho**2)) * noise)

            xn = [rng.gauss(0.0, 1.0) for _ in range(n_nuisance)]
            X.append(xs + xp + xn)
        return X, y

    X_train, y_train = _sample_partition(n_train, rho_train)
    X_val, y_val = _sample_partition(n_val, rho_train)
    X_calib, y_calib = _sample_partition(n_calib, rho_train)
    X_test, y_test = _sample_partition(n_test, rho_test) # Inverted correlation

    feat_names = [f"stable_{i+1}" for i in range(n_stable)] +                  [f"spurious_{i+1}" for i in range(n_spurious)] +                  [f"nuisance_{i+1}" for i in range(n_nuisance)]

    return DatasetSplits(
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_calib=X_calib, y_calib=y_calib,
        X_test=X_test, y_test=y_test,
        feature_names=feat_names,
        metadata=DatasetMetadata("shortcut_benchmark", "Tunable shortcut reversal benchmark", len(feat_names))
    )
