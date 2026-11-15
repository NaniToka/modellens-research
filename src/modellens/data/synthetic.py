"""Synthetic benchmark dataset generator with controlled stable, spurious, and nuisance features."""
import math
import random
from typing import List, Tuple
from .base import BaseDataset, DatasetSplits, DatasetMetadata
from .registry import register_dataset

def _sigmoid(x: float) -> float:
    if x < -40.0:
        return 0.0
    if x > 40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))

@register_dataset("synthetic_shortcut")
class SyntheticShortcutDataset(BaseDataset):
    """
    Synthetic benchmark generator constructing features in three distinct groups:
    - Stable features (Xs): True causal proxies with invariant conditional relationship P(Y|Xs).
    - Spurious features (Xp): Strongly correlated with target in train (rho_train),
      but flipped or decorrelated in evaluation (rho_test).
    - Nuisance features (Xn): Pure Gaussian noise uninformative of the target.
    """
    
    def __init__(self, n_samples: int = 1200, n_stable: int = 4, n_spurious: int = 2,
                 n_nuisance: int = 4, train_spurious_corr: float = 0.90,
                 test_spurious_corr: float = -0.90, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples
        self.n_stable = n_stable
        self.n_spurious = n_spurious
        self.n_nuisance = n_nuisance
        self.train_spurious_corr = train_spurious_corr
        self.test_spurious_corr = test_spurious_corr

    def _generate_partition(self, n: int, spurious_corr: float, rng: random.Random) -> Tuple[List[List[float]], List[int]]:
        X: List[List[float]] = []
        y: List[int] = []
        
        # Fixed stable weights
        stable_weights = [1.2, -0.9, 0.8, -1.1] + [0.5] * max(0, self.n_stable - 4)
        
        for _ in range(n):
            # 1. Stable features (Gaussian)
            xs = [rng.gauss(0.0, 1.0) for _ in range(self.n_stable)]
            
            # Non-linear logit
            linear_term = sum(w * f for w, f in zip(stable_weights, xs))
            nonlinear_term = 0.5 * xs[0] * xs[1] if self.n_stable >= 2 else 0.0
            prob = _sigmoid(linear_term + nonlinear_term)
            label = 1 if rng.random() < prob else 0
            y.append(label)
            
            # 2. Spurious features: correlated with label
            # label in {-1, 1}
            label_sign = 1.0 if label == 1 else -1.0
            xp = []
            for _ in range(self.n_spurious):
                noise = rng.gauss(0.0, 1.0)
                # target correlation with label_sign
                val = spurious_corr * label_sign + math.sqrt(max(0.0, 1.0 - spurious_corr**2)) * noise
                xp.append(val)
                
            # 3. Nuisance features: uncorrelated noise
            xn = [rng.gauss(0.0, 1.0) for _ in range(self.n_nuisance)]
            
            X.append(xs + xp + xn)
            
        return X, y

    def load(self) -> DatasetSplits:
        rng = random.Random(self.random_seed)
        n_train = int(self.n_samples * 0.50)
        n_val = int(self.n_samples * 0.15)
        n_calib = int(self.n_samples * 0.15)
        n_test = self.n_samples - (n_train + n_val + n_calib)
        
        X_train, y_train = self._generate_partition(n_train, self.train_spurious_corr, rng)
        X_val, y_val = self._generate_partition(n_val, self.train_spurious_corr, rng)
        X_calib, y_calib = self._generate_partition(n_calib, self.train_spurious_corr, rng)
        # Test partition with shifted spurious correlation
        X_test, y_test = self._generate_partition(n_test, self.test_spurious_corr, rng)
        
        feature_names = (
            [f"stable_{i+1}" for i in range(self.n_stable)] +
            [f"spurious_{i+1}" for i in range(self.n_spurious)] +
            [f"nuisance_{i+1}" for i in range(self.n_nuisance)]
        )
        
        metadata = DatasetMetadata(
            name="synthetic_shortcut",
            description="Synthetic benchmark with stable, spurious, and nuisance partitions",
            n_features=len(feature_names),
            n_classes=2,
            feature_names=feature_names,
            feature_types={name: "continuous" for name in feature_names}
        )
        
        return DatasetSplits(
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_calib=X_calib, y_calib=y_calib,
            X_test=X_test, y_test=y_test,
            feature_names=feature_names,
            metadata=metadata
        )
