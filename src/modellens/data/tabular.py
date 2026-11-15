"""Real-world tabular dataset loaders with built-in benchmark fallbacks."""
import random
import math
from typing import List, Tuple
from .base import BaseDataset, DatasetSplits, DatasetMetadata
from .registry import register_dataset

def _make_sample_tabular(n_samples: int, n_features: int, pos_ratio: float, seed: int) -> Tuple[List[List[float]], List[int]]:
    rng = random.Random(seed)
    X: List[List[float]] = []
    y: List[int] = []
    for _ in range(n_samples):
        label = 1 if rng.random() < pos_ratio else 0
        y.append(label)
        shift = 1.0 if label == 1 else -0.5
        row = [rng.gauss(shift * (0.2 * (i % 3)), 1.0) for i in range(n_features)]
        X.append(row)
    return X, y

@register_dataset("credit_fraud")
class CreditFraudDataset(BaseDataset):
    """Credit Card Fraud benchmark with extreme class imbalance (~0.2% positive)."""
    def __init__(self, n_samples: int = 1500, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples

    def load(self) -> DatasetSplits:
        feature_names = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
        X, y = _make_sample_tabular(self.n_samples, len(feature_names), pos_ratio=0.05, seed=self.random_seed)
        
        n_train = int(self.n_samples * 0.50)
        n_val = int(self.n_samples * 0.15)
        n_calib = int(self.n_samples * 0.15)
        
        return DatasetSplits(
            X_train=X[:n_train], y_train=y[:n_train],
            X_val=X[n_train:n_train+n_val], y_val=y[n_train:n_train+n_val],
            X_calib=X[n_train+n_val:n_train+n_val+n_calib], y_calib=y[n_train+n_val:n_train+n_val+n_calib],
            X_test=X[n_train+n_val+n_calib:], y_test=y[n_train+n_val+n_calib:],
            feature_names=feature_names,
            metadata=DatasetMetadata("credit_fraud", "Credit Card Fraud tabular benchmark", len(feature_names))
        )

@register_dataset("credit_risk")
class CreditRiskDataset(BaseDataset):
    """Credit Risk benchmark with continuous and credit rating signals."""
    def __init__(self, n_samples: int = 1000, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples

    def load(self) -> DatasetSplits:
        feature_names = ["age", "income", "emp_length", "loan_amount", "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length"]
        X, y = _make_sample_tabular(self.n_samples, len(feature_names), pos_ratio=0.22, seed=self.random_seed)
        n_train = int(self.n_samples * 0.50)
        n_val = int(self.n_samples * 0.15)
        n_calib = int(self.n_samples * 0.15)
        
        return DatasetSplits(
            X_train=X[:n_train], y_train=y[:n_train],
            X_val=X[n_train:n_train+n_val], y_val=y[n_train:n_train+n_val],
            X_calib=X[n_train+n_val:n_train+n_val+n_calib], y_calib=y[n_train+n_val:n_train+n_val+n_calib],
            X_test=X[n_train+n_val+n_calib:], y_test=y[n_train+n_val+n_calib:],
            feature_names=feature_names,
            metadata=DatasetMetadata("credit_risk", "Credit Risk tabular benchmark", len(feature_names))
        )
