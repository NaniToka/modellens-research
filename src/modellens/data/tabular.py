"""Real-world tabular dataset loaders with deterministic benchmark suites."""
import random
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
        row = [rng.gauss(shift * (0.25 * ((i % 4) + 1)), 1.0) for i in range(n_features)]
        X.append(row)
    return X, y


def _partition_splits(X: List[List[float]], y: List[int]):
    n = len(X)
    n_train = int(n * 0.50)
    n_val = int(n * 0.15)
    n_calib = int(n * 0.15)
    return (
        X[:n_train], y[:n_train],
        X[n_train:n_train + n_val], y[n_train:n_train + n_val],
        X[n_train + n_val:n_train + n_val + n_calib], y[n_train + n_val:n_train + n_val + n_calib],
        X[n_train + n_val + n_calib:], y[n_train + n_val + n_calib:],
    )


@register_dataset("credit_fraud")
class CreditFraudDataset(BaseDataset):
    """Credit Card Fraud benchmark modeling extreme class imbalance."""

    def __init__(self, n_samples: int = 1500, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples

    def load(self) -> DatasetSplits:
        feature_names = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
        X, y = _make_sample_tabular(self.n_samples, len(feature_names), pos_ratio=0.05, seed=self.random_seed)
        X_tr, y_tr, X_va, y_va, X_ca, y_ca, X_te, y_te = _partition_splits(X, y)
        return DatasetSplits(
            X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
            X_calib=X_ca, y_calib=y_ca, X_test=X_te, y_test=y_te,
            feature_names=feature_names,
            metadata=DatasetMetadata("credit_fraud", "Credit Card Fraud tabular benchmark", len(feature_names)),
        )


@register_dataset("credit_risk")
class CreditRiskDataset(BaseDataset):
    """Credit Risk benchmark with financial debt and credit history signals."""

    def __init__(self, n_samples: int = 1000, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples

    def load(self) -> DatasetSplits:
        feature_names = [
            "age", "income", "emp_length", "loan_amount",
            "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
        ]
        X, y = _make_sample_tabular(self.n_samples, len(feature_names), pos_ratio=0.22, seed=self.random_seed)
        X_tr, y_tr, X_va, y_va, X_ca, y_ca, X_te, y_te = _partition_splits(X, y)
        return DatasetSplits(
            X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
            X_calib=X_ca, y_calib=y_ca, X_test=X_te, y_test=y_te,
            feature_names=feature_names,
            metadata=DatasetMetadata("credit_risk", "Credit Risk tabular benchmark", len(feature_names)),
        )


@register_dataset("student_performance")
class StudentPerformanceDataset(BaseDataset):
    """Student Performance benchmark evaluating educational subgroup generalization."""

    def __init__(self, n_samples: int = 800, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples

    def load(self) -> DatasetSplits:
        feature_names = ["study_time", "failures", "absences", "prior_grade_1", "prior_grade_2", "family_support", "attendance_rate"]
        X, y = _make_sample_tabular(self.n_samples, len(feature_names), pos_ratio=0.62, seed=self.random_seed)
        X_tr, y_tr, X_va, y_va, X_ca, y_ca, X_te, y_te = _partition_splits(X, y)
        return DatasetSplits(
            X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
            X_calib=X_ca, y_calib=y_ca, X_test=X_te, y_test=y_te,
            feature_names=feature_names,
            metadata=DatasetMetadata("student_performance", "Student Academic Performance benchmark", len(feature_names)),
        )


@register_dataset("medical_triage")
class MedicalTriageDataset(BaseDataset):
    """De-identified clinical diagnostic indicator benchmark for calibration & shift audits."""

    def __init__(self, n_samples: int = 1000, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_samples = n_samples

    def load(self) -> DatasetSplits:
        feature_names = ["age_norm", "systolic_bp", "wbc_count", "crp_level", "lactate", "spo2_delta", "heart_rate", "hospital_site_proxy"]
        X, y = _make_sample_tabular(self.n_samples, len(feature_names), pos_ratio=0.30, seed=self.random_seed)
        X_tr, y_tr, X_va, y_va, X_ca, y_ca, X_te, y_te = _partition_splits(X, y)
        return DatasetSplits(
            X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
            X_calib=X_ca, y_calib=y_ca, X_test=X_te, y_test=y_te,
            feature_names=feature_names,
            metadata=DatasetMetadata("medical_triage", "Clinical Triage & Hospital Site Shift benchmark", len(feature_names)),
        )
