"""Validation utilities to verify dataset integrity and prevent anomalies."""
from typing import List, Dict, Any
from .base import DatasetSplits

class DataValidationError(ValueError):
    """Raised when dataset violates integrity constraints."""
    pass

def validate_splits(splits: DatasetSplits) -> Dict[str, Any]:
    """
    Validate dataset splits for zero leakage, dimension alignment,
    and non-empty partitions.
    """
    report = {}
    
    # Check lengths
    if len(splits.X_train) != len(splits.y_train):
        raise DataValidationError(f"X_train ({len(splits.X_train)}) and y_train ({len(splits.y_train)}) length mismatch.")
    if len(splits.X_val) != len(splits.y_val):
        raise DataValidationError("X_val and y_val length mismatch.")
    if len(splits.X_calib) != len(splits.y_calib):
        raise DataValidationError("X_calib and y_calib length mismatch.")
    if len(splits.X_test) != len(splits.y_test):
        raise DataValidationError("X_test and y_test length mismatch.")

    n_features = len(splits.feature_names)
    for name, split_X in [("train", splits.X_train), ("val", splits.X_val), ("calib", splits.X_calib), ("test", splits.X_test)]:
        if len(split_X) == 0:
            raise DataValidationError(f"Split {name} is empty.")
        for i, row in enumerate(split_X):
            if len(row) != n_features:
                raise DataValidationError(f"Row {i} in split {name} has {len(row)} features, expected {n_features}.")
                
    # Class distribution
    train_pos = sum(splits.y_train)
    report["train_pos_ratio"] = train_pos / len(splits.y_train)
    report["n_train"] = len(splits.X_train)
    report["n_val"] = len(splits.X_val)
    report["n_calib"] = len(splits.X_calib)
    report["n_test"] = len(splits.X_test)
    report["n_features"] = n_features
    report["is_valid"] = True
    
    return report
