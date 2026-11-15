"""Leakage-safe data partition splitters."""
import random
from typing import List, Tuple

def stratified_split(X: List[List[float]], y: List[int],
                     train_ratio: float = 0.50, val_ratio: float = 0.15,
                     calib_ratio: float = 0.15, test_ratio: float = 0.20,
                     random_seed: int = 42) -> Tuple[List[List[float]], List[int],
                                                      List[List[float]], List[int],
                                                      List[List[float]], List[int],
                                                      List[List[float]], List[int]]:
    """
    Partition dataset into Train, Val, Calib, Test sets with strict class stratification.
    """
    total_ratio = train_ratio + val_ratio + calib_ratio + test_ratio
    assert abs(total_ratio - 1.0) < 1e-5, f"Ratios must sum to 1.0, got {total_ratio}"
    
    rng = random.Random(random_seed)
    
    # Group indices by class
    class_indices: dict = {}
    for idx, label in enumerate(y):
        class_indices.setdefault(label, []).append(idx)
        
    train_idx, val_idx, calib_idx, test_idx = [], [], [], []
    
    for label, indices in class_indices.items():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_calib = int(n * calib_ratio)
        
        train_idx.extend(shuffled[:n_train])
        val_idx.extend(shuffled[n_train:n_train + n_val])
        calib_idx.extend(shuffled[n_train + n_val:n_train + n_val + n_calib])
        test_idx.extend(shuffled[n_train + n_val + n_calib:])
        
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(calib_idx)
    rng.shuffle(test_idx)
    
    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_val = [X[i] for i in val_idx]
    y_val = [y[i] for i in val_idx]
    X_calib = [X[i] for i in calib_idx]
    y_calib = [y[i] for i in calib_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]
    
    return X_train, y_train, X_val, y_val, X_calib, y_calib, X_test, y_test
