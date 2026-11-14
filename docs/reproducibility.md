# Reproducibility Protocols

To ensure strict empirical reproducibility:
1. **Deterministic Random Seeds**: All random number generators across Python `random`, NumPy, and PyTorch are initialized with explicit seeds (default: 42).
2. **Leakage Elimination**: Preprocessing scalers, encoders, and calibrators are fitted exclusively on the designated `train` split and transformed across `val`, `calib`, and `test` splits.
3. **Partition Isolation**: The secondary reliability classifier is trained on predictions from the `calib` split and evaluated on the untouched `test` split.
4. **Environment Specification**: Python 3.10+ execution with fully pinned dependency declarations.
