# ModelLens Formal Evaluation Protocol

1. **Preprocessing Isolation**: Fit all imputers, scalers, and encoders exclusively on `train` split.
2. **Seed Determinism**: Execute each experiment across 5 random seeds (42, 43, 44, 45, 46).
3. **Calibration Data Split**: Fit Platt, Isotonic, and Temperature scalers on the designated `calib` split.
4. **Meta-Detector Training**: Fit secondary reliability classifier $g(z_i)$ on `calib` split predictions.
5. **Statistical Significance**: Report 95% bootstrap confidence intervals and paired Wilcoxon signed-rank p-values.
