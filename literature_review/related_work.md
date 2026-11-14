# Comparative Related Work Analysis

The intersection of Explainable AI (XAI), Uncertainty Quantification (UQ), and Out-of-Distribution Robustness has garnered increasing attention. We systematically compare existing state-of-the-art frameworks against ModelLens along eight research dimensions:

1. **Architecture Diversity**: Evaluating tree ensembles alongside deep networks.
2. **Multi-Explainer Coverage**: Combining SHAP, LIME, Integrated Gradients, and Permutation.
3. **Formal Stability Metrics**: Measuring rank correlation (Spearman/Kendall) and cosine similarity under perturbation.
4. **Post-Hoc Calibration**: Integrating Platt, Isotonic, and Temperature scaling.
5. **Distribution Shift Scenarios**: Testing covariate, label, and concept shifts.
6. **Controlled Shortcut Reversal**: Designing controlled inverted spurious correlation experiments.
7. **Pointwise Error Classification**: Training secondary meta-detectors to identify individual incorrect predictions.
8. **Selective Prediction Analysis**: Evaluating risk-coverage trade-offs with rejection thresholds.

ModelLens is uniquely designed to integrate all eight dimensions into an empirical, reproducible testbed.
