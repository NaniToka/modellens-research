# 3. Research Questions

ModelLens investigates the following formal research questions:

- **RQ1 (Prediction Reliability)**: How accurately do conventional confidence estimates represent the actual correctness of individual predictions across different model families (linear, tree ensembles, MLPs)?
- **RQ2 (Explanation Stability)**: How sensitive are local feature attributions (SHAP, LIME, Integrated Gradients) to controlled input perturbations across feature types?
- **RQ3 (Distribution Shift Dynamics)**: How do model accuracy, probability calibration (ECE, Brier Score), and feature attribution drift behave under systematic covariate, label, and concept shifts?
- **RQ4 (Model Family Invariance)**: Do tree-based models (Random Forest, Gradient Boosting) and deep neural architectures (MLP, Ensembles) exhibit distinct stability-reliability coupling characteristics?
- **RQ5 (Complementary Monitoring Value)**: Can explanation-derived stability features provide statistically significant predictive information about model error beyond confidence alone?
- **RQ6 (Selective Prediction Efficacy)**: Does augmenting selective prediction abstention rules with explanation stability metrics reduce selective risk compared to confidence-only baselines?
- **RQ7 (Diagnostic Utility Under Shortcut Reversal)**: Can explanation-based audits expose when a confident model is failing due to reversed spurious correlations?
