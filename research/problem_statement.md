# 2. Problem Statement and Subproblems

## 2.1 Central Problem Statement
How can the relationship between prediction confidence, explanation stability, and input robustness be evaluated to systematically identify and diagnose unreliable Machine Learning and Deep Learning predictions under controlled distribution shifts?

## 2.2 Formal Subproblems

### Subproblem 1: Black-Box Decision Inscrutability
Complex non-linear predictors lack transparent internal mechanics. Identifying which feature interactions govern an individual decision is non-trivial and often computationally ill-posed.

### Subproblem 2: Predictive Overconfidence and Miscalibration
Predicted class probabilities $p(y|x)$ are frequently treated as epistemic confidence. In practice, models optimize for cross-entropy on IID samples, resulting in sharp uncalibrated outputs on out-of-distribution observations.

### Subproblem 3: Explanation Instability Under Perturbations
Local attribution vectors $\phi(x)$ can fluctuate drastically when an input $x$ is subjected to infinitesimal or bounded input perturbations $x + \delta$, raising doubts regarding their diagnostic fidelity.

### Subproblem 4: Distribution Shift and Silent Failure
Under covariate shift $P(X) \neq P'(X)$ and concept shift $P(Y|X) \neq P'(Y|X)$, performance drops without internal warning flags.

### Subproblem 5: Spurious Shortcut Dependence
Models latch onto simple high-frequency correlations (e.g., hospital ID in radiology, geographic code in credit scoring) rather than causal mechanisms.

### Subproblem 6: Selective Prediction Trade-offs
Deciding whether an automated agent should make a prediction or abstain requires calibrated risk-coverage thresholds that conventional confidence measures fail to maintain under shift.
