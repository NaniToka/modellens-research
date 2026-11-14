# 5. Research Scope and Delimitations

## 5.1 In-Scope Domains
1. **Supervised Classification on Structured Tabular Data**: Tabular benchmarks allow fine-grained feature manipulation, exact ground-truth synthesis, and controlled correlation tuning without high-dimensional perception artifacts.
2. **Model Architectures**:
   - Linear Baselines: Regularized Logistic Regression, Linear Support Vector Classifier.
   - Tree Ensembles: Decision Trees (CART), Random Forests, Gradient Boosted Decision Trees.
   - Deep Learning: Multi-Layer Perceptrons (MLP), Deep Ensembles, Monte Carlo Dropout.
3. **Explainability Paradigms**:
   - Cooperative Game Theoretic: KernelSHAP, LinearSHAP.
   - Local Surrogate Approximations: LIME with exponential distance kernels.
   - Gradient-Based Attributions: Integrated Gradients (path integrals via Gauss-Legendre quadrature).
   - Global Importance: Permutation Feature Importance.
4. **Reliability & Uncertainty Signals**:
   - Confidence metrics (Maximum Softmax Probability, Margin).
   - Information theoretic uncertainty (Shannon Entropy, Mutual Information).
   - Post-hoc Calibration (Platt Scaling, Isotonic Regression, Temperature Scaling).
   - Anomaly and Out-of-Distribution scoring (Mahalanobis distance).

## 5.2 Explicit Delimitations
- Unsupervised representation learning and self-supervised generative modeling are excluded.
- Computer vision pixel-level attributions and natural language token attributions are reserved for future work.
- We do not claim that feature attributions represent causal mechanisms; all attributions reflect model-internal computational dependencies.
