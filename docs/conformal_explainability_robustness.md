# Conformal Uncertainty, Explainability Stability & Robustness Foundations

This reference summarizes the exact mathematical formulations implemented across ModelLens `calibration/`, `uncertainty/`, `explainability/`, `reliability/`, and `robustness/`.

---

## 1. Distribution-Free Conformal Prediction (`uncertainty/conformal.py`)

Given an exchangeable calibration split $\{(X_i, Y_i)\}_{i=1}^n$ held out from training and miscoverage tolerance $\alpha \in (0, 1)$, ModelLens computes the finite-sample quantile $\hat{q}$ at level $\lceil (n + 1)(1 - \alpha) \rceil / n$ so prediction sets satisfy:

$$\mathbb{P}(Y_{\text{test}} \in C_\alpha(X_{\text{test}})) \ge 1 - \alpha$$

- **`SplitConformalClassifier`**: Non-conformity score $s(x, y) = 1 - \hat{p}(y \mid x)$.
- **`AdaptivePredictionSetsClassifier` (APS)**: Accumulates sorted class probability mass in descending order until cumulative mass $\ge \hat{q}$ (with optional deterministic or uniform-randomized thresholding), adapting set size dynamically to uncertain boundaries.
- **`MondrianConformalClassifier`**: Calibrates separate quantiles $\hat{q}_y$ per class label $y$, providing class-conditional coverage essential for imbalanced datasets (e.g., `credit_fraud` positive ratio 0.05).
- **`ConformalAbstentionGate` (`reliability/conformal_abstention.py`)**: Escalates predictions for human review whenever $|C_\alpha(x)| > 1$, $|C_\alpha(x)| = 0$ (OOD ambiguity), **or** local explanation Spearman stability $\rho(x) < \rho_{\text{min}}$.

---

## 2. Explainability, Stability, Consensus & Recourse

### Exact & Surrogate Attribution (`explainability/`)
- **`LinearSHAPExplainer`**: Analytical Shapley decomposition $\phi_j(x) = w_j (x_j - \mathbb{E}[X_j])$ for linear weights.
- **`TreeSHAPExplainer`**: Path-dependent conditional Shapley expectation over active feature subsets in CART `DecisionTreeClassifier` and `RandomForestClassifier` ensembles.
- **`KernelSHAPExplainer`**: Weighted coalition linear regression sampling baseline expectations.
- **`LIMEExplainer`**: Local Gaussian neighborhood sampling with exponential kernel ridge-style weighted regression.
- **`IntegratedGradientsExplainer`**: Riemann path integral approximation $\text{IG}_j(x) = (x_j - x'_j) \frac{1}{m} \sum_{k=1}^m \frac{\partial f}{\partial x_j}(x' + \frac{k}{m}(x - x'))$.

### Attribution Reliability & Agreement
- **Rank & Vector Stability (`stability/`)**: Evaluates tie-aware Spearman rank correlation, Kendall $\tau$, Top-$k$ feature overlap, and cosine distance under bounded perturbations $\mathcal{N}(0, \sigma^2 I)$.
- **`LocalLipschitzEstimator`**: Approximates local explanation smoothness $\hat{L}(x) = \max_{x' \in B_\epsilon(x)} \frac{\|\phi(x) - \phi(x')\|_2}{\|x - x'\|_2}$.
- **`MultiExplainerConsensus`**: Builds pairwise off-diagonal correlation and overlap matrices across diverse attribution mechanisms evaluating the same prediction.
- **`CounterfactualGenerator`**: Solves bounded coordinate + stochastic perturbation search minimizing prediction target gap plus $\lambda_1 \|\delta\|_1 + \lambda_2 \|\delta\|_2^2$ while strictly honoring user-locked `immutable_indices`.

---

## 3. Drift Monitoring, OOD & Adversarial Stress Testing (`robustness/`)

- **`DriftMonitor`**: Computes feature-wise **Population Stability Index (PSI)** (`>= 0.10` Moderate, `>= 0.25` Critical), exact empirical **Two-Sample Kolmogorov-Smirnov $D_{n,m}$**, **1D Wasserstein-1 (Earth Mover's)** quantile distance, and bounded **Jensen-Shannon Divergence (JSD)**.
- **Out-of-Distribution (OOD) Detectors (`ood_detectors.py`)**:
  - `FullCovarianceMahalanobisOOD`: Regularized shrinkage covariance inversion via Gauss-Jordan elimination ($\lambda = 0.1$).
  - `EnergyOODDetector`: Free-energy scoring $E(x) = -T \log \sum_c \exp(f_c(x)/T)$ computed over raw/log-odds logits (`predict_logits` when exposed by `MLPClassifier`, weights/bias on linear models, or inverse log-odds).
  - `KNNOODDetector`: Non-parametric $k$-nearest neighbor Euclidean density distance.
  - Evaluated via `AUROC`, `AUPRC`, and `FPR@95TPR`.
- **`TabularAdversarialAuditor`**: Estimates per-coordinate finite-difference loss gradients $-\nabla_x \log P(y \mid x)$ under $L_\infty$ budget $\epsilon$ (Tabular FGSM) and quantifies Attack Success Rate alongside attribution cosine drift.
