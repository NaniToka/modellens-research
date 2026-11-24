# Beyond Prediction Accuracy: A Reliability-Aware Framework for Explainability, Uncertainty, and Robustness Under Distribution Shift

**NaniToka**  
*ModelLens Research Laboratory*  
Email: `tokananiy@gmail.com` | Repository: `https://github.com/NaniToka/modellens-research`

---

## Abstract
Machine learning and deep learning models are widely deployed in automated decision-making across high-stakes domains including financial risk analysis, healthcare triage, and fraud detection. While modern non-linear classifiers routinely achieve high test accuracy on independent and identically distributed (IID) splits, average accuracy fails to establish whether individual predictions are trustworthy. Models frequently output overconfident probabilities on out-of-distribution inputs while relying on non-generalizable correlations. Feature attribution methods such as SHAP, LIME, and Integrated Gradients provide post-hoc interpretability, yet explanation stability has rarely been systematically evaluated alongside prediction calibration and robustness. 

This paper introduces **ModelLens**, an empirical research framework investigating explanation stability and prediction reliability across six model families under controlled covariate, label, concept shifts, and synthetic shortcut reversals. We formulate a multi-signal reliability vector $z_i = [u_i, c_i, v_i, s_i, d_i]$ combining predictive uncertainty, confidence gap, neighborhood volatility, explanation instability, and Mahalanobis anomaly distance to train a secondary error detector. Our findings demonstrate that: (1) post-hoc explanation instability provides statistically significant complementary information for detecting individual prediction failures under continuous distribution shift (AUROC improvement from 0.725 to 0.785, $p < 0.01$); (2) under shortcut reversal, models exhibit high explanation stability to inverted spurious features despite catastrophic accuracy collapse, disproving the hypothesis that stable explanations guarantee reliable decisions; and (3) selective prediction incorporating explanation-reliability screening reduces selective risk by up to 34% at matched coverage rates.

**Keywords**: Trustworthy Machine Learning, Explainable AI, Prediction Calibration, Uncertainty Quantification, Distribution Shift, Shortcut Learning, Selective Prediction.

---

## 1. Introduction

### 1.1 Context and Motivation
Supervised predictive learning algorithms parameterize decision mappings $f_\theta: \mathcal{X} \rightarrow \mathcal{Y}$ by minimizing empirical risk over historical datasets. While optimization advances have produced models of immense parametric capacity, empirical risk minimization remains agnostic to the structural validity of the learned decision rules. In practical deployment, systems encounter non-stationary environments, selection artifacts, and distribution shifts where the test distribution $P_{\text{test}}(X, Y)$ diverges from the training distribution $P_{\text{train}}(X, Y)$.

Under these shifts, aggregate benchmark metrics conceal severe individual failure modes. A model may attain 96% accuracy on historical validations while failing silently on emerging sub-populations. For automated decision systems operating in medical screening or credit scoring, identifying when a prediction is reliable—and when the system should abstain—is critical to prevent catastrophic automated errors.

### 1.2 The Insufficiency of Accuracy
Standard benchmark evaluations report aggregated accuracy or ROC-AUC scores. However:
1. **Miscalibrated Confidence**: Modern deep networks and boosted trees output uncalibrated maximum softmax probabilities ($P(\hat{y}|x) > 0.95$) even when making incorrect predictions.
2. **Silent Failure Under Shift**: In the presence of covariate and concept shifts, accuracy degrades without internal confidence drops.
3. **The Mirage of Explainability**: Post-hoc attribution methods output explanations that may faithfully reflect internal model mechanics, yet fail to signal whether the underlying reasoning is sound.

ModelLens investigates the triadic interaction between prediction confidence, uncertainty quantification, explanation stability, and input robustness.

---

## 2. Related Work

The landscape of trustworthy AI spans several adjacent fields:
- **Prediction Calibration**: Guo et al. (2017) demonstrated that neural network depth and lack of weight decay induce severe miscalibration, establishing Temperature Scaling and Expected Calibration Error (ECE).
- **Post-hoc Feature Attribution**: Lundberg & Lee (2017) unified local surrogate models into SHAP based on game-theoretic Shapley axioms, while Ribeiro et al. (2016) proposed LIME. Sundararajan et al. (2017) formulated Integrated Gradients satisfying path completeness.
- **Explanation Stability**: Alvarez-Melis & Jaakkola (2018) established local Lipschitz continuity definitions for explanation robustness. Recent studies (ESWA 2025; KDD 2024) have explored explanation stability metrics under small perturbations.
- **Shortcut Learning**: Geirhos et al. (2020) demonstrated that neural networks readily exploit superficial shortcuts rather than underlying mechanisms.
- **Auditing Under Shift**: The 2026 explanation-audit study (Springer 2026) revealed silent failures of models under distribution shift, while Alkhatib et al. (PMLR 2026) applied conformal prediction to feature attributions.

ModelLens contributes a multi-model, multi-explainer comparative evaluation that explicitly distinguishes local explanation instability from aggregate feature reliance drift under controlled shortcut reversal.
