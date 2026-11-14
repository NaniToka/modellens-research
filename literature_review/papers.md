# Annotated Literature Review

### 1. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
- **Contribution**: Unifies LIME, DeepLIFT, and Shapley values into SHAP framework based on game theory axioms (Efficiency, Symmetry, Dummy, Additivity).
- **Relevance**: Core attribution foundation for ModelLens. Highlights computational challenge of exact Shapley values.

### 2. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.
- **Contribution**: Demonstrates that modern neural networks are poorly calibrated due to depth, width, and weight decay; proposes Temperature Scaling.
- **Relevance**: Foundation for our calibration benchmarking and ECE metrics.

### 3. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
- **Contribution**: Introduces LIME, fitting interpretable sparse linear models to local perturbations.
- **Relevance**: Comparison explainer against SHAP.

### 4. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
- **Contribution**: Formulates Integrated Gradients satisfying Completeness and Implementation Invariance.
- **Relevance**: Primary attribution method for differentiable PyTorch models in ModelLens.

### 5. Alvarez-Melis, D., & Jaakkola, T. S. (2018). Towards Robust Interpretability with Self-Explaining Neural Networks. NeurIPS.
- **Contribution**: Formalizes local Lipschitz continuity as an explanation stability criterion.
- **Relevance**: Theoretical grounding for our rank correlation and Euclidean distance stability metrics.

### 6. Geirhos, R., et al. (2020). Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence.
- **Contribution**: Reviews how deep models learn non-generalizable statistical shortcuts.
- **Relevance**: Motivates our synthetic shortcut reversal benchmark.
