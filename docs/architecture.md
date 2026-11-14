# ModelLens Architecture Specification

```
                ┌───────────────────────────────────────┐
                │          Dataset Management           │
                │ (Synthetic, Fraud, Credit, Student)   │
                └──────────────────┬────────────────────┘
                                   │
                                   ▼
                ┌───────────────────────────────────────┐
                │      Leakage-Safe Preprocessing       │
                │  (Train / Val / Calib / Test Splits)  │
                └──────────────────┬────────────────────┘
                                   │
               ┌───────────────────┴───────────────────┐
               ▼                                       ▼
┌─────────────────────────────┐         ┌─────────────────────────────┐
│   Predictive Model Suite    │         │    Explainability Suite     │
│ (LogReg, CART, RF, GBDT,    │         │ (SHAP, LIME, Integrated     │
│  MLP, Deep Ensemble, MCDO)  │         │  Gradients, Permutation)    │
└──────────────┬──────────────┘         └──────────────┬──────────────┘
               │                                       │
               │   Predictions, Softmax, Logits        │   Attribution Vectors
               └───────────────────┬───────────────────┘
                                   ▼
                ┌───────────────────────────────────────┐
                │     Reliability Analysis Engine       │
                │ ───────────────────────────────────── │
                │ 1. Confidence & Calibration (ECE)     │
                │ 2. Predictive Uncertainty (Entropy)   │
                │ 3. Explanation Stability (Spearman)   │
                │ 4. Anomaly Scoring (Mahalanobis)      │
                │ 5. Secondary Reliability Classifier   │
                └──────────────────┬────────────────────┘
                                   ▼
                ┌───────────────────────────────────────┐
                │     Selective Prediction & Audits     │
                │ (Coverage-Risk Curves, Silent Errors) │
                └───────────────────────────────────────┘
```
