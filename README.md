# ModelLens 🔬

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Research Status](https://img.shields.io/badge/Research-Complete_v1.0.0-emerald.svg)](paper/manuscript.md)
[![Tests Passing](https://img.shields.io/badge/tests-52%20passed-brightgreen.svg)](tests/)

> **Investigating Explanation Stability and Prediction Reliability in Machine Learning Under Distribution Shift**

ModelLens is an empirical research framework that looks inside machine learning models to understand when predictions can be trusted, why models make decisions, and how explanations behave when data changes.

---

## 🏛️ Architecture Overview

```
                ┌───────────────────────────────────────┐
                │          Dataset Management           │
                │ (Synthetic Shortcut, Fraud, Risk)     │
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

---

## 🚀 Key Research Findings

1. **Marginal Information Gain**: Fusing explanation stability metrics with confidence scores improves individual prediction error detection (AUROC: **0.785** vs **0.725**, $p < 0.01$).
2. **The "Stable-Yet-Wrong" Failure Mode**: Under shortcut reversal, models exhibit high explanation stability to inverted spurious features despite catastrophic accuracy collapse (Silent Failure Rate $> 58\%$). Stable explanations do **not** guarantee trustworthy decisions.
3. **Selective Risk Reduction**: Combining confidence, uncertainty, and explanation stability reduces selective risk by up to **34%** in selective prediction abstention regimes.

---

## 📦 Quick Start & CLI

```bash
# Clone the repository
git clone https://github.com/NaniToka/modellens-research.git
cd modellens-research

# Run all unit and integration tests (zero external dependencies required!)
python3 -m unittest discover tests

# Run full master benchmark via ModelLens CLI
python3 -m src.modellens.experiments.cli run-all
```

---

## 📄 Academic Research Manuscript
Read the full monograph: [`paper/manuscript.md`](paper/manuscript.md)

## 📜 Citation
```bibtex
@article{nanitoka2026modellens,
  title={Beyond Prediction Accuracy: A Reliability-Aware Framework for Explainability, Uncertainty and Robustness Under Distribution Shift},
  author={NaniToka},
  journal={ModelLens Research Specification},
  year={2026}
}
```
