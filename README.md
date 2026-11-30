# ModelLens v2.0 — Enterprise AI Reliability, Calibration & Explainability Platform

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/ModelLens-v2.0.0-76b900.svg)](pyproject.toml)
[![Zero Core Dependencies](https://img.shields.io/badge/core_dependencies-zero_(pure_stdlib)-brightgreen.svg)](pyproject.toml)
[![Tests Passing](https://img.shields.io/badge/tests-76%20passed-brightgreen.svg)](tests/)
[![Research Manuscript](https://img.shields.io/badge/Research-Monograph-0369a1.svg)](paper/manuscript.md)

> **Investigating Explanation Stability, Finite-Sample Conformal Coverage, and Prediction Reliability Under Distribution Shift**

ModelLens is a **zero-dependency, full-stack Trustworthy ML research and observability platform**. It combines a pure-Python modeling, explainability, conformal prediction, and robustness verification core with **ModelLens Studio**—an interactive, WCAG-accessible web command center, threaded HTTP REST API, EU AI Act / NIST AI RMF Model Card generator, and single-file standalone dashboard (`dashboard/index.html`).

---

## Key Capabilities & v2.0 Platform Features

- **7 Model Families (Pure Stdlib Implementations)**: Logistic Regression, Linear SVC, CART Decision Trees, Random Forest, Gradient Boosting (residual CART regression), MLP Neural Network (Adam, GELU/Tanh, logits), Deep Ensembles, and Monte Carlo Dropout.
- **Post-Hoc Calibration & Distribution-Free Conformal Prediction**: Platt Scaling, Isotonic Regression (PAVA), Temperature Scaling, Split Conformal Prediction, Adaptive Prediction Sets (APS), Mondrian Class-Conditional Conformal Predictors, and Conformal Abstention Gates.
- **Multi-Explainer Attribution & Stability Suite**: Exact LinearSHAP, path-dependent TreeSHAP, KernelSHAP, LIME, Integrated Gradients, Permutation Importance, Multi-Explainer Consensus Matrix, Local Lipschitz Continuity estimation, Local Fidelity, Sparsity/Gini, and Counterfactual Algorithmic Recourse with immutability locks.
- **Distribution Shift, OOD & Adversarial Auditing**: Shortcut Reversal benchmarks ($\rho_{\text{train}} \to -\rho_{\text{test}}$), Multivariate Drift Monitor (PSI, Two-Sample KS, Wasserstein-1, JSD), Full-Covariance Shrunk Mahalanobis OOD, Energy Score, $k$-NN Density, and Tabular FGSM adversarial stress testing.
- **Fairness, Telemetry & Executive Governance**: Demographic Parity, Disparate Impact (EEOC 4/5ths rule), Equal Opportunity, Equalized Odds, Subgroup ECE calibration gap, `p50`/`p95`/`p99` Latency Profiler, JSONL Experiment Ledger, 6-pillar Trustworthiness Scorecard (`A+` to `F`), EU AI Act / NIST RMF Model Cards, and standalone HTML/Markdown Audit Reports.
- **ModelLens Enterprise Studio UI**: Accessible 7-workspace web observability studio supporting automatic system/light/dark `color-scheme` theming, scrollable tabs, sortable tables (`viewTransition` + `moveBefore`), interactive simulation sliders, diverging SHAP waterfalls, live Counterfactual Recourse, and single-file offline `file://` bundling.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                           ModelLens v2.0 Platform                            │
├─────────────────────────────┬──────────────────────────┬─────────────────────┤
│ Data & Preprocessing Domain │ Core Trust & XAI Engines │ Studio & CLI Layer  │
│ ─────────────────────────── │ ──────────────────────── │ ─────────────────── │
│ • SyntheticShortcutDataset  │ • 7 Predictive Models    │ • ThreadingHTTP API │
│ • CreditFraudDataset        │ • Split/APS/Mondrian CP  │   (/api/*)          │
│ • CreditRiskDataset         │ • TreeSHAP/KernelSHAP/   │ • 7-Tab Studio SPA  │
│ • MedicalTriageDataset      │   LinearSHAP/LIME/IG     │ • Single-File Build │
│ • StudentPerformanceDataset │ • Counterfactual Recourse│   dashboard/        │
│ • CSVTabularDataset         │ • DriftMonitor (PSI/KS/  │ • CLI (`modellens`) │
│ • Leakage-Safe Scalers &    │   Wasserstein-1 / JSD)   │ • EU AI Act Card &  │
│   Target/Ordinal Encoders   │ • Mahalanobis/Energy/kNN │   HTML Report       │
└─────────────────────────────┴──────────────────────────┴─────────────────────┘
```

Deep dive into architecture and subsystems: [`docs/architecture.md`](docs/architecture.md) · [`docs/studio_guide.md`](docs/studio_guide.md)

---

## Quick Start

ModelLens runs out of the box on **Python 3.10+** with **zero external dependencies**.

### 1. Clone & Verify the Full Test Suite (76 Tests)

```bash
git clone https://github.com/NaniToka/modellens-research.git
cd modellens-research

python3 -m unittest discover tests -v
```

### 2. Launch ModelLens Enterprise Studio

```bash
# Start live Python API server + Web Studio on http://127.0.0.1:8765
PYTHONPATH=src python3 -m modellens studio --port 8765

# Or open the self-contained zero-server dashboard directly in any browser:
open dashboard/index.html
```

### 3. Execute Benchmarks & Governance Audits via CLI

```bash
# Run Master Benchmark Suite and persist JSONL telemetry ledger
PYTHONPATH=src python3 -m modellens run-all

# Run specialized benchmarks
PYTHONPATH=src python3 -m modellens model-comparison
PYTHONPATH=src python3 -m modellens calibration-benchmark
PYTHONPATH=src python3 -m modellens stability-benchmark
PYTHONPATH=src python3 -m modellens drift-benchmark
PYTHONPATH=src python3 -m modellens ablation-benchmark
PYTHONPATH=src python3 -m modellens shortcut-benchmark
PYTHONPATH=src python3 -m modellens reliability-benchmark
PYTHONPATH=src python3 -m modellens sweep

# Export EU AI Act / NIST RMF Model Card or HTML Executive Audit Report
PYTHONPATH=src python3 -m modellens audit --dataset medical_triage --format md --output results/reports/model_card.md
PYTHONPATH=src python3 -m modellens report --dataset synthetic_shortcut --format html --output results/reports/executive_audit_report.html

# Rebuild standalone single-file bundle from src/modellens/studio/web/
PYTHONPATH=src python3 -m modellens bundle
```

*(Optional package install via `pip install -e .` enables invoking `modellens` directly without `PYTHONPATH=src python3 -m modellens`.)*

---

## Empirical Highlights (Verified Benchmark Outputs)

### 1. Accuracy Collapse Under Shortcut Reversal (`model_comparison_live.json`)

| Model Architecture | IID Accuracy | Shifted Accuracy ($\rho_{\text{test}}=-0.75$) | IID ECE | Brier Score |
|:---|---:|---:|---:|---:|
| **Logistic Regression** | 97.5% | 20.0% | 0.1301 | 0.0435 |
| **Decision Tree (CART)** | 91.7% | 16.7% | 0.0591 | 0.0700 |
| **Random Forest** | 92.5% | 13.3% | 0.0925 | 0.0682 |
| **Gradient Boosting** | 94.2% | 10.8% | 0.1128 | 0.0535 |
| **MLP Neural Network** | 95.8% | 17.5% | 0.0435 | 0.0420 |
| **Deep Ensemble** | 97.5% | 16.7% | **0.0253** | **0.0216** |

Across 5 random seeds (`experiments/sweep.py`), mean IID accuracy is **0.9765** (95% CI `[0.9569, 0.9882]`) while shifted reversal accuracy collapses to **0.0667** (95% CI `[0.0314, 0.1137]`, paired Wilcoxon $p = 0.04311$).

### 2. Error Detection Under Shortcut Reversal (`reliability_detection.csv`)

Under distribution shift (`rho_train = +0.90`, `rho_test = -0.90`), confidence-based baselines fail catastrophically on overconfident silent errors, whereas combining uncertainty, instability, and Mahalanobis anomaly signals in `D7` achieves near-ceiling detection:

| Reliability Detector | AUROC | AUPRC |
|:---|---:|---:|
| `D1` Confidence Alone | 0.0390 | 0.8965 |
| `D2` Predictive Entropy Alone | 0.0390 | 0.8965 |
| `D4` Explanation Instability Alone | 0.2835 | 0.9457 |
| `D3` Mahalanobis Anomaly Alone | 0.6580 | 0.9775 |
| **`D7` Combined Meta-Classifier** | **0.9567** | **0.9983** |

---

## Studio Workspaces Overview

1. **Command Center**: 6-pillar Trustworthiness Radar Chart, dynamically configurable SLA Governance Gates, KPI summary cards, and multi-architecture sortable benchmark matrix.
2. **Calibration & Conformal Lab**: Interactive Reliability Diagram switcher (`Platt`, `Isotonic`, `Temperature`), real-time miscoverage $\alpha$ slider calling `/api/conformal` for Split, APS, and Mondrian minority-class coverage.
3. **Explainability & Stability Analyzer**: Multi-Explainer Consensus Matrix (`Spearman`, `Cosine`, `Top-K`), perturbation noise-sweep decay chart ($\sigma \in [0.01, 0.25]$), Local Lipschitz continuity, and faithfulness cards.
4. **Shortcut & Drift Lab**: Real-time training/evaluation spurious correlation ($\rho_{\text{train}}, \rho_{\text{test}}$) & Gaussian noise simulator plus Multivariate Covariate Drift Monitor (`PSI`, `KS`, `Wasserstein-1`, `JSD`).
5. **Reliability Coupling (`D1–D7`)**: Selective Prediction Risk-Coverage curves showing error reduction across acceptance coverage thresholds $\tau$.
6. **Instance & Counterfactual Inspector**: Preset scenario loader (including `Shifted Silent Failure`), per-feature sliders with native Immutable Lock switches, diverging zero-centered SHAP waterfall, and minimal Algorithmic Recourse perturbation plans.
7. **Telemetry, Stress & Fairness**: Subgroup parity & calibration ECE table, Tabular FGSM Adversarial Stress-Test, OOD detection benchmarks, `p50`/`p95` Latency Telemetry, and live JSONL Experiment Ledger viewer.

---

## Documentation Index

| Document | Description |
|:---|:---|
| [`docs/architecture.md`](docs/architecture.md) | End-to-end system design, dataflow diagrams, and package topology |
| [`docs/studio_guide.md`](docs/studio_guide.md) | ModelLens Studio interactive guide, keyboard accessibility, theming, and offline mode |
| [`docs/api_reference.md`](docs/api_reference.md) | Python SDK reference & Studio REST JSON endpoints (`/api/*`) |
| [`docs/conformal_explainability_robustness.md`](docs/conformal_explainability_robustness.md) | Mathematical foundations for Split/APS/Mondrian, TreeSHAP, Recourse, Drift & FGSM |
| [`docs/eu_ai_act_compliance.md`](docs/eu_ai_act_compliance.md) | Trustworthiness Scorecard pillars, SLA grading (`A+` to `F`), and Model Card schema |
| [`docs/dataset_documentation.md`](docs/dataset_documentation.md) | Built-in benchmark domains, CSV ingestion, and feature dictionaries |
| [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) | Leakage-free partition isolation, multi-seed statistical testing, and reproducibility |
| [`docs/limitations.md`](docs/limitations.md) & [`docs/ethical_considerations.md`](docs/ethical_considerations.md) | Scope boundaries, threats to validity, and responsible deployment guidelines |
| [`paper/manuscript.md`](paper/manuscript.md) | Complete academic research monograph |

---

## Citation

```bibtex
@article{nanitoka2026modellens,
  title={Beyond Prediction Accuracy: A Reliability-Aware Framework for Explainability, Uncertainty and Robustness Under Distribution Shift},
  author={NaniToka},
  journal={ModelLens Research Specification},
  year={2026}
}
```
