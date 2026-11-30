# ModelLens v2.0 Architecture Specification

ModelLens is designed around **pure-stdlib portability** and **strict split isolation**, uniting predictive modeling, explainability stability, finite-sample conformal uncertainty, robustness auditing, and interactive observability inside one cohesive package (`src/modellens/`).

---

## 1. End-to-End Platform Pipeline

```text
               ┌─────────────────────────────────────────────────┐
               │              Dataset & Domain Layer             │
               │ synthetic_shortcut | credit_fraud | credit_risk │
               │ medical_triage | student_performance | CSVLoader│
               └────────────────────────┬────────────────────────┘
                                        │ Train / Val / Calib / Test
                                        ▼
               ┌─────────────────────────────────────────────────┐
               │       Leakage-Safe Preprocessing Pipeline       │
               │ StandardScaler, MinMaxScaler, RobustScaler,     │
               │ OrdinalEncoder, TargetEncoder, TransformState   │
               └──────────┬──────────────────────────┬───────────┘
                          │                          │
                          ▼                          ▼
┌──────────────────────────────────┐   ┌───────────────────────────────────┐
│      Predictive Model Suite      │   │     Post-Hoc XAI & Recourse       │
│ • LogisticRegression, LinearSVC  │   │ • LinearSHAP, TreeSHAP            │
│ • DecisionTree, RandomForest     │   │ • KernelSHAP, LIME, IntGrad       │
│ • GradientBoosting (CART resid.) │   │ • MultiExplainerConsensus Matrix  │
│ • MLPClassifier (Adam, GELU)     │   │ • LocalLipschitzEstimator         │
│ • DeepEnsemble, MCDropout        │   │ • CounterfactualGenerator         │
└─────────────────┬────────────────┘   └─────────────────┬─────────────────┘
                  │  Probs, Logits, Trees                │  Attributions + Stability
                  └───────────────────┬──────────────────┘
                                      ▼
               ┌─────────────────────────────────────────────────┐
               │    Calibration, Conformal & Reliability Engine  │
               │ • Platt, Isotonic (PAVA), Temperature Scaling   │
               │ • Split / APS / Mondrian Conformal Predictors   │
               │ • 5D ReliabilityVector -> D1..D7 Error Detector │
               │ • SelectivePredictor & ConformalAbstentionGate  │
               └────────────────────────┬────────────────────────┘
                                        │
                                        ▼
               ┌─────────────────────────────────────────────────┐
               │    Robustness, Fairness, Governance & Studio    │
               │ • DriftMonitor (PSI, KS, Wasserstein-1, JSD)    │
               │ • OOD Suite (Mahalanobis, Energy, k-NN)         │
               │ • TabularAdversarialAuditor (FGSM)              │
               │ • FairnessAuditor & LatencyProfiler             │
               │ • StudioEngine + HTTP Server + Single-File UI   │
               └─────────────────────────────────────────────────┘
```

---

## 2. Package Topology (`src/modellens/`)

| Subpackage | Core Modules | Responsibility |
|:---|:---|:---|
| `data/` | `synthetic.py`, `tabular.py`, `csv_loader.py`, `shortcut_benchmark.py`, `validation.py`, `registry.py` | Dataset generation, CSV tabular ingestion, split partitioning, and registration |
| `preprocessing/` | `pipeline.py`, `scalers.py`, `encoders.py`, `splits.py` | Leakage-safe normalization (`Standard`, `MinMax`, `Robust`), encoding (`Ordinal`, `Target`), and persisted transform state |
| `models/` | `linear.py`, `trees.py`, `boosting.py`, `serialization.py`, `neural/{mlp,ensembles,mc_dropout,trainer}.py` | Pure-Python model suite plus SHA-256 tamper-checked JSON bundle checkpoints |
| `calibration/` | `platt.py`, `isotonic.py`, `temperature.py`, `metrics.py` | Post-hoc probability calibrators fitted exclusively on `calib`, evaluated via ECE, MCE, Brier, and NLL |
| `uncertainty/` | `conformal.py`, `entropy.py`, `ensemble_uncertainty.py`, `mc_uncertainty.py` | Distribution-free Split/APS/Mondrian conformal sets and epistemic/aleatoric decomposition |
| `explainability/` | `shap_explainer.py`, `tree_shap.py`, `lime_explainer.py`, `integrated_gradients.py`, `consensus.py`, `counterfactuals.py`, `stability/`, `quality/` | Feature attribution algorithms, pairwise explainer agreement, Lipschitz smoothness, fidelity, and counterfactual recourse |
| `reliability/` | `features.py`, `detector.py`, `baselines.py`, `conformal_abstention.py`, `selective_prediction.py`, `silent_failures.py`, `ablation.py` | 5D reliability feature extraction (`[u, c, v, s, d]`), meta-error classifiers (`D1–D7`), abstention gates, and selective risk-coverage curves |
| `robustness/` | `drift_monitor.py`, `ood_detectors.py`, `adversarial.py`, `distribution_shift.py`, `shortcut_reversal.py`, `noise.py`, `masking.py`, `evaluator.py` | Multivariate drift metrics, OOD scoring, Tabular FGSM attacks, and noise/shift simulators |
| `evaluation/` | `metrics.py`, `fairness.py`, `error_detection_metrics.py`, `bootstrap.py`, `statistical_tests.py`, `corrections.py`, `effect_sizes.py`, `latex_export.py` | Balanced Acc, F1, MCC, ROC/PR-AUC, Subgroup Parity & ECE, Bootstrap CIs, Wilcoxon/McNemar/DeLong tests, and BH-FDR |
| `telemetry/` & `reporting/` | `telemetry/{ledger,profiler}.py`, `reporting/{trust_score,model_card,report_exporter}.py` | Append-only JSONL run ledger, `p50`/`p95`/`p99` inference profiler, 6-pillar SLA scorecard, Model Cards, and HTML reports |
| `studio/` | `engine.py`, `diagnostics.py`, `server.py`, `bundle.py`, `web/` | Stateful benchmark engine, REST JSON HTTP server, and zero-build modern HTML/CSS/ESM UI + standalone bundler |
| `experiments/` | `runner.py`, `cli.py` (+ repo `experiments/*/runner.py`, `experiments/sweep.py`) | Master pipeline orchestration, multi-seed statistical sweeps, and unified `modellens` CLI |

---

## 3. Studio Request & Fallback Dataflow

ModelLens Studio operates identically in **two deployment modes**:

1. **Live Server Mode** (`python3 -m modellens studio`): `ThreadingHTTPServer` serves static web assets (`src/modellens/studio/web/`) and delegates API calls (`/api/snapshot`, `/api/simulate`, `/api/inspect`, `/api/counterfactual`, `/api/conformal`, `/api/model-card`, `/api/report`, `/api/ledger`) to cached per-dataset contexts in `StudioEngine`.
2. **Standalone Offline Mode** (`dashboard/index.html`): `studio/bundle.py` compiles CSS cascade layers and ES module views into a self-contained single-file HTML bundle. When `/api/*` requests fail (such as when opened over `file://`), `state.js` transparently routes calls to verified embedded baselines and client-side deterministic fallback calculators so every interactive slider, table sort, modal, and export remains functional.
