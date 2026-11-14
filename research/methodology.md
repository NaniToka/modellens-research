# 6. Methodological Framework

ModelLens executes an empirical investigation divided into five sequential phases:

```
[Phase 1: Controlled Benchmark Construction]
   │  ├── Synthetic Shortcut Dataset Generation
   │  └── Tabular Real-World Benchmarks (Fraud, Credit Risk, Student)
   ▼
[Phase 2: Leakage-Safe Data Partitioning & Model Training]
   │  ├── Strict 4-way Split: Train / Val / Calib / Test
   │  └── Training 6 Model Families with Cross-Validation
   ▼
[Phase 3: Multi-Explainer & Calibration Computation]
   │  ├── SHAP, LIME, Integrated Gradients, Permutation
   │  └── Platt, Isotonic, and Temperature Calibration
   ▼
[Phase 4: Perturbation & Stability Profiling]
   │  ├── Gaussian, Uniform, Masking, and Shortcut Inversion
   │  └── Metric Extraction: Spearman, Cosine, Top-K, Fidelity
   ▼
[Phase 5: Reliability Screening & Selective Prediction Evaluation]
      ├── Detectors D1 through D7 (Confidence vs Explanation vs Combined)
      └── Statistical Tests, Bootstrap CIs, and Coverage-Risk Curves
```

Every experiment utilizes isolated seeds, strict data separation, and identical preprocessing to ensure zero information leakage.
