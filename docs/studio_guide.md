# ModelLens Studio — Interactive User & Accessibility Guide

ModelLens Studio is an interactive web workspace built without bundlers, external CDNs, or JavaScript frameworks, designed for transparent model inspection across light, dark, and OS high-contrast (`forced-colors`) environments.

---

## Launching Studio

### Option 1: Live Python Backend Server

```bash
PYTHONPATH=src python3 -m modellens studio --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in Chrome, Edge, Firefox, or Safari. Topbar pill displays **`● Live Python API`**.

### Option 2: Zero-Server Standalone Bundle (`file://`)

Open [`dashboard/index.html`](../dashboard/index.html) directly in any modern browser. Topbar pill displays **`● Standalone Mode`**, using authentic precomputed diagnostics and client-side simulation/recourse fallbacks.

To rebuild the single-file bundle after editing `src/modellens/studio/web/`:

```bash
PYTHONPATH=src python3 -m modellens bundle
```

---

## Topbar Controls & Global Actions

- **Domain Selector (`synthetic_shortcut`, `credit_risk`, `medical_triage`, `student_performance`)**: Switches active dataset splits, fitted models, drift profiles, fairness audits, and sample presets across all 7 panels.
- **Model Card (`EU AI Act / NIST RMF`)**: Opens a modal displaying the live generated governance Model Card with **Download Markdown** and **Download JSON** exports.
- **Export HTML Report**: Downloads a standalone, light/dark-compatible HTML Executive Audit Report (`modellens_report_<domain>.html`).
- **Settings**: Configures **Appearance Color Scheme** (`System Default`, `Light Theme`, `Dark Theme` persisted via `localStorage` with FOUC prevention) and custom **Governance SLA Thresholds** (Max ECE Ceiling, Min Spearman Stability Floor, Min Shift Retention Ratio).
- **Run Full Audit**: Bypasses backend cache (`refresh=1`) to recompute all diagnostics and refresh telemetry.

---

## Workspace Panels (7 Tabs)

1. **Command Center**:
   - **Hero Trustworthiness Index** (`0–100`) & Grade badge (`A+` to `F`), dynamically re-evaluated against your custom SLA thresholds in Settings.
   - **6-Pillar Trustworthiness Radar Chart**: Accuracy, Calibration, Explanation Stability, Shift Robustness, Error Detection, and Fairness.
   - **Governance SLA Gates**: Live PASS/WARN/FAIL badges plus a **Inspect Silent Failure** deep-dive modal (`Observation #test_042`).
   - **Sortable Cross-Architecture Matrix**: Click column headers (`IID Acc`, `Shift Acc`, `IID ECE`, `Brier`, `Conformal Cov`, `p50`, `Throughput`) to sort using view transitions and `moveBefore`.
2. **Calibration & Conformal Lab**:
   - Switch target architecture and post-hoc calibrator (`Isotonic Regression`, `Platt Scaling`, `Temperature Scaling`) to inspect the empirical 5-bin **Reliability Diagram** and ECE reduction.
   - Adjust the **Miscoverage Tolerance ($\alpha \in [0.05, 0.35]$)** slider to query real Split, APS, and Mondrian minority-class coverage guarantees.
3. **Explainability & Stability Analyzer**:
   - Toggle **Multi-Explainer Consensus Matrix** metric between **Spearman Rank**, **Cosine Similarity**, and **Top-3 Feature Overlap**.
   - Inspect Gaussian noise-sweep stability curves ($\sigma = 0.01 \to 0.25$) plotted against the configured Settings SLA floor.
   - Review **Local Lipschitz Continuity ($L$)** and **Local Faithfulness** scores across `LinearSHAP`, `TreeSHAP`, `LIME`, and `Integrated Gradients`.
4. **Shortcut & Drift Lab**:
   - Drag **Train Spurious Correlation**, **Test Spurious Correlation**, and **Gaussian Noise $\sigma$** sliders—or click scenario presets (`Severe Reversal`, `Decorrelated Shift`, `IID Baseline`)—to observe accuracy collapse and Silent Failure Rate spikes in real time.
   - Inspect per-feature **Multivariate Covariate Drift** across `PSI`, `Two-Sample KS`, `Wasserstein-1`, and `JS Divergence`.
5. **Reliability Coupling (`D1–D7`)**:
   - Drag **Operating Acceptance Coverage ($\tau$)** to inspect live `D7 Combined` vs `D1 Confidence` selective risk reduction and escalation rates (`1 - tau`).
   - Compare all 7 detectors (`D1`–`D7`) in the sortable AUROC/AUPRC/Brier table.
6. **Instance & Counterfactual Inspector**:
   - Load domain presets (`IID Reference Sample`, `Shifted Silent Failure`, `Ambiguous Boundary Case`), perturb any feature slider, and observe real-time **Diverging SHAP Waterfalls**, Predictive Entropy, Local Spearman Stability, and Conformal Prediction Set $C(x)$.
   - Toggle native **`Lock Immutable`** switches on protected features before computing **Algorithmic Counterfactual Recourse**, inspect the delta plan table, and apply counterfactuals back to the sliders with one click.
7. **Telemetry, Stress & Fairness**:
   - Audit EEOC 4/5ths Disparate Impact, Demographic Parity, Equal Opportunity, Equalized Odds, and per-subgroup accuracy/ECE.
   - Inspect **Tabular FGSM** adversarial attack survival, **OOD Detection** (`Mahalanobis`, `Energy`, `k-NN` AUROC & FPR@95TPR), `p50`/`p95` latencies, and record snapshots to the JSONL **Audit Run Telemetry Ledger**.

---

## Accessibility & Modern Web Design Standards

- **Keyboard Navigation**: Single-row scrollable tablist supports `ArrowLeft`, `ArrowRight`, `Home`, and `End` keys (`focusgroup` with roving `tabindex` fallback) plus find-in-page panel expansion (`hidden="until-found"` and `beforematch`).
- **Responsive Tables**: Column headers stick vertically, row headers stick horizontally, `font-variant-numeric: tabular-nums` prevents jitter, and `@container (width < 520px)` collapses tables cleanly into labeled cards.
- **Native Dialogs & Contrast**: Modal dialogs honor `<dialog>` light dismiss (`closedby="any"` with pointer fallback) and `prefers-reduced-motion: reduce`.
