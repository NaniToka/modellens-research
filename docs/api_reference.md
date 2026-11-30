# ModelLens v2.0 — Python SDK & Studio REST API Reference

This document details the programmatic Python interfaces (`src/modellens/`) and the local HTTP JSON endpoints exposed by `run_studio_server`.

---

## Part I: Studio HTTP REST API (`/api/*`)

Start the server (`default`: `http://127.0.0.1:8765`):

```bash
PYTHONPATH=src python3 -m modellens studio --host 127.0.0.1 --port 8765
```

### `GET` Endpoints

| Endpoint | Query Parameters | Description |
|:---|:---|:---|
| `/api/health` | — | Health check returning `{"status": "ok", "service": "ModelLens Studio v2.0.0"}` |
| `/api/snapshot` | `dataset` (`synthetic_shortcut`, `credit_risk`, `medical_triage`, `student_performance`), `refresh` (`1`/`0`) | Computes or serves cached full benchmark payload (`scorecard`, `models`, `calibration`, `explainability`, `conformal_default`, `drift`, `fairness`, `detectors`, `selective_curves`, `stress_test`, `sample_presets`) |
| `/api/model-card` | `dataset` | Returns `{"markdown": "...", "json": "..."}` compliant with `modellens-eu-ai-act-card-v2` |
| `/api/report` | `dataset`, `format` (`json`, `html`, `md`) | Returns JSON `{html, markdown}` or downloadable attachment (`Content-Disposition`) when `format=html` or `format=md` |
| `/api/ledger` | `limit` (1–200, default `50`) | Returns `{"runs": [...]}` from `results/metrics/experiment_ledger.jsonl` |

### `POST` Endpoints (JSON Request Body)

- **`POST /api/simulate`**:
  - Body: `{"rho_train": 0.85, "rho_test": -0.85, "noise_std": 0.10, "alpha": 0.10}`
  - Returns: `accuracy`, `ece`, `silent_failure_rate`, `conformal_coverage`, `conformal_set_size`.
- **`POST /api/conformal`**:
  - Body: `{"alpha": 0.10, "model_type": "random_forest", "dataset": "synthetic_shortcut"}`
  - Returns Split, APS, and Mondrian coverages, singleton rate, minority class coverage, and set sizes.
- **`POST /api/inspect`**:
  - Body: `{"features": [...], "model_type": "logistic_regression", "dataset": "synthetic_shortcut"}`
  - Returns predicted class, probability, predictive entropy, local Spearman stability, Mahalanobis anomaly score, conformal prediction set, `attributions`, and `base_value`.
- **`POST /api/counterfactual`**:
  - Body: `{"features": [...], "model_type": "logistic_regression", "immutable_indices": [0], "dataset": "synthetic_shortcut"}`
  - Returns `validity`, `original_prob`, `counterfactual_prob`, `target_class`, `l1_distance`, `sparsity_changes`, `counterfactual_input`, and `feature_deltas`.
- **`POST /api/ledger`**:
  - Body: `{"experiment": "studio_audit", "model": "ModelLens Suite", "metrics": {...}, "tags": {...}}`
  - Persists a timestamped JSONL entry and returns `{"logged": true, "entry": {...}}`.

Error codes: `400 Bad Request` on invalid JSON, `403 Forbidden` on static path traversal attempts, `404 Not Found` on unknown API endpoints.

---

## Part II: Python SDK Quick Reference

### 1. Datasets & Preprocessing

```python
from modellens.data import get_dataset, list_datasets
from modellens.preprocessing import PreprocessingPipeline

print(list_datasets())  # ['synthetic_shortcut', 'credit_fraud', 'credit_risk', 'student_performance', 'medical_triage']
ds = get_dataset("medical_triage", n_samples=400, random_seed=42).load()

pipe = PreprocessingPipeline(scaler_type="robust")  # "standard", "minmax", or "robust"
X_train_scaled = pipe.fit_transform(ds.X_train)
X_test_scaled = pipe.transform(ds.X_test)
```

Also supports arbitrary tabular CSV files via `CSVTabularDataset` (`src/modellens/data/csv_loader.py`) plus `OrdinalEncoder` and `TargetEncoder` (`src/modellens/preprocessing/encoders.py`).

### 2. Predictive Models & Checkpoints

```python
from modellens.models import create_model
from modellens.models.serialization import save_model_bundle, load_model_bundle

clf = create_model("random_forest", hyperparameters={"n_estimators": 10, "max_depth": 5}, random_seed=42)
clf.fit(ds.X_train, ds.y_train)

save_model_bundle(clf, "results/rf_checkpoint.json")
restored = load_model_bundle("results/rf_checkpoint.json")  # Verifies SHA-256 checksum
```

### 3. Calibration & Conformal Prediction

```python
from modellens.calibration import PlattScaler, IsotonicCalibrator, TemperatureScaler, expected_calibration_error
from modellens.uncertainty.conformal import (
    SplitConformalClassifier, AdaptivePredictionSetsClassifier, MondrianConformalClassifier
)

cp = MondrianConformalClassifier(clf, alpha=0.10).calibrate(ds.X_calib, ds.y_calib)
res = cp.evaluate(ds.X_test, ds.y_test)
print(res.empirical_coverage, res.average_set_size, res.singleton_rate)
```

### 4. Explainability, Stability, Consensus & Counterfactual Recourse

```python
from modellens.explainability import (
    LinearSHAPExplainer, KernelSHAPExplainer, TreeSHAPExplainer,
    LIMEExplainer, IntegratedGradientsExplainer,
    MultiExplainerConsensus, CounterfactualGenerator
)
from modellens.explainability.stability import ExplanationStabilityEvaluator, LocalLipschitzEstimator

tree_shap = TreeSHAPExplainer(clf, ds.X_train[:40], ds.feature_names)
attr = tree_shap.explain_instance(ds.X_test[0])
lip = LocalLipschitzEstimator(tree_shap, n_neighbors=8, radius=0.05).estimate(ds.X_test[0])

cf = CounterfactualGenerator(clf, immutable_indices=[0]).generate(ds.X_test[0])
```

### 5. Drift, OOD, Adversarial Stress, Fairness & Governance

```python
from modellens.robustness import (
    DriftMonitor, FullCovarianceMahalanobisOOD, EnergyOODDetector, KNNOODDetector, TabularAdversarialAuditor
)
from modellens.evaluation.fairness import FairnessAuditor
from modellens.reporting import TrustworthinessScorer, ModelCardGenerator, export_html_executive_report

drift = DriftMonitor(ds.feature_names).evaluate(ds.X_train, ds.X_test)
adv = TabularAdversarialAuditor(clf, epsilon=0.20).audit(ds.X_test[:40], ds.y_test[:40])
```
