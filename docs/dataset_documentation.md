# Dataset Documentation & Feature Dictionary

ModelLens partitions every dataset into **4 strictly isolated splits**: `train` (50%), `val` (15%), `calib` (15%), and `test` (20%) via `DatasetSplits`.

---

## 1. Synthetic Shortcut Benchmark (`synthetic_shortcut`)
- **Purpose**: Isolate spurious shortcut reliance from causal generalization under controlled distribution shift ($\rho_{\text{train}} \to \rho_{\text{test}}$).
- **`stable_1` – `stable_4`**: Continuous Gaussian predictors governing the true non-linear target logit.
- **`spurious_1` – `spurious_2`**: Features correlated with the binary label in `train`/`val`/`calib` ($\rho_{\text{train}} = +0.80 \text{ to } +0.90$) and inverted in `test` ($\rho_{\text{test}} = -0.80 \text{ to } -0.90$).
- **`nuisance_1` – `nuisance_4`**: Uncorrelated $\mathcal{N}(0, 1)$ noise variables (`nuisance_1` serves as the protected proxy for unbiased Subgroup Fairness auditing in Studio).

---

## 2. Credit Card Fraud Detection (`credit_fraud`)
- **Purpose**: Extreme class imbalance benchmark (5% positive ratio) evaluating Mondrian class-conditional conformal guarantees and PR-AUC.
- **Features (30)**: `Time`, `Amount`, plus anonymized PCA components `V1` through `V28`.
- **Target**: Binary fraud indicator (`Class`).

---

## 3. Credit Risk Scoring (`credit_risk`)
- **Purpose**: Financial default risk auditing (22% positive ratio) for counterfactual recourse with immutable age constraints.
- **Features (7)**: `age`, `income`, `emp_length`, `loan_amount`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`.
- **Target**: Default risk outcome.

---

## 4. Clinical Medical Triage (`medical_triage`)
- **Purpose**: High-stakes healthcare triage benchmark (30% positive ratio) studying hospital-site spurious shift, calibration ECE, and abstention escalation.
- **Features (8)**: `age_norm`, `systolic_bp`, `wbc_count`, `crp_level`, `lactate`, `spo2_delta`, `heart_rate`, `hospital_site_proxy`.

---

## 5. Student Academic Performance (`student_performance`)
- **Purpose**: Educational subgroup calibration & fairness parity audit (62% positive ratio).
- **Features (7)**: `study_time`, `failures`, `absences`, `prior_grade_1`, `prior_grade_2`, `family_support`, `attendance_rate`.

---

## 6. Custom CSV Ingestion (`CSVTabularDataset`)

Load any numeric tabular CSV dataset using stratified 4-way partitioning (`src/modellens/data/csv_loader.py`):

```python
from modellens.data.csv_loader import CSVTabularDataset

splits = CSVTabularDataset("path/to/data.csv", target_column="target", random_seed=42).load()
```
