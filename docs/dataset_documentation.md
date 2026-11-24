# Dataset Documentation & Feature Dictionary

### 1. Synthetic Shortcut Benchmark
- `stable_1` to `stable_4`: Continuous Gaussian causal predictors.
- `spurious_1` to `spurious_2`: Correlation with target $\rho = 0.90$ in train, $-0.90$ in test.
- `nuisance_1` to `nuisance_4`: Uncorrelated Gaussian noise $\mathcal{N}(0, 1)$.

### 2. Credit Card Fraud Detection
- `Time`, `Amount`: Raw transaction metrics.
- `V1` - `V28`: Principal component analysis features.
- `Class`: 0 for legitimate, 1 for fraudulent.

### 3. Credit Risk Scoring
- Numerical attributes: `age`, `income`, `emp_length`, `loan_amount`, `loan_int_rate`, `loan_percent_income`.
- `loan_status`: 0 for non-default, 1 for default.
