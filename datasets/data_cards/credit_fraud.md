# Dataset Card: Credit Card Fraud Detection

## Overview
- **Domain**: Financial Anomaly Detection
- **Target**: Binary (0: Legitimate, 1: Fraudulent)
- **Observations**: 284,807 transactions
- **Features**: 30 (Time, Amount, V1-V28 PCA components)
- **Class Imbalance**: ~0.172% positive cases

## Research Relevance
The extreme class imbalance provides a demanding testbed for probability calibration (Platt scaling, Isotonic regression) and selective prediction risk curves under high-stakes false-positive constraints.
