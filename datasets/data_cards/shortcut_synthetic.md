# Dataset Card: Synthetic Shortcut Reversal Benchmark

## Overview
- **Domain**: Controlled Experimental Synthetic Suite
- **Target**: Binary ($Y \in \{0, 1\}$)
- **Generator**: Latent linear-nonlinear mixture model
- **Feature Partition**:
  - **Stable Features ($X_s$)**: Consistently predictive causal proxies across all environments ($P(Y|X_s)$ invariant).
  - **Spurious Features ($X_p$)**: Strongly correlated with $Y$ in training ($r = 0.90$), but flipped or decorrelated in evaluation ($r = -0.90$).
  - **Nuisance Features ($X_n$)**: Independent Gaussian noise uninformative for $Y$.

## Research Relevance
Allows isolating the exact failure mode where model explanations remain stable while predictive performance collapses.
