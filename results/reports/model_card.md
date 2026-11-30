# Model Card: ModelLens Suite (Random Forest / MLP)
**Generated**: 2026-11-30 10:10 UTC | **Framework**: ModelLens v2.0.0 | **Dataset**: `synthetic_shortcut`

## Executive Trustworthiness Summary
- **Overall Trust Index**: **73.25 / 100** (Grade: **B**)
- **Governance SLA Gate**: **FAIL**

### Pillar Breakdown
| Reliability Pillar | Score (0–100) |
|:---|---:|
| Accuracy | 96.88 |
| Calibration | 86.51 |
| Explanation Stability | 95.90 |
| Shift Robustness | 10.00 |
| Error Detection | 44.90 |
| Fairness | 91.59 |

## SLA Audit Findings
- ⚠️ Calibration ECE (0.135) exceeds SLA ceiling (0.100)
- ⚠️ Distribution shift retention (10.00%) below SLA floor (70%)

## Quantitative Metrics Snapshot
```json
{
  "models_evaluated": 6,
  "mean_psi": 0.5612
}
```

## Intended Use & Governance Notices
- **Intended Use**: Decision-support in supervised tabular classification with human-in-the-loop escalation.
- **Interpretability Disclaimer**: Feature attributions (SHAP, LIME, IG, TreeSHAP) explain computational dependencies rather than real-world causality.
- **Abstention Protocol**: Predictions flagged by the Secondary Reliability Detector or yielding multi-label Conformal Sets must be escalated for human expert review.
